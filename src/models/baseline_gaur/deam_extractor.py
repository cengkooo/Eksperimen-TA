"""
Acoustic Audio Feature Extraction Module for DEAM Dataset.
Reads raw MP3 files from `{DEAM_ROOT}/DEAM_audio/MEMD_audio/{song_id}.mp3`,
extracts 15 representative acoustic features (MFCC 1-6, Spectral Centroid, Rolloff,
Flatness, ZCR, RMS, Tempo, Chroma 1-3), and saves them to
`src/data/processed/deam_extracted_features.csv`.

Supports parallel chunk extraction via `joblib.Parallel` with atomic periodic
checkpointing (`<stem>.partial.csv`) so interrupted Colab/local sessions resume
without recomputing completed clips. Optional W&B logging uploads the extracted
CSV and SHA-256 checksum as a versioned Artifact.

No silent random fallback is allowed: decode failures or non-finite feature values
raise explicit errors and are logged to a JSON failure report.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from joblib import Parallel, delayed
except ImportError:
    Parallel = None
    delayed = None

try:
    from tqdm import tqdm
except ImportError:
    class tqdm:
        def __init__(self, iterable=None, total=None, desc=None, **kwargs):
            self.iterable = iterable or []
            self.total = total or (len(self.iterable) if hasattr(self.iterable, "__len__") else 0)
            self.n = 0

        def __iter__(self):
            return iter(self.iterable)

        def update(self, n=1):
            self.n += n

        def close(self):
            pass

if __package__:
    from .deam_loader import get_default_deam_path
    from .wandb_utils import (
        compute_sha256,
        finish_wandb_run,
        init_wandb_run,
        log_file_artifact,
    )
else:
    _EXP_ROOT = str(Path(__file__).resolve().parents[3])
    if _EXP_ROOT not in sys.path:
        sys.path.insert(0, _EXP_ROOT)
    from src.models.baseline_gaur.deam_loader import get_default_deam_path
    from src.models.baseline_gaur.wandb_utils import (
        compute_sha256,
        finish_wandb_run,
        init_wandb_run,
        log_file_artifact,
    )

FEATURE_COLUMNS = [
    "mfcc_1", "mfcc_2", "mfcc_3", "mfcc_4", "mfcc_5", "mfcc_6",
    "spectral_centroid", "spectral_rolloff", "spectral_flatness",
    "zero_crossing_rate", "rms_energy", "tempo_bpm",
    "chroma_1", "chroma_2", "chroma_3",
]
EXPECTED_COLUMNS = ["song_id", *FEATURE_COLUMNS]


def _sort_audio_paths(audio_paths: list[Path]) -> list[Path]:
    """Sorts MP3 files deterministically by numeric song_id when possible."""
    def sort_key(path: Path) -> tuple[int, int, str]:
        try:
            return (0, int(path.stem), path.name)
        except ValueError:
            return (1, 0, path.name)

    return sorted(audio_paths, key=sort_key)


def extract_features_from_audio(file_path: str | Path) -> dict[str, float]:
    """
    Extracts 15 acoustic features from a single audio clip using Librosa.

    Raises:
        FileNotFoundError: If the audio file does not exist.
        RuntimeError: If decoding or feature extraction fails.
        ValueError: If any extracted feature is NaN or infinite.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Audio file not found: {path}")

    try:
        import librosa

        y, sr = librosa.load(str(path), sr=22050, duration=45.0)
        if y is None or len(y) == 0:
            raise ValueError("Decoded audio signal is empty.")

        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=8)
        mfcc_means = np.mean(mfcc, axis=1)

        spec_cent = np.mean(librosa.feature.spectral_centroid(y=y, sr=sr))
        spec_roll = np.mean(librosa.feature.spectral_rolloff(y=y, sr=sr))
        spec_flat = np.mean(librosa.feature.spectral_flatness(y=y))
        zcr = np.mean(librosa.feature.zero_crossing_rate(y=y))
        rms = np.mean(librosa.feature.rms(y=y))

        tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
        chroma = librosa.feature.chroma_stft(y=y, sr=sr, n_chroma=12)
        chroma_means = np.mean(chroma, axis=1)

        feat = {
            "mfcc_1": float(mfcc_means[0]),
            "mfcc_2": float(mfcc_means[1]),
            "mfcc_3": float(mfcc_means[2]),
            "mfcc_4": float(mfcc_means[3]),
            "mfcc_5": float(mfcc_means[4]),
            "mfcc_6": float(mfcc_means[5]),
            "spectral_centroid": float(spec_cent),
            "spectral_rolloff": float(spec_roll),
            "spectral_flatness": float(spec_flat),
            "zero_crossing_rate": float(zcr),
            "rms_energy": float(rms),
            "tempo_bpm": float(tempo.item() if hasattr(tempo, "item") else tempo),
            "chroma_1": float(chroma_means[0]),
            "chroma_2": float(chroma_means[1]),
            "chroma_3": float(chroma_means[2]),
        }
    except Exception as exc:
        raise RuntimeError(f"Failed to extract audio features from '{path}': {exc}") from exc

    non_finite = [k for k, v in feat.items() if not np.isfinite(v)]
    if non_finite:
        raise ValueError(f"Non-finite feature values {non_finite} extracted from '{path}'.")

    return feat


def _extract_single_safe(audio_path: Path) -> tuple[dict[str, float | int] | None, dict[str, object] | None]:
    """Worker wrapper returning `(feature_row, error_row)` without dropping errors."""
    try:
        song_id = int(audio_path.stem)
    except ValueError:
        return None, {
            "file": str(audio_path),
            "song_id": None,
            "error": "Non-integer MP3 filename stem",
        }

    try:
        feat = extract_features_from_audio(audio_path)
        return {"song_id": song_id, **feat}, None
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        return None, {
            "file": str(audio_path),
            "song_id": song_id,
            "error": str(exc),
        }


def _resolve_n_jobs(requested: int) -> int:
    """Resolves worker count (<=0 uses cpu_count - 1, minimum 1)."""
    if Parallel is None or delayed is None:
        return 1
    cpu_total = os.cpu_count() or 1
    if requested == -1:
        return max(1, cpu_total - 1) if cpu_total > 1 else 1
    if requested < 1:
        return 1
    return min(requested, cpu_total)


def _atomic_write_csv(df: pd.DataFrame, target_path: Path) -> None:
    """Writes CSV atomically so an interrupted session cannot corrupt checkpoints."""
    tmp_path = target_path.with_suffix(target_path.suffix + ".tmp")
    df.to_csv(tmp_path, index=False)
    tmp_path.replace(target_path)


def _load_valid_partial(partial_path: Path, allowed_ids: set[int]) -> list[dict[str, float | int]]:
    """Loads valid cached rows from a previous partial checkpoint if compatible."""
    if not partial_path.exists():
        return []
    try:
        partial_df = pd.read_csv(partial_path)
    except Exception as exc:
        print(f"[WARN] Mengabaikan checkpoint rusak ({partial_path}): {exc}")
        return []

    if list(partial_df.columns) != EXPECTED_COLUMNS or partial_df.empty:
        return []
    if partial_df["song_id"].isna().any():
        return []

    partial_df["song_id"] = partial_df["song_id"].astype(int)
    partial_df = partial_df.drop_duplicates(subset=["song_id"], keep="first")
    partial_df = partial_df[partial_df["song_id"].isin(allowed_ids)]

    numeric_matrix = partial_df[FEATURE_COLUMNS].to_numpy(dtype=np.float64)
    finite_mask = np.all(np.isfinite(numeric_matrix), axis=1)
    partial_df = partial_df.loc[finite_mask]

    return partial_df.to_dict(orient="records")


def process_deam_audio_corpus(
    deam_root: str | Path | None = None,
    output_csv: str | Path | None = None,
    limit: int | None = None,
    fail_fast: bool = True,
    n_jobs: int = -1,
    checkpoint_every: int = 100,
    resume: bool = True,
) -> pd.DataFrame:
    """
    Extracts features across DEAM MP3 files in parallel chunks and writes them to CSV.

    Periodically checkpoints valid rows to `<stem>.partial.csv`. When `resume=True`,
    skips valid `song_id` rows already stored in `<stem>.partial.csv`. If any file
    fails extraction, writes `<stem>_errors.json`, preserves `<stem>.partial.csv`,
    prints a `berhasil / gagal` summary, and raises RuntimeError.
    """
    root = Path(deam_root) if deam_root is not None else Path(get_default_deam_path())
    audio_dir = root / "DEAM_audio" / "MEMD_audio"
    if not audio_dir.exists():
        raise FileNotFoundError(f"DEAM audio directory not found at: {audio_dir}")

    audio_files = _sort_audio_paths(list(audio_dir.glob("*.mp3")))
    if not audio_files:
        raise FileNotFoundError(f"No MP3 files found in: {audio_dir}")

    print(f"[*] Found {len(audio_files)} audio files in: {audio_dir}")
    if limit is not None:
        audio_files = audio_files[:limit]
        print(f"[*] Limiting extraction to first {len(audio_files)} files (sorted by song_id).")

    src_dir = Path(__file__).resolve().parents[2]
    out_path = (
        Path(output_csv)
        if output_csv is not None
        else src_dir / "data" / "processed" / "deam_extracted_features.csv"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    partial_path = out_path.with_name(f"{out_path.stem}.partial.csv")
    error_report_path = out_path.with_name(f"{out_path.stem}_errors.json")

    allowed_ids: set[int] = set()
    for p in audio_files:
        try:
            allowed_ids.add(int(p.stem))
        except ValueError:
            pass

    records: list[dict[str, float | int]] = []
    completed_ids: set[int] = set()
    if resume and partial_path.exists():
        records = _load_valid_partial(partial_path, allowed_ids)
        completed_ids = {int(r["song_id"]) for r in records}
        if records:
            print(f"[*] Resuming from checkpoint: {len(records)} / {len(audio_files)} clips already extracted.")

    pending_files: list[Path] = []
    for p in audio_files:
        try:
            sid = int(p.stem)
        except ValueError:
            pending_files.append(p)
            continue
        if sid not in completed_ids:
            pending_files.append(p)

    workers = _resolve_n_jobs(n_jobs)
    chunk_size = max(1, checkpoint_every) if checkpoint_every > 0 else max(1, len(pending_files))
    print(f"[*] Pending: {len(pending_files)} clips | workers={workers} | checkpoint_every={chunk_size}")

    failed_records: list[dict[str, object]] = []
    pbar = tqdm(total=len(audio_files), initial=len(records), desc="Extracting DEAM Audio Features")

    for start_idx in range(0, len(pending_files), chunk_size):
        chunk = pending_files[start_idx : start_idx + chunk_size]
        if workers == 1:
            results = [_extract_single_safe(path) for path in chunk]
        else:
            results = Parallel(n_jobs=workers, backend="loky")(
                delayed(_extract_single_safe)(path) for path in chunk
            )

        for feat_row, err_row in results:
            if feat_row is not None:
                records.append(feat_row)
            if err_row is not None:
                failed_records.append(err_row)
            pbar.update(1)

        if records:
            df_ckpt = pd.DataFrame(records, columns=EXPECTED_COLUMNS)
            df_ckpt = df_ckpt.drop_duplicates(subset=["song_id"], keep="first").sort_values("song_id")
            _atomic_write_csv(df_ckpt, partial_path)

        if failed_records and fail_fast:
            break

    pbar.close()

    df = pd.DataFrame(records, columns=EXPECTED_COLUMNS)
    if not df.empty:
        df = df.drop_duplicates(subset=["song_id"], keep="first").sort_values("song_id").reset_index(drop=True)
    print(f"[SUMMARY] Berhasil: {len(df)} | Gagal: {len(failed_records)} (total dijadwalkan: {len(audio_files)})")

    if failed_records:
        error_report_path.write_text(json.dumps(failed_records, indent=2), encoding="utf-8")
        if not df.empty:
            _atomic_write_csv(df, partial_path)
            print(f"[!] Saved {len(df)} partial valid rows to: {partial_path}")
        raise RuntimeError(
            f"Feature extraction failed for {len(failed_records)} / {len(audio_files)} files. "
            f"Error report saved to: {error_report_path}"
        )

    _atomic_write_csv(df, out_path)
    if partial_path.exists():
        partial_path.unlink()
    if error_report_path.exists():
        error_report_path.unlink()
    print(f"[+] Saved acoustic features for {len(df)} songs to: {out_path}")
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract 15 Librosa acoustic features from DEAM MP3 files.")
    parser.add_argument(
        "--deam-root",
        type=str,
        default=None,
        help="Path to DEAM root directory (fallback: DEAM_ROOT env var, then repo default)",
    )
    parser.add_argument("--limit", type=int, default=None, help="Limit number of audio files to process")
    parser.add_argument("--output", type=str, default=None, help="Output CSV path")
    parser.add_argument("--n-jobs", type=int, default=-1, help="Parallel worker count (-1 = cpu_count - 1)")
    parser.add_argument("--checkpoint-every", type=int, default=100, help="Checkpoint interval in clips")
    parser.add_argument("--no-resume", action="store_true", help="Ignore existing .partial.csv checkpoint")
    parser.add_argument("--write-sha256", action="store_true", help="Write <output>.sha256 alongside CSV")
    parser.add_argument(
        "--wandb-mode",
        choices=["auto", "online", "offline", "disabled"],
        default="disabled",
        help="W&B logging mode (default: disabled)",
    )
    parser.add_argument("--wandb-group", type=str, default=None, help="Optional W&B run group")
    parser.add_argument("--upload-artifacts", action="store_true", help="Upload extracted CSV & SHA-256 as W&B Artifact")
    args = parser.parse_args()

    df_out = process_deam_audio_corpus(
        deam_root=args.deam_root,
        output_csv=args.output,
        limit=args.limit,
        n_jobs=args.n_jobs,
        checkpoint_every=args.checkpoint_every,
        resume=not args.no_resume,
    )

    src_dir = Path(__file__).resolve().parents[2]
    resolved_out = (
        Path(args.output)
        if args.output is not None
        else src_dir / "data" / "processed" / "deam_extracted_features.csv"
    )
    sha256_path: Path | None = None
    digest = compute_sha256(resolved_out)
    if args.write_sha256:
        sha256_path = resolved_out.with_suffix(resolved_out.suffix + ".sha256")
        sha256_path.write_text(f"{digest}  {resolved_out.name}\n", encoding="utf-8")
        print(f"[+] SHA-256: {digest} -> {sha256_path}")

    run, _ = init_wandb_run(
        job_type="feature-extraction",
        mode=args.wandb_mode,
        group=args.wandb_group,
        config={
            "n_songs": int(len(df_out)),
            "n_features": len(FEATURE_COLUMNS),
            "n_jobs": args.n_jobs,
            "checkpoint_every": args.checkpoint_every,
            "sha256": digest,
        },
        tags=["deam", "feature-extraction"],
    )
    if run is not None:
        run.log({"extraction/n_songs": float(len(df_out)), "extraction/all_finite": 1.0})
        if args.upload_artifacts:
            paths = [resolved_out] + ([sha256_path] if sha256_path else [])
            log_file_artifact(
                run,
                name="deam-extracted-features",
                artifact_type="dataset",
                paths=paths,
                metadata={"n_songs": int(len(df_out)), "sha256": digest},
                description="15 acoustic Librosa features extracted from DEAM MP3 clips (22.05 kHz, 45s).",
            )
        finish_wandb_run(run)
