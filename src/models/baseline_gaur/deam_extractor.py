"""
Acoustic Audio Feature Extraction Module for DEAM Dataset.
Reads raw MP3 files from `{DEAM_ROOT}/DEAM_audio/MEMD_audio/{song_id}.mp3`,
extracts 15 representative acoustic features (MFCC 1-6, Spectral Centroid, Rolloff,
Flatness, ZCR, RMS, Tempo, Chroma 1-3), and saves them to
`src/data/processed/deam_extracted_features.csv`.

No silent random fallback is allowed: decode failures or non-finite feature values
raise explicit errors and are logged to a JSON failure report.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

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
else:
    _EXP_ROOT = str(Path(__file__).resolve().parents[3])
    if _EXP_ROOT not in sys.path:
        sys.path.insert(0, _EXP_ROOT)
    from src.models.baseline_gaur.deam_loader import get_default_deam_path

FEATURE_COLUMNS = [
    "mfcc_1", "mfcc_2", "mfcc_3", "mfcc_4", "mfcc_5", "mfcc_6",
    "spectral_centroid", "spectral_rolloff", "spectral_flatness",
    "zero_crossing_rate", "rms_energy", "tempo_bpm",
    "chroma_1", "chroma_2", "chroma_3",
]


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


def process_deam_audio_corpus(
    deam_root: str | Path | None = None,
    output_csv: str | Path | None = None,
    limit: int | None = None,
    fail_fast: bool = True,
) -> pd.DataFrame:
    """
    Extracts features across DEAM MP3 files and writes them to CSV.

    If any file fails extraction, saves valid rows to `<stem>.partial.csv` and
    error details to `<stem>_errors.json`, prints a `berhasil / gagal` summary,
    and raises RuntimeError instead of writing a corrupted/incomplete target CSV
    or synthesizing random features. When `fail_fast=True` (default), stops at
    the first failed file.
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

    records: list[dict[str, float | int]] = []
    failed_records: list[dict[str, object]] = []

    for audio_path in tqdm(audio_files, desc="Extracting DEAM Audio Features"):
        try:
            song_id = int(audio_path.stem)
        except ValueError:
            failed_records.append({
                "file": str(audio_path),
                "song_id": None,
                "error": "Non-integer MP3 filename stem",
            })
            if fail_fast:
                break
            continue

        try:
            feat = extract_features_from_audio(audio_path)
            feat_row: dict[str, float | int] = {"song_id": song_id, **feat}
            records.append(feat_row)
        except (FileNotFoundError, RuntimeError, ValueError) as exc:
            failed_records.append({
                "file": str(audio_path),
                "song_id": song_id,
                "error": str(exc),
            })
            if fail_fast:
                break

    src_dir = Path(__file__).resolve().parents[2]
    out_path = (
        Path(output_csv)
        if output_csv is not None
        else src_dir / "data" / "processed" / "deam_extracted_features.csv"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)

    df = pd.DataFrame(records, columns=["song_id", *FEATURE_COLUMNS])
    print(f"[SUMMARY] Berhasil: {len(records)} | Gagal: {len(failed_records)} (total dijadwalkan: {len(audio_files)})")

    if failed_records:
        error_report_path = out_path.with_name(f"{out_path.stem}_errors.json")
        error_report_path.write_text(json.dumps(failed_records, indent=2), encoding="utf-8")
        if not df.empty:
            partial_path = out_path.with_name(f"{out_path.stem}.partial.csv")
            df.to_csv(partial_path, index=False)
            print(f"[!] Saved {len(df)} partial valid rows to: {partial_path}")
        raise RuntimeError(
            f"Feature extraction failed for {len(failed_records)} / {len(audio_files)} files. "
            f"Error report saved to: {error_report_path}"
        )

    df.to_csv(out_path, index=False)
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
    args = parser.parse_args()
    process_deam_audio_corpus(deam_root=args.deam_root, output_csv=args.output, limit=args.limit)
