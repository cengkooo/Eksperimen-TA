"""
Million Song Dataset (MSD) 78-Feature Extractor matching Shaurya Gaur (2023) §5.2.2.

Extracts for tracks overlapping DMDD (`MSD_track_id`):
  - 8 track-level features (Table 6): key, key_confidence, loudness, mode,
    mode_confidence, tempo, time_signature, time_signature_confidence
  - 10 segment loudness aggregations (Table 7): loudness_max & loudness_max_time
    (avg, var, min, max, med)
  - 60 segment timbre aggregations (Table 7): 12 MFCC timbre dims × (avg, var, min, max, med)
Total = 78 features.

Supports `.tar.gz` archives (including `millionsongsubset.zip`, which is a gzip-compressed tar),
`.zip` archives, and extracted directories of `.h5` files. Requires `h5py`.
"""

from __future__ import annotations

import argparse
import io
import sys
import tarfile
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

if __package__:
    from .dmdd_loader import load_dmdd_raw
else:
    _EXP_ROOT = str(Path(__file__).resolve().parents[3])
    if _EXP_ROOT not in sys.path:
        sys.path.insert(0, _EXP_ROOT)
    from src.models.baseline_gaur.dmdd_loader import load_dmdd_raw

TRACK_FIELDS = [
    "key",
    "key_confidence",
    "loudness",
    "mode",
    "mode_confidence",
    "tempo",
    "time_signature",
    "time_signature_confidence",
]


def _agg_stats(arr: np.ndarray, prefix: str) -> dict[str, float]:
    vec = np.asarray(arr, dtype=np.float64)
    if vec.size == 0:
        raise ValueError(f"Empty segment array for '{prefix}'.")
    return {
        f"{prefix}_avg": float(np.mean(vec)),
        f"{prefix}_var": float(np.var(vec)),
        f"{prefix}_min": float(np.min(vec)),
        f"{prefix}_max": float(np.max(vec)),
        f"{prefix}_med": float(np.median(vec)),
    }


def extract_msd_78_from_h5_bytes(h5_bytes: bytes, track_id: str) -> dict[str, float | str]:
    """Extracts 78 Gaur (2023) MSD features from raw HDF5 file bytes."""
    try:
        import h5py
    except ImportError as exc:
        raise ImportError(
            "Package 'h5py' is required to read MSD HDF5 files. "
            "Install with: uv pip install h5py"
        ) from exc

    row: dict[str, float | str] = {"MSD_track_id": track_id}
    with h5py.File(io.BytesIO(h5_bytes), "r") as hf:
        songs = hf["analysis"]["songs"][0]
        for field in TRACK_FIELDS:
            val = float(songs[field])
            if not np.isfinite(val):
                raise ValueError(f"Non-finite '{field}' in MSD track {track_id}.")
            row[field] = val

        loud_max = np.asarray(hf["analysis"]["segments_loudness_max"][:], dtype=np.float64)
        loud_time = np.asarray(hf["analysis"]["segments_loudness_max_time"][:], dtype=np.float64)
        timbre = np.asarray(hf["analysis"]["segments_timbre"][:], dtype=np.float64)

        row.update(_agg_stats(loud_max, "segments_loudness_max"))
        row.update(_agg_stats(loud_time, "segments_loudness_max_time"))
        for dim in range(12):
            row.update(_agg_stats(timbre[:, dim], f"segments_timbre_{dim}"))

    numeric_vals = [float(v) for k, v in row.items() if k != "MSD_track_id"]
    if len(numeric_vals) != 78 or not np.all(np.isfinite(numeric_vals)):
        raise ValueError(f"Extracted MSD feature vector invalid for {track_id} (len={len(numeric_vals)}).")
    return row


def extract_msd_features_for_dmdd(
    msd_path: str | Path,
    dmdd_path: str | Path,
    output_csv: str | Path,
    limit: int | None = None,
) -> pd.DataFrame:
    """Scans MSD archive/dir and extracts 78 features for tracks overlapping DMDD."""
    dmdd_df = load_dmdd_raw(dmdd_path=dmdd_path)
    target_ids = set(dmdd_df["MSD_track_id"].astype(str))
    msd = Path(msd_path)
    if not msd.exists():
        raise FileNotFoundError(f"MSD archive or directory not found: {msd}")

    rows: list[dict[str, float | str]] = []
    errors: list[str] = []
    scanned = 0

    def _handle(name: str, reader) -> None:
        nonlocal scanned
        if not name.endswith(".h5"):
            return
        scanned += 1
        tid = Path(name).stem
        if tid not in target_ids:
            return
        try:
            rows.append(extract_msd_78_from_h5_bytes(reader(), tid))
        except Exception as exc:
            errors.append(f"{tid}: {exc}")

    if msd.is_file() and tarfile.is_tarfile(msd):
        with tarfile.open(msd, "r:*") as tf:
            for member in tf:
                if not member.isfile():
                    continue
                if limit is not None and len(rows) >= limit:
                    break
                if member.name.endswith(".h5") and Path(member.name).stem in target_ids:
                    extracted = tf.extractfile(member)
                    if extracted is not None:
                        _handle(member.name, extracted.read)
                elif member.name.endswith(".h5"):
                    scanned += 1
    elif msd.is_file() and zipfile.is_zipfile(msd):
        with zipfile.ZipFile(msd) as zf:
            for name in zf.namelist():
                if limit is not None and len(rows) >= limit:
                    break
                if name.endswith(".h5") and Path(name).stem in target_ids:
                    _handle(name, lambda n=name: zf.read(n))
                elif name.endswith(".h5"):
                    scanned += 1
    elif msd.is_dir():
        for h5_file in msd.rglob("*.h5"):
            if limit is not None and len(rows) >= limit:
                break
            _handle(str(h5_file), h5_file.read_bytes)
    else:
        raise ValueError(f"Unsupported MSD format (expected tar/gz, zip, or directory): {msd}")

    out_path = Path(output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    print(f"[SUMMARY] MSD scanned={scanned} | overlap_extracted={len(df)} | errors={len(errors)}")
    if errors:
        print("[WARN] First 5 MSD extraction errors:", errors[:5])
    if df.empty:
        raise RuntimeError(f"No overlapping MSD HDF5 tracks extracted from: {msd}")
    df.to_csv(out_path, index=False)
    print(f"[+] Saved {len(df)} × {df.shape[1]} MSD feature table to: {out_path}")
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract 78 Gaur (2023) MSD features overlapping DMDD.")
    parser.add_argument("--msd-path", required=True, help="Path to MSD tar.gz/zip (e.g. millionsongsubset.zip) or dir")
    parser.add_argument("--dmdd-path", required=True, help="Path to deezer.zip or extracted DMDD directory")
    parser.add_argument("--output", required=True, help="Output CSV path")
    parser.add_argument("--limit", type=int, default=None, help="Optional max overlapping tracks to extract")
    args = parser.parse_args()
    extract_msd_features_for_dmdd(
        msd_path=args.msd_path,
        dmdd_path=args.dmdd_path,
        output_csv=args.output,
        limit=args.limit,
    )
