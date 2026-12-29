"""
Deezer Mood Detection Dataset (DMDD / Deezer 2018) Loader.
Reference: Delbouys et al. (ISMIR 2018), used as the primary emotion dataset
by Shaurya Gaur (2023) §5.1 (18,644 songs, 2,720 unique Valence-Arousal points).

Expected CSV schema (`train.csv`, `validation.csv`, `test.csv`):
  dzr_sng_id, MSD_sng_id, MSD_track_id, valence, arousal, artist_name, track_name

Raw `valence` and `arousal` values are preserved in `valence_raw` / `arousal_raw`
for exact Table 2 replication, while `valence` and `arousal` are linearly scaled
to [-1.0, +1.0] (matching Gaur Figure 4 and quadrant logic).
"""

from __future__ import annotations

import io
import zipfile
from pathlib import Path
from typing import Any
from urllib.request import urlopen

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = [
    "dzr_sng_id",
    "MSD_sng_id",
    "MSD_track_id",
    "valence",
    "arousal",
    "artist_name",
    "track_name",
]

DMDD_RAW_URLS = {
    "train.csv": "https://raw.githubusercontent.com/deezer/deezer_mood_detection_dataset/master/train.csv",
    "validation.csv": "https://raw.githubusercontent.com/deezer/deezer_mood_detection_dataset/master/validation.csv",
    "test.csv": "https://raw.githubusercontent.com/deezer/deezer_mood_detection_dataset/master/test.csv",
}


def download_dmdd_csvs(target_dir: str | Path) -> Path:
    """Downloads official DMDD train/validation/test CSV files from GitHub."""
    dest = Path(target_dir)
    dest.mkdir(parents=True, exist_ok=True)
    for filename, url in DMDD_RAW_URLS.items():
        out_path = dest / filename
        with urlopen(url, timeout=30) as resp:  # noqa: S310 (trusted HTTPS GitHub raw URL)
            out_path.write_bytes(resp.read())
    return dest


def _read_dmdd_splits(dmdd_path: Path) -> pd.DataFrame:
    """Loads train/validation/test CSVs from either a zip archive or a directory."""
    if not dmdd_path.exists():
        raise FileNotFoundError(f"DMDD path not found: {dmdd_path}")

    frames: list[pd.DataFrame] = []
    if dmdd_path.is_file() and zipfile.is_zipfile(dmdd_path):
        with zipfile.ZipFile(dmdd_path) as zf:
            members = {Path(n).name: n for n in zf.namelist() if n.endswith(".csv")}
            for split_name in ("train.csv", "validation.csv", "test.csv"):
                if split_name not in members:
                    raise FileNotFoundError(f"Missing '{split_name}' inside zip archive: {dmdd_path}")
                with zf.open(members[split_name]) as handle:
                    df_split = pd.read_csv(io.TextIOWrapper(handle, encoding="utf-8"))
                    df_split["dmdd_split"] = split_name.removesuffix(".csv")
                    frames.append(df_split)
    elif dmdd_path.is_dir():
        for split_name in ("train.csv", "validation.csv", "test.csv"):
            matches = [dmdd_path / split_name, *dmdd_path.rglob(split_name)]
            found = next((p for p in matches if p.exists()), None)
            if found is None:
                raise FileNotFoundError(f"Missing '{split_name}' under directory: {dmdd_path}")
            df_split = pd.read_csv(found)
            df_split["dmdd_split"] = split_name.removesuffix(".csv")
            frames.append(df_split)
    else:
        raise ValueError(f"Unsupported DMDD path (expected deezer.zip or directory): {dmdd_path}")

    df = pd.concat(frames, ignore_index=True)
    df.columns = [c.strip() for c in df.columns]
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"DMDD CSV is missing required columns: {missing}")
    return df


def _scale_to_minus_one_plus_one(values: pd.Series) -> np.ndarray:
    arr = values.to_numpy(dtype=np.float64)
    vmin = float(np.min(arr))
    vmax = float(np.max(arr))
    if vmax - vmin == 0.0:
        return np.zeros_like(arr)
    return 2.0 * (arr - vmin) / (vmax - vmin) - 1.0


def load_dmdd_raw(
    dmdd_path: str | Path | None = None,
    download_if_missing: bool = False,
) -> pd.DataFrame:
    """Loads raw DMDD songs (18,644 rows) preserving raw V-A and adding [-1, 1] scaled V-A."""
    if dmdd_path is None:
        exp_root = Path(__file__).resolve().parents[3]
        candidates = [
            exp_root / "src" / "data" / "raw" / "DMDD",
            exp_root.parent / "dataset" / "deezer.zip",
        ]
        resolved = next((c for c in candidates if c.exists()), candidates[0])
    else:
        resolved = Path(dmdd_path)

    if not resolved.exists():
        if download_if_missing:
            resolved = download_dmdd_csvs(resolved)
        else:
            raise FileNotFoundError(
                f"DMDD dataset not found at: {resolved}. "
                "Pass --dmdd-path pointing to deezer.zip/folder or enable download_if_missing=True."
            )

    df = _read_dmdd_splits(resolved)
    df["valence_raw"] = df["valence"].astype(float)
    df["arousal_raw"] = df["arousal"].astype(float)

    if not np.all(np.isfinite(df["valence_raw"].to_numpy())) or not np.all(
        np.isfinite(df["arousal_raw"].to_numpy())
    ):
        raise ValueError("DMDD dataset contains NaN or infinite valence/arousal values.")

    # Gaur Figure 4 plots Valence and Arousal scaled to [-1, +1].
    df["valence"] = _scale_to_minus_one_plus_one(df["valence_raw"])
    df["arousal"] = _scale_to_minus_one_plus_one(df["arousal_raw"])
    df["dzr_sng_id"] = df["dzr_sng_id"].astype(str)
    df["MSD_sng_id"] = df["MSD_sng_id"].astype(str)
    df["MSD_track_id"] = df["MSD_track_id"].astype(str)
    df["track_id"] = df["dzr_sng_id"].apply(lambda x: f"DZR_{x}")
    df["song_title"] = df["track_name"].fillna("Unknown").astype(str)
    df["artist_name"] = df["artist_name"].fillna("Unknown").astype(str)
    df.attrs["dmdd_source_path"] = str(resolved)
    return df


def compute_dmdd_distribution_stats(df: pd.DataFrame) -> dict[str, Any]:
    """Computes summary statistics matching Gaur (2023) Table 2 and Table 3."""
    val_col = "valence_raw" if "valence_raw" in df.columns else "valence"
    aro_col = "arousal_raw" if "arousal_raw" in df.columns else "arousal"

    def _stats(series: pd.Series) -> dict[str, float]:
        return {
            "mean": float(series.mean()),
            "std": float(series.std(ddof=1)),
            "min": float(series.min()),
            "median": float(series.median()),
            "max": float(series.max()),
        }

    pt_df = (
        df.groupby([val_col, aro_col], as_index=False)
        .size()
        .rename(columns={"size": "frequency"})
    )

    def _quadrant_table(v: pd.Series, a: pd.Series) -> dict[str, int]:
        return {
            "Q1_Happy": int(((v >= 0) & (a >= 0)).sum()),
            "Q2_Angry": int(((v < 0) & (a >= 0)).sum()),
            "Q3_Sad": int(((v < 0) & (a < 0)).sum()),
            "Q4_Calm": int(((v >= 0) & (a < 0)).sum()),
        }

    return {
        "dataset": "DMDD / Deezer 2018 (Delbouys et al., 2018)",
        "total_songs": int(len(df)),
        "unique_points_raw": int(len(pt_df)),
        "unique_points_rounded_4dp": int(
            df.assign(_vr=df["valence"].round(4), _ar=df["arousal"].round(4))
            .groupby(["_vr", "_ar"])
            .ngroups
        ),
        "all_songs": {
            "valence": _stats(df[val_col]),
            "arousal": _stats(df[aro_col]),
        },
        "unique_points": {
            "valence": _stats(pt_df[val_col]),
            "arousal": _stats(pt_df[aro_col]),
            "frequency": _stats(pt_df["frequency"]),
        },
        "quadrants_songs_raw_sign": _quadrant_table(df[val_col], df[aro_col]),
        "quadrants_unique_points_raw_sign": _quadrant_table(pt_df[val_col], pt_df[aro_col]),
    }


def load_dmdd_dataset(
    dmdd_path: str | Path | None = None,
    features_csv_path: str | Path | None = None,
    mood_only: bool = True,
    download_if_missing: bool = False,
) -> tuple[pd.DataFrame, list[str]]:
    """
    Loads DMDD ready for `GaurPreprocessor` and `SongDatasetClass`.

    - When `features_csv_path` is provided: inner-joins on `MSD_track_id`, `MSD_sng_id`,
      or `dzr_sng_id` and validates finite numeric columns (fail-closed).
    - When `mood_only=True` and no external features CSV is given: duplicates scaled
      `valence` and `arousal` into `mood_v`, `mood_a` (exact Gaur Table 15 `Deezer` row).
    """
    df = load_dmdd_raw(dmdd_path=dmdd_path, download_if_missing=download_if_missing)

    if features_csv_path is not None:
        csv_path = Path(features_csv_path)
        if not csv_path.exists():
            raise FileNotFoundError(f"External DMDD features CSV not found: {csv_path}")
        feat_df = pd.read_csv(csv_path)
        feat_df.columns = [c.strip() for c in feat_df.columns]
        join_key = next(
            (k for k in ("MSD_track_id", "MSD_sng_id", "dzr_sng_id") if k in feat_df.columns),
            None,
        )
        if join_key is None:
            raise ValueError(
                f"External features CSV '{csv_path}' must contain one of: MSD_track_id, MSD_sng_id, dzr_sng_id."
            )
        feat_df[join_key] = feat_df[join_key].astype(str)
        audio_cols = [c for c in feat_df.columns if c != join_key]
        if not audio_cols:
            raise ValueError(f"External features CSV '{csv_path}' has no feature columns.")
        for col in audio_cols:
            if not pd.api.types.is_numeric_dtype(feat_df[col]):
                raise ValueError(f"Feature column '{col}' in '{csv_path}' must be numeric.")
            if not np.all(np.isfinite(feat_df[col].to_numpy(dtype=np.float64))):
                raise ValueError(f"Feature column '{col}' in '{csv_path}' contains NaN or infinite values.")

        merged = pd.merge(df, feat_df, on=join_key, how="inner")
        if merged.empty:
            raise ValueError(f"Joining DMDD with '{csv_path}' on '{join_key}' produced 0 rows.")
        merged.attrs["feature_source"] = "dmdd_external_features"
        merged.attrs["is_synthetic_audio"] = False
        merged.attrs["features_csv_path"] = str(csv_path)
        return merged, audio_cols

    if not mood_only:
        raise FileNotFoundError(
            "DMDD contains only Valence-Arousal annotations (no Spotify/MSD audio features). "
            "Pass --features-csv or use --dmdd-mood-only for Gaur Table 15 'Deezer' baseline."
        )

    df["mood_v"] = df["valence"].astype(float)
    df["mood_a"] = df["arousal"].astype(float)
    df.attrs["feature_source"] = "dmdd_mood_only"
    df.attrs["is_synthetic_audio"] = False
    df.attrs["features_csv_path"] = None
    return df, ["mood_v", "mood_a"]
