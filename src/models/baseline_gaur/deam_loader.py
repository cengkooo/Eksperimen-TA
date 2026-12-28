"""
DEAM Dataset Loader and Normalization Module.
Expected structure under `DEAM_ROOT` (default: `src/data/raw/DEAM/`):
  - DEAM_Annotations/annotations/annotations averaged per song/song_level/
      static_annotations_averaged_songs_1_2000.csv
      static_annotations_averaged_songs_2000_2058.csv
  - DEAM_Annotations/annotations/annotations averaged per song/dynamic (per second annotations)/
      valence.csv
      arousal.csv
  - DEAM_audio/MEMD_audio/{song_id}.mp3 (1,802 files)

Pre-extracted acoustic features CSV (default: `src/data/processed/deam_extracted_features.csv`)
is required unless `allow_synthetic=True` is passed explicitly for pipeline dry-runs.
"""

import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

SYNTHETIC_AUDIO_FEATURES = [
    "mfcc_1", "mfcc_2", "mfcc_3", "mfcc_4", "mfcc_5", "mfcc_6",
    "spectral_centroid", "spectral_rolloff", "spectral_flatness",
    "zero_crossing_rate", "rms_energy", "tempo_bpm",
    "chroma_1", "chroma_2", "chroma_3",
]


def get_default_deam_path() -> str:
    """Returns DEAM root path from `DEAM_ROOT` env var if set, else repo-relative `src/data/raw/DEAM`."""
    env_deam_root = os.environ.get("DEAM_ROOT")
    if env_deam_root:
        return str(Path(env_deam_root).expanduser())

    exp_root = Path(__file__).resolve().parents[3]
    candidates = [
        exp_root / "src" / "data" / "raw" / "DEAM",
        Path("src") / "data" / "raw" / "DEAM",
    ]
    for candidate in candidates:
        if candidate.exists():
            return str(candidate)
    return str(candidates[0])


def _get_default_features_csv_path() -> Path:
    """Returns repo-relative default path for extracted DEAM acoustic features CSV."""
    return Path(__file__).resolve().parents[2] / "data" / "processed" / "deam_extracted_features.csv"


def _validate_features_df(df_feat: pd.DataFrame, csv_path: Path) -> list[str]:
    """Validates schema and finite numeric values of an extracted features CSV."""
    if "song_id" not in df_feat.columns:
        raise ValueError(f"Features CSV '{csv_path}' is missing required 'song_id' column.")

    if df_feat["song_id"].isna().any():
        raise ValueError(f"Features CSV '{csv_path}' contains NaN values in 'song_id'.")

    df_feat["song_id"] = df_feat["song_id"].astype(int)
    if df_feat["song_id"].duplicated().any():
        dup_count = int(df_feat["song_id"].duplicated().sum())
        raise ValueError(f"Features CSV '{csv_path}' contains {dup_count} duplicate 'song_id' rows.")

    audio_cols = [c for c in df_feat.columns if c != "song_id"]
    if not audio_cols:
        raise ValueError(f"Features CSV '{csv_path}' has no acoustic feature columns.")

    for col in audio_cols:
        if not pd.api.types.is_numeric_dtype(df_feat[col]):
            raise ValueError(f"Feature column '{col}' in '{csv_path}' must be numeric.")
        values = df_feat[col].to_numpy(dtype=np.float64)
        if not np.all(np.isfinite(values)):
            raise ValueError(f"Feature column '{col}' in '{csv_path}' contains NaN or infinite values.")

    return audio_cols


def load_deam_static_annotations(deam_root: str | None = None) -> pd.DataFrame:
    """
    Loads and concatenates DEAM static annotations (1-2000 and 2000-2058).
    Converts valence and arousal from Likert [1, 9] to [-1.0, +1.0] scale:
        V_norm = (valence_mean - 5.0) / 4.0
        A_norm = (arousal_mean - 5.0) / 4.0
    """
    root = Path(deam_root) if deam_root is not None else Path(get_default_deam_path())
    song_level_dir = (
        root / "DEAM_Annotations" / "annotations" / "annotations averaged per song" / "song_level"
    )

    csv_1 = song_level_dir / "static_annotations_averaged_songs_1_2000.csv"
    csv_2 = song_level_dir / "static_annotations_averaged_songs_2000_2058.csv"

    if not csv_1.exists():
        raise FileNotFoundError(f"DEAM static annotations not found at: {csv_1}")

    df1 = pd.read_csv(csv_1)
    df2 = pd.read_csv(csv_2) if csv_2.exists() else pd.DataFrame()

    df = pd.concat([df1, df2], ignore_index=True)
    df.columns = [c.strip() for c in df.columns]

    df["song_id"] = df["song_id"].astype(int)
    df = df.drop_duplicates(subset=["song_id"]).reset_index(drop=True)

    df["valence"] = np.clip((df["valence_mean"] - 5.0) / 4.0, -1.0, 1.0)
    df["arousal"] = np.clip((df["arousal_mean"] - 5.0) / 4.0, -1.0, 1.0)

    df["track_id"] = df["song_id"].apply(lambda x: f"DEAM_{x:04d}")
    df["song_title"] = df["song_id"].apply(lambda x: f"DEAM Clip {x}")
    df["artist_name"] = "Artist DEAM"

    return df


def load_or_generate_deam_dataset(
    deam_root: str | None = None,
    features_csv_path: str | None = None,
    random_state: int = 42,
    allow_synthetic: bool = False,
) -> tuple[pd.DataFrame, list[str]]:
    """
    Loads DEAM static annotations and merges them with pre-extracted acoustic features.

    By default (`allow_synthetic=False`), raises FileNotFoundError if the extracted
    features CSV does not exist, preventing silent synthetic data from entering
    research outputs. Pass `allow_synthetic=True` only for pipeline dry-runs or
    unit tests. Sets `df.attrs["feature_source"]` to `"deam_extracted"` or
    `"synthetic_test"` (plus `is_synthetic_audio` and `features_csv_path`).
    """
    if features_csv_path is not None:
        csv_path = Path(features_csv_path)
        if not csv_path.exists():
            raise FileNotFoundError(
                f"Requested DEAM features CSV not found at: {csv_path}. "
                "Run `python -m src.models.baseline_gaur.deam_extractor` to extract real features."
            )
    else:
        csv_path = _get_default_features_csv_path()

    if csv_path.exists():
        df_static = load_deam_static_annotations(deam_root)
        df_feat = pd.read_csv(csv_path)
        df_feat.columns = [c.strip() for c in df_feat.columns]
        audio_cols = _validate_features_df(df_feat, csv_path)

        merged = pd.merge(df_static, df_feat, on="song_id", how="inner")
        if merged.empty:
            raise ValueError(
                f"Merging static annotations with '{csv_path}' produced 0 matching song_id rows."
            )
        merged.attrs["feature_source"] = "deam_extracted"
        merged.attrs["is_synthetic_audio"] = False
        merged.attrs["features_csv_path"] = str(csv_path)
        return merged, audio_cols

    if not allow_synthetic:
        raise FileNotFoundError(
            f"Pre-extracted DEAM acoustic features CSV not found at: {csv_path}. "
            "Silent synthetic fallback is disabled to protect research integrity. "
            "Extract real MP3 features first with "
            "`python -m src.models.baseline_gaur.deam_extractor`, "
            "or pass `allow_synthetic=True` (CLI: `--allow-synthetic`) strictly for pipeline dry-runs."
        )

    msg = (
        "[WARNING: SYNTHETIC FEATURES - BUKAN DATA DEAM ASLI] "
        "Using SIMULATED acoustic audio features (allow_synthetic=True). "
        "V-A annotations are real DEAM data, but acoustic features are random placeholders. "
        "DO NOT use these results for thesis tables or Chapter IV."
    )
    warnings.warn(msg, UserWarning, stacklevel=2)
    print(msg)

    df_static = load_deam_static_annotations(deam_root)
    n_tracks = len(df_static)
    rng = np.random.default_rng(random_state)
    audio_matrix = rng.normal(loc=0.0, scale=1.0, size=(n_tracks, len(SYNTHETIC_AUDIO_FEATURES)))
    audio_matrix[:, 10] += df_static["arousal"].values * 0.5  # rms_energy vs arousal
    audio_matrix[:, 6] += df_static["valence"].values * 0.3   # spectral_centroid vs valence

    for idx, col in enumerate(SYNTHETIC_AUDIO_FEATURES):
        df_static[col] = audio_matrix[:, idx]

    df_static.attrs["feature_source"] = "synthetic_test"
    df_static.attrs["is_synthetic_audio"] = True
    df_static.attrs["features_csv_path"] = None
    return df_static, list(SYNTHETIC_AUDIO_FEATURES)


def load_deam_dynamic_annotations(deam_root: str | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Loads DEAM dynamic time-series annotations (2 Hz sampling, 500 ms intervals).
    Returns (df_valence_dynamic, df_arousal_dynamic).
    Used as the bridge for the proposed dynamic trajectory alignment model.
    """
    root = Path(deam_root) if deam_root is not None else Path(get_default_deam_path())
    dynamic_dir = (
        root
        / "DEAM_Annotations"
        / "annotations"
        / "annotations averaged per song"
        / "dynamic (per second annotations)"
    )
    val_path = dynamic_dir / "valence.csv"
    aro_path = dynamic_dir / "arousal.csv"

    if not val_path.exists() or not aro_path.exists():
        raise FileNotFoundError(f"Dynamic annotations not found in: {dynamic_dir}")

    df_val = pd.read_csv(val_path)
    df_aro = pd.read_csv(aro_path)
    return df_val, df_aro
