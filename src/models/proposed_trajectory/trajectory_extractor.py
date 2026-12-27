"""
Dynamic Mood Trajectory Extractor for DEAM 2 Hz Annotations.

Extracts internal emotional trajectories from DEAM 2 Hz (500 ms) time-series
annotations over the stable 30-second window (15.0s - 44.5s, 60 timestamps):
  1. Applies 1D moving-average smoothing (window = 3 timestamps / 1.5s)
     matching Equation (3.2) in Chapter 3.
  2. Computes Intro vector: mean (Valence, Arousal) over 6 timestamps (15.0s - 17.5s).
  3. Computes Outro vector: mean (Valence, Arousal) over 6 timestamps (42.0s - 44.5s).
  4. Computes Trajectory direction vector: d_song = outro_va - intro_va.

Note: DEAM dynamic CSVs (valence.csv, arousal.csv) are already normalized in [-1.0, +1.0].
"""

from typing import Dict
import numpy as np
import pandas as pd


STABLE_COLS = [f"sample_{ms}ms" for ms in range(15000, 45000, 500)]
INTRO_COLS = STABLE_COLS[:6]   # 15.0s - 17.5s (6 timestamps)
OUTRO_COLS = STABLE_COLS[-6:]  # 42.0s - 44.5s (6 timestamps)


def _apply_moving_average(values: np.ndarray, window: int = 3) -> np.ndarray:
    """Applies centered 1D moving-average smoothing across time steps per track."""
    if window <= 1 or values.shape[1] < window:
        return values.astype(np.float64, copy=True)

    df_seq = pd.DataFrame(values.astype(np.float64))
    smoothed = df_seq.T.rolling(window=window, center=True, min_periods=1).mean().T
    return smoothed.to_numpy(dtype=np.float64)


def extract_deam_trajectories(
    df_valence_dyn: pd.DataFrame,
    df_arousal_dyn: pd.DataFrame,
    smoothing_window: int = 3,
) -> Dict[str, dict]:
    """
    Extracts smoothed intro, outro, and trajectory direction vectors per DEAM track_id.

    Args:
        df_valence_dyn: DataFrame loaded from DEAM dynamic valence.csv.
        df_arousal_dyn: DataFrame loaded from DEAM dynamic arousal.csv.
        smoothing_window: Centered moving-average window size (default 3 = 1.5s).

    Returns:
        Dictionary mapping track_id ('DEAM_XXXX') to:
            - 'intro_va': np.ndarray of shape (2,)
            - 'outro_va': np.ndarray of shape (2,)
            - 'traj_vec': np.ndarray of shape (2,)
            - 'traj_norm': float
    """
    df_v = df_valence_dyn.copy()
    df_a = df_arousal_dyn.copy()
    df_v.columns = [c.strip() for c in df_v.columns]
    df_a.columns = [c.strip() for c in df_a.columns]

    df_v["song_id"] = df_v["song_id"].astype(int)
    df_a["song_id"] = df_a["song_id"].astype(int)

    merged = pd.merge(
        df_v[["song_id"] + STABLE_COLS],
        df_a[["song_id"] + STABLE_COLS],
        on="song_id",
        suffixes=("_v", "_a"),
    )

    v_stable_cols = [f"{c}_v" for c in STABLE_COLS]
    a_stable_cols = [f"{c}_a" for c in STABLE_COLS]

    v_smoothed = _apply_moving_average(merged[v_stable_cols].to_numpy(dtype=np.float64), window=smoothing_window)
    a_smoothed = _apply_moving_average(merged[a_stable_cols].to_numpy(dtype=np.float64), window=smoothing_window)

    trajectories: Dict[str, dict] = {}
    for idx, song_id in enumerate(merged["song_id"].astype(int)):
        track_id = f"DEAM_{song_id:04d}"

        intro_v = float(np.nanmean(v_smoothed[idx, :6]))
        intro_a = float(np.nanmean(a_smoothed[idx, :6]))
        outro_v = float(np.nanmean(v_smoothed[idx, -6:]))
        outro_a = float(np.nanmean(a_smoothed[idx, -6:]))

        intro_va = np.array([intro_v, intro_a], dtype=np.float64)
        outro_va = np.array([outro_v, outro_a], dtype=np.float64)
        traj_vec = outro_va - intro_va

        trajectories[track_id] = {
            "intro_va": intro_va,
            "outro_va": outro_va,
            "traj_vec": traj_vec,
            "traj_norm": float(np.linalg.norm(traj_vec)),
        }

    return trajectories
