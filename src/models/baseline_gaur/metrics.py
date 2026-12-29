"""
Evaluation Metrics for Playlist Quality
Paper / Thesis: Shaurya Gaur (2023), "Mood-Dynamic Playlist: Interpolating a Path of Emotions Using a KNN Algorithm"

Metrics Implemented:
1. Smoothness (Path Adherence, Gaur §8.2.1 Eq. 6):
   - Mood space : |PCC(Valence, Arousal)| in [0, 1].
   - Audio space: mean |PCC| across all unique pairs of audio feature dimensions.

2. Evenness (Step Size Consistency, Gaur §8.2.2 Eq. 7):
   - Printed Eq. (7) in Gaur's thesis PDF writes `sqrt(N)`, whereas the accompanying
     text states "average these distances by the number of features" (`D`).
     We follow the mathematical intent (`sqrt(D)`) for dimensionality-comparable RMSE:
       RMSE_k = || S_{k+1} - S_k ||_2 / sqrt(D)
       Var(RMSE) = sample variance of consecutive RMSE_k values (lower is better).
"""

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.stats import pearsonr


def calculate_smoothness_pcc(
    playlist_df: pd.DataFrame,
    val_col: str = "valence",
    aro_col: str = "arousal",
) -> float:
    """Computes Mood Smoothness via |PCC(Valence, Arousal)| in [0, 1]."""
    v = playlist_df[val_col].values.astype(np.float64)
    a = playlist_df[aro_col].values.astype(np.float64)

    if len(v) < 3:
        return 1.0

    std_v = np.std(v)
    std_a = np.std(a)
    if std_v < 1e-6 or std_a < 1e-6:
        return 1.0

    r, _ = pearsonr(v, a)
    if np.isnan(r):
        return 0.0
    return float(np.abs(r))


def calculate_audio_smoothness_pcc(
    playlist_df: pd.DataFrame,
    audio_feature_cols: List[str],
) -> float:
    """
    Computes Audio Smoothness per Gaur (2023) §8.2.1:
    mean absolute Pearson Correlation Coefficient across all unique pairs of audio features.
    """
    n_songs = len(playlist_df)
    n_feats = len(audio_feature_cols)
    if n_songs < 3 or n_feats < 2:
        return 0.0

    matrix = playlist_df[audio_feature_cols].to_numpy(dtype=np.float64)
    stds = np.std(matrix, axis=0)
    valid_indices = np.where(stds >= 1e-6)[0]
    if len(valid_indices) < 2:
        return 0.0

    sub = matrix[:, valid_indices]
    corr = np.corrcoef(sub, rowvar=False)
    triu_i, triu_j = np.triu_indices(sub.shape[1], k=1)
    pair_corrs = np.abs(corr[triu_i, triu_j])
    pair_corrs = pair_corrs[np.isfinite(pair_corrs)]
    if pair_corrs.size == 0:
        return 0.0
    return float(np.mean(pair_corrs))


def calculate_evenness_variance(
    playlist_df: pd.DataFrame,
    feature_cols: List[str],
) -> Tuple[float, float]:
    """
    Computes Evenness via Normalized Step-Size RMSE Variance (Gaur §8.2.2 Eq. 7).
    Returns `(evenness_variance, mean_rmse)`.
    """
    matrix = playlist_df[feature_cols].values.astype(np.float64)
    n_songs = len(matrix)
    d = len(feature_cols)

    if n_songs < 2 or d == 0:
        return 0.0, 0.0

    diffs = matrix[1:] - matrix[:-1]
    l2_norms = np.linalg.norm(diffs, axis=1)
    step_rmse = l2_norms / np.sqrt(d)

    evenness_var = float(np.var(step_rmse, ddof=1)) if len(step_rmse) > 1 else 0.0
    mean_rmse = float(np.mean(step_rmse))
    return evenness_var, mean_rmse


def evaluate_playlist(
    playlist_df: pd.DataFrame,
    audio_feature_cols: List[str],
    va_cols: List[str] | None = None,
) -> Dict[str, float]:
    """Aggregates Mood/Audio Smoothness and Evenness evaluation metrics for a playlist."""
    cols_va = va_cols if va_cols is not None else ["valence", "arousal"]
    smoothness_va = calculate_smoothness_pcc(playlist_df, val_col=cols_va[0], aro_col=cols_va[1])
    smoothness_audio = calculate_audio_smoothness_pcc(playlist_df, audio_feature_cols)
    va_var, va_mean = calculate_evenness_variance(playlist_df, cols_va)
    audio_var, audio_mean = calculate_evenness_variance(playlist_df, audio_feature_cols)

    return {
        "smoothness_va_pcc": smoothness_va,
        "smoothness_audio_pcc": smoothness_audio,
        "evenness_va_var": va_var,
        "evenness_va_mean_rmse": va_mean,
        "evenness_audio_var": audio_var,
        "evenness_audio_mean_rmse": audio_mean,
    }
