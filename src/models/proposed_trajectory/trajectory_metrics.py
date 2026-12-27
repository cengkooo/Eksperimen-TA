"""
Trajectory-Specific Evaluation Metrics: Cumulative & Mean Boundary Jump Cost (CBJC / Mean BJC).
"""

from typing import Dict
import numpy as np
import pandas as pd


def calculate_boundary_jump_metrics(playlist_df: pd.DataFrame) -> Dict[str, float]:
    """
    Computes Cumulative Boundary Jump Cost (CBJC) and Mean BJC across consecutive
    outro(i) -> intro(i+1) transitions in a generated playlist.
    """
    if len(playlist_df) < 2:
        return {"cbjc": 0.0, "mean_bjc": 0.0, "max_bjc": 0.0}

    outros = playlist_df[["outro_v", "outro_a"]].values[:-1].astype(np.float64)
    intros = playlist_df[["intro_v", "intro_a"]].values[1:].astype(np.float64)
    jumps = np.linalg.norm(intros - outros, axis=1)

    return {
        "cbjc": float(np.sum(jumps)),
        "mean_bjc": float(np.mean(jumps)),
        "max_bjc": float(np.max(jumps)),
    }
