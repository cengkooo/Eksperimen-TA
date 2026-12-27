"""
Trajectory Alignment & Boundary Jump Cost (BJC) Scoring Functions.

Implements Stage 2 composite re-ranking combining:
  1. Acoustic similarity (1 - cosine distance in 12D PCA space)
  2. Trajectory direction alignment Sim_traj (cosine similarity between song trajectory and target path)
  3. Boundary Jump Cost BJC (L2 distance between previous song's outro and candidate's intro)
"""

import numpy as np
from scipy.spatial.distance import cosine as cosine_dist


def cosine_similarity_trajectory(song_traj: np.ndarray, target_dir: np.ndarray) -> float:
    """
    Computes directional alignment Sim_traj in [-1.0, +1.0].
    Returns 0.0 if either vector has near-zero magnitude.
    """
    norm_s = float(np.linalg.norm(song_traj))
    norm_t = float(np.linalg.norm(target_dir))
    if norm_s < 1e-8 or norm_t < 1e-8:
        return 0.0
    return float(np.dot(song_traj, target_dir) / (norm_s * norm_t))


def boundary_jump_cost(prev_outro_va: np.ndarray, cand_intro_va: np.ndarray) -> float:
    """
    Computes Boundary Jump Cost (BJC): L2 distance between previous song's outro
    and candidate song's intro in 2D Valence-Arousal space.
    """
    return float(np.linalg.norm(cand_intro_va - prev_outro_va))


def audio_cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """Computes cosine similarity in [-1.0, +1.0] between two audio feature vectors."""
    if np.linalg.norm(vec_a) < 1e-8 or np.linalg.norm(vec_b) < 1e-8:
        return 0.0
    return float(1.0 - cosine_dist(vec_a, vec_b))


def composite_rerank_score(
    ref_audio_vec: np.ndarray,
    cand_audio_vec: np.ndarray,
    prev_outro_va: np.ndarray,
    cand_intro_va: np.ndarray,
    cand_traj_vec: np.ndarray,
    target_dir: np.ndarray,
    w_audio: float = 0.4,
    w_traj: float = 0.3,
    w_bjc: float = 0.3,
) -> float:
    """
    Computes composite Stage 2 score (higher is better):
        Score = w_audio * Sim_audio + w_traj * Sim_traj - w_bjc * BJC
    """
    sim_audio = audio_cosine_similarity(ref_audio_vec, cand_audio_vec)
    sim_traj = cosine_similarity_trajectory(cand_traj_vec, target_dir)
    bjc = boundary_jump_cost(prev_outro_va, cand_intro_va)
    return float(w_audio * sim_audio + w_traj * sim_traj - w_bjc * bjc)
