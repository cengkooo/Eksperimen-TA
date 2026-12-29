"""
Stage 2: Audio Distance Re-Ranking and Selection
Paper / Thesis: Shaurya Gaur (2023), "Mood-Dynamic Playlist: Interpolating a Path of Emotions Using a KNN Algorithm"

Gaur §7.2 (Figure 13) compares two vectors extending from the current song S_L:
  - candidate step vector: a(S_cand) - a(S_L)
  - target step vector   : (a(S_N) - a(S_L)) / (N - L)

Supported distance metrics tested in Gaur §3.1 & §9.1:
  - 'euclidean' (L2 Minkowski, p=2)  -> Default; p-Norms are strongest overall in Gaur §9.1
  - 'manhattan' (L1 Minkowski, p=1)  -> Strongest p-Norm alongside Euclidean
  - 'cosine'    (1 - Cosine Sim)     -> Smoothness-oriented comparison
  - 'jaccard'   (1 - Weighted Jaccard, Eq. 3; shifted to non-negative when values < 0)
  - 'random'    (Random pick among Stage 1 candidates baseline in Gaur §9.1)

Hardware Acceleration:
Supports PyTorch CUDA batch tensor operations when a CUDA GPU is available
for euclidean/manhattan/cosine, with NumPy/SciPy fallback for CPU and jaccard/random.
"""

from typing import List, Optional, Tuple

import numpy as np
from scipy.spatial.distance import cityblock, cosine, euclidean

try:
    import torch
    import torch.nn.functional as F

    TORCH_AVAILABLE = True
except ImportError:
    torch = None
    F = None
    TORCH_AVAILABLE = False

from .dataset import SongDatasetClass


def weighted_jaccard_distance(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """
    Computes Weighted Jaccard distance (1 - JW) per Gaur (2023) Equation (3).

    Because post-scaling features and step vectors lie in [-1, 1] (and differences in [-2, 2]),
    both vectors are shifted jointly by `min(0.0, min(vec_a), min(vec_b))` so all entries
    are non-negative before computing `sum(min) / sum(max)`. When both vectors are already
    non-negative, `shift == 0.0` and the formula matches Equation (3) verbatim.
    """
    a = np.asarray(vec_a, dtype=np.float64)
    b = np.asarray(vec_b, dtype=np.float64)
    shift = float(min(0.0, np.min(a), np.min(b)))
    a_pos = a - shift
    b_pos = b - shift
    denom = float(np.sum(np.maximum(a_pos, b_pos)))
    if denom == 0.0:
        return 0.0
    numer = float(np.sum(np.minimum(a_pos, b_pos)))
    return float(1.0 - (numer / denom))


def calculate_audio_distance(vec_a: np.ndarray, vec_b: np.ndarray, metric: str = "euclidean") -> float:
    """Calculates distance between two audio feature or step vectors using SciPy/NumPy."""
    metric_lower = metric.lower()
    if metric_lower == "cosine":
        norm_a = np.linalg.norm(vec_a)
        norm_b = np.linalg.norm(vec_b)
        if norm_a == 0 or norm_b == 0:
            return 1.0
        return float(cosine(vec_a, vec_b))
    if metric_lower == "euclidean":
        return float(euclidean(vec_a, vec_b))
    if metric_lower == "manhattan":
        return float(cityblock(vec_a, vec_b))
    if metric_lower == "jaccard":
        return weighted_jaccard_distance(vec_a, vec_b)
    raise ValueError(
        f"Unsupported metric '{metric}'. Choose 'euclidean', 'manhattan', 'cosine', 'jaccard', or 'random'."
    )


def select_best_candidate_torch(
    dataset: SongDatasetClass,
    candidate_ids: List[str],
    reference_audio_vec: np.ndarray,
    metric: str = "euclidean",
    device: Optional[str] = None,
    target_audio_step: Optional[np.ndarray] = None,
    stage2_mode: str = "gaur_vector",
) -> Tuple[str, float]:
    """PyTorch accelerated batch candidate distance ranking (CUDA when available, else CPU)."""
    if device is None:
        device = "cuda:0" if (TORCH_AVAILABLE and torch.cuda.is_available()) else "cpu"

    cand_vectors = []
    valid_ids = []
    for tid in candidate_ids:
        song = dataset.get_song(tid)
        if song is not None:
            cand_vectors.append(song["audio_vector"])
            valid_ids.append(tid)

    if not valid_ids:
        raise ValueError("No valid candidates found.")

    cands_tensor = torch.tensor(np.array(cand_vectors), dtype=torch.float32, device=device)
    ref_tensor = torch.tensor(reference_audio_vec, dtype=torch.float32, device=device).unsqueeze(0)

    if stage2_mode == "gaur_vector" and target_audio_step is not None:
        cands_cmp = cands_tensor - ref_tensor
        target_cmp = torch.tensor(target_audio_step, dtype=torch.float32, device=device).unsqueeze(0)
    else:
        cands_cmp = cands_tensor
        target_cmp = ref_tensor

    metric_lower = metric.lower()
    if metric_lower == "cosine":
        norms_c = torch.linalg.norm(cands_cmp, dim=-1)
        norm_t = torch.linalg.norm(target_cmp, dim=-1)
        if norm_t.item() == 0.0:
            dists = torch.ones(len(valid_ids), dtype=torch.float32, device=device)
        else:
            sims = F.cosine_similarity(target_cmp, cands_cmp, dim=-1)
            dists = 1.0 - sims
            dists = torch.where(norms_c == 0.0, torch.ones_like(dists), dists)
    elif metric_lower == "euclidean":
        dists = torch.cdist(target_cmp, cands_cmp, p=2.0).squeeze(0)
    elif metric_lower == "manhattan":
        dists = torch.cdist(target_cmp, cands_cmp, p=1.0).squeeze(0)
    else:
        raise ValueError(f"Unsupported torch metric '{metric}'.")

    best_idx = int(torch.argmin(dists).item())
    return valid_ids[best_idx], float(dists[best_idx].item())


def select_best_candidate(
    dataset: SongDatasetClass,
    candidate_ids: List[str],
    reference_audio_vec: np.ndarray,
    metric: str = "euclidean",
    use_torch: bool = True,
    target_audio_step: Optional[np.ndarray] = None,
    stage2_mode: str = "gaur_vector",
    rng: Optional[np.random.Generator] = None,
) -> Tuple[str, float]:
    """
    Ranks Stage 1 candidates and selects the minimum-distance track.

    Modes:
    - 'gaur_vector' (default, Gaur §7.2 Fig. 13): compares `cand_audio - ref_audio`
      against `target_audio_step = (dest_audio - ref_audio) / remaining_steps`.
    - 'static_last' (legacy): compares `cand_audio` directly to `ref_audio`.
    """
    if not candidate_ids:
        raise ValueError("Candidate list is empty. Cannot select best candidate.")
    if stage2_mode not in {"gaur_vector", "static_last"}:
        raise ValueError(f"Unsupported stage2_mode '{stage2_mode}'. Choose 'gaur_vector' or 'static_last'.")

    metric_lower = metric.lower()
    if metric_lower == "random":
        local_rng = rng if rng is not None else np.random.default_rng()
        valid_ids = [tid for tid in candidate_ids if dataset.get_song(tid) is not None]
        if not valid_ids:
            raise ValueError("No valid candidates found.")
        choice_idx = int(local_rng.integers(0, len(valid_ids)))
        return valid_ids[choice_idx], 0.0

    if use_torch and TORCH_AVAILABLE and metric_lower in {"cosine", "euclidean", "manhattan"}:
        try:
            return select_best_candidate_torch(
                dataset,
                candidate_ids,
                reference_audio_vec,
                metric=metric_lower,
                target_audio_step=target_audio_step,
                stage2_mode=stage2_mode,
            )
        except Exception:
            pass

    use_step_vector = stage2_mode == "gaur_vector" and target_audio_step is not None
    best_tid = candidate_ids[0]
    best_dist = float("inf")

    for tid in candidate_ids:
        song = dataset.get_song(tid)
        if song is None:
            continue
        cand_vec = song["audio_vector"]
        if use_step_vector:
            dist = calculate_audio_distance(
                target_audio_step,
                cand_vec - reference_audio_vec,
                metric=metric_lower,
            )
        else:
            dist = calculate_audio_distance(reference_audio_vec, cand_vec, metric=metric_lower)

        if dist < best_dist:
            best_dist = dist
            best_tid = tid

    return best_tid, best_dist
