"""
Stage 1: Linear Waypoint Interpolation and KD-Tree Nearest Neighbor Search
Paper / Thesis: Shaurya Gaur (2023), "Mood-Dynamic Playlist: Interpolating a Path of Emotions Using a KNN Algorithm"

Mathematical Formulation (Equation 5 in Gaur 2023):
    S_T = S_L + (S_N - S_L) / (N - L)

Where:
    S_T: Target waypoint vector in 2D Emotion Space (Valence, Arousal)
    S_L: Position of the last chosen song in the playlist (step L)
    S_N: Position of the destination song (final target at step N)
    N:   Total length of playlist
    L:   Current step index in playlist (L in [0, N-1])
"""

from typing import List, Optional, Set, Tuple

import numpy as np

from .dataset import SongDatasetClass


def calculate_target_waypoint(
    s_last_va: np.ndarray,
    s_dest_va: np.ndarray,
    current_step: int,
    total_steps: int,
) -> np.ndarray:
    """
    Computes S_T according to Equation 5 in Gaur (2023).

    Args:
        s_last_va: 2D array [valence, arousal] of the most recently added song.
        s_dest_va: 2D array [valence, arousal] of the target final destination song.
        current_step: Index of the last added song (L) before selecting the next track.
        total_steps: Index of the destination song (N - 1).
    """
    remaining_steps = total_steps - current_step
    if remaining_steps <= 0:
        return s_dest_va.copy()

    step_vector = (s_dest_va - s_last_va) / float(remaining_steps)
    return s_last_va + step_vector


def _coord_key(song: dict) -> Tuple[float, float]:
    """Matches rounding precision used by SongDatasetClass.coord_to_track_ids."""
    return (round(float(song["valence"]), 4), round(float(song["arousal"]), 4))


def query_stage1_knn(
    dataset: SongDatasetClass,
    target_va: np.ndarray,
    k_neighbors: int,
    visited_track_ids: Set[str],
    dest_track_id: str,
    mode: str = "unique_coords",
    visited_coords: Optional[Set[Tuple[float, float]]] = None,
    current_step: int = 1,
) -> List[str]:
    """
    Queries KD-Tree for nearest emotional coordinate points.

    Modes:
    - 'unique_coords' (strict Gaur 2023 §7.1-7.2): selects K nearest unvisited unique
      Valence-Arousal coordinate points (excluding the destination coordinate point
      and all songs sharing it) and returns ALL track_ids mapped to those K points.
    - 'tracks' (legacy): stops as soon as K individual unvisited track_ids are gathered.
    """
    if mode not in {"unique_coords", "tracks"}:
        raise ValueError(f"Unsupported Stage 1 mode '{mode}'. Choose 'unique_coords' or 'tracks'.")

    total_unique = len(dataset.unique_coords)
    if total_unique == 0:
        return []

    dest_song = dataset.get_song(dest_track_id)
    dest_coord = _coord_key(dest_song) if dest_song is not None else None

    excluded_coords: Set[Tuple[float, float]] = set(visited_coords or set())
    if mode == "unique_coords" and visited_coords is None:
        for tid in visited_track_ids:
            song = dataset.get_song(tid)
            if song is not None:
                excluded_coords.add(_coord_key(song))
    if mode == "unique_coords" and dest_coord is not None:
        excluded_coords.add(dest_coord)

    # Gaur §7.1 queries L*K points initially, expanding if filtering leaves fewer than K.
    initial_q = min(total_unique, max(current_step * k_neighbors, k_neighbors * 3, 20))
    query_sizes = [initial_q]
    if initial_q < total_unique:
        query_sizes.append(total_unique)

    for n_coord_query in query_sizes:
        _, indices = dataset.kd_tree.kneighbors([target_va], n_neighbors=n_coord_query)

        if mode == "unique_coords":
            selected_coords = 0
            candidate_ids: List[str] = []
            for coord_idx in indices[0]:
                coord_tuple = (
                    float(dataset.unique_coords[coord_idx][0]),
                    float(dataset.unique_coords[coord_idx][1]),
                )
                if coord_tuple in excluded_coords:
                    continue
                matching_songs = [
                    tid
                    for tid in dataset.coord_to_track_ids.get(coord_tuple, [])
                    if tid not in visited_track_ids and tid != dest_track_id
                ]
                if not matching_songs:
                    continue
                candidate_ids.extend(matching_songs)
                selected_coords += 1
                if selected_coords >= k_neighbors:
                    return candidate_ids
            if n_coord_query == total_unique:
                return candidate_ids
        else:
            candidate_ids = []
            for coord_idx in indices[0]:
                coord_tuple = (
                    float(dataset.unique_coords[coord_idx][0]),
                    float(dataset.unique_coords[coord_idx][1]),
                )
                for tid in dataset.coord_to_track_ids.get(coord_tuple, []):
                    if tid in visited_track_ids or tid == dest_track_id:
                        continue
                    candidate_ids.append(tid)
                    if len(candidate_ids) >= k_neighbors:
                        return candidate_ids
            if n_coord_query == total_unique:
                return candidate_ids

    return []
