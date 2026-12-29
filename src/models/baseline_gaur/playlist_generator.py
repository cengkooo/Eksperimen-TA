"""
Two-Stage Mood-Dynamic Playlist Generator
Paper / Thesis: Shaurya Gaur (2023), "Mood-Dynamic Playlist: Interpolating a Path of Emotions Using a KNN Algorithm"

Orchestrates Stage 1 (linear waypoint interpolation + KD-Tree) and Stage 2
(audio step-vector distance re-ranking) to generate playlists of length N
connecting start song S_0 to destination song S_{N-1}.
"""

from typing import List, Optional, Set, Tuple

import numpy as np
import pandas as pd

from .dataset import SongDatasetClass
from .stage1_knn import calculate_target_waypoint, query_stage1_knn
from .stage2_selector import select_best_candidate


def _coord_key(song: dict) -> Tuple[float, float]:
    return (round(float(song["valence"]), 4), round(float(song["arousal"]), 4))


class TwoStagePlaylistGenerator:
    """Main generator class reproducing Algorithm 1 in Gaur (2023)."""

    def __init__(
        self,
        dataset: SongDatasetClass,
        k_neighbors: int = 7,
        metric: str = "euclidean",
        stage1_mode: str = "unique_coords",
        stage2_mode: str = "gaur_vector",
        random_state: Optional[int] = None,
    ):
        self.dataset = dataset
        self.k_neighbors = k_neighbors
        self.metric = metric
        self.stage1_mode = stage1_mode
        self.stage2_mode = stage2_mode
        self.random_state = random_state

    def generate_playlist(
        self,
        start_track_id: str,
        dest_track_id: str,
        playlist_length: int = 12,
    ) -> pd.DataFrame:
        """Generates a playlist interpolating from start_track_id to dest_track_id."""
        if start_track_id == dest_track_id:
            raise ValueError("Start song and destination song must be different.")

        start_song = self.dataset.get_song(start_track_id)
        dest_song = self.dataset.get_song(dest_track_id)

        if start_song is None:
            raise ValueError(f"Start track ID {start_track_id} not found in dataset.")
        if dest_song is None:
            raise ValueError(f"Destination track ID {dest_track_id} not found in dataset.")

        s_dest_va = np.array([dest_song["valence"], dest_song["arousal"]], dtype=np.float64)
        dest_audio = np.asarray(dest_song["audio_vector"], dtype=np.float64)
        rng = np.random.default_rng(self.random_state)

        playlist_tracks: List[dict] = [start_song]
        visited_ids: Set[str] = {start_track_id}
        visited_coords: Set[Tuple[float, float]] = {_coord_key(start_song)}

        total_steps = playlist_length - 1
        for current_step in range(1, playlist_length - 1):
            last_song = playlist_tracks[-1]
            s_last_va = np.array([last_song["valence"], last_song["arousal"]], dtype=np.float64)
            last_audio = np.asarray(last_song["audio_vector"], dtype=np.float64)

            # last_song sits at index (current_step - 1); destination sits at (playlist_length - 1).
            # True remaining transitions = (playlist_length - 1) - (current_step - 1).
            last_idx = current_step - 1
            remaining_steps = total_steps - last_idx
            target_va = calculate_target_waypoint(
                s_last_va=s_last_va,
                s_dest_va=s_dest_va,
                current_step=last_idx,
                total_steps=total_steps,
            )

            candidates = query_stage1_knn(
                dataset=self.dataset,
                target_va=target_va,
                k_neighbors=self.k_neighbors,
                visited_track_ids=visited_ids,
                dest_track_id=dest_track_id,
                mode=self.stage1_mode,
                visited_coords=visited_coords,
                current_step=current_step,
            )
            if not candidates:
                raise RuntimeError(f"No available candidates found at step {current_step}.")

            target_audio_step = (dest_audio - last_audio) / float(max(remaining_steps, 1))
            chosen_tid, _ = select_best_candidate(
                dataset=self.dataset,
                candidate_ids=candidates,
                reference_audio_vec=last_audio,
                metric=self.metric,
                target_audio_step=target_audio_step,
                stage2_mode=self.stage2_mode,
                rng=rng,
            )

            chosen_song = self.dataset.get_song(chosen_tid)
            playlist_tracks.append(chosen_song)
            visited_ids.add(chosen_tid)
            visited_coords.add(_coord_key(chosen_song))

        playlist_tracks.append(dest_song)

        rows = []
        for step_idx, song in enumerate(playlist_tracks):
            row_dict = {
                "step": step_idx,
                "track_id": song["track_id"],
                "song_title": song["song_title"],
                "artist_name": song["artist_name"],
                "valence": song["valence"],
                "arousal": song["arousal"],
            }
            for i, val in enumerate(song["audio_vector"]):
                row_dict[self.dataset.audio_feature_cols[i]] = val
            rows.append(row_dict)

        return pd.DataFrame(rows)
