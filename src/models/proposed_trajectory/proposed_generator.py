"""
Proposed Two-Stage Trajectory-Aligned Playlist Generator.

Reuses Stage 1 KD-Tree waypoint retrieval from baseline_gaur (with K=20 candidates),
and applies Stage 2 Dynamic Mood Trajectory Alignment + Boundary Jump Cost (BJC)
re-ranking. When `trajectory_filter=False` (ablation OFF), delegates explicitly to
`select_best_candidate(..., metric="cosine", stage2_mode="gaur_vector", target_audio_step=...)`
so it matches Gaur's Stage 2 step-vector formulation rather than falling back to `static_last`.
"""

from typing import Dict, List

import numpy as np
import pandas as pd

from src.models.baseline_gaur.dataset import SongDatasetClass
from src.models.baseline_gaur.stage1_knn import calculate_target_waypoint, query_stage1_knn
from src.models.baseline_gaur.stage2_selector import select_best_candidate

from .trajectory_alignment import composite_rerank_score


class TrajectoryAlignedPlaylistGenerator:
    """Two-stage playlist generator with dynamic mood trajectory alignment."""

    def __init__(
        self,
        dataset: SongDatasetClass,
        trajectories: Dict[str, dict],
        k_neighbors: int = 20,
        w_audio: float = 0.4,
        w_traj: float = 0.3,
        w_bjc: float = 0.3,
        trajectory_filter: bool = True,
    ):
        self.dataset = dataset
        self.trajectories = trajectories
        self.k_neighbors = k_neighbors
        self.w_audio = w_audio
        self.w_traj = w_traj
        self.w_bjc = w_bjc
        self.trajectory_filter = trajectory_filter

    def _select_candidate(
        self,
        candidates: List[str],
        last_song: dict,
        target_dir: np.ndarray,
        target_audio_step: np.ndarray,
    ) -> str:
        """Selects best candidate with trajectory alignment ON or OFF (ablation)."""
        if not self.trajectory_filter:
            chosen_tid, _ = select_best_candidate(
                dataset=self.dataset,
                candidate_ids=candidates,
                reference_audio_vec=last_song["audio_vector"],
                metric="cosine",
                target_audio_step=target_audio_step,
                stage2_mode="gaur_vector",
            )
            return chosen_tid

        prev_traj = self.trajectories.get(last_song["track_id"])
        prev_outro = (
            prev_traj["outro_va"]
            if prev_traj is not None
            else np.array([last_song["valence"], last_song["arousal"]], dtype=np.float64)
        )

        best_tid = candidates[0]
        best_score = -np.inf

        for tid in candidates:
            cand_song = self.dataset.get_song(tid)
            cand_traj = self.trajectories.get(tid)
            if cand_song is None or cand_traj is None:
                continue

            score = composite_rerank_score(
                ref_audio_vec=last_song["audio_vector"],
                cand_audio_vec=cand_song["audio_vector"],
                prev_outro_va=prev_outro,
                cand_intro_va=cand_traj["intro_va"],
                cand_traj_vec=cand_traj["traj_vec"],
                target_dir=target_dir,
                w_audio=self.w_audio,
                w_traj=self.w_traj,
                w_bjc=self.w_bjc,
            )
            if score > best_score:
                best_score = score
                best_tid = tid

        return best_tid

    def generate_playlist(
        self,
        start_track_id: str,
        dest_track_id: str,
        playlist_length: int = 12,
    ) -> pd.DataFrame:
        """Generates a mood-arc playlist from start_track_id to dest_track_id."""
        if start_track_id == dest_track_id:
            raise ValueError("Start song and destination song must be different.")

        start_song = self.dataset.get_song(start_track_id)
        dest_song = self.dataset.get_song(dest_track_id)
        if start_song is None or dest_song is None:
            raise ValueError("Start or destination track_id not found in dataset.")

        s_dest_va = np.array([dest_song["valence"], dest_song["arousal"]], dtype=np.float64)
        dest_audio = np.asarray(dest_song["audio_vector"], dtype=np.float64)
        playlist_tracks = [start_song]
        visited_ids = {start_track_id}
        total_steps = playlist_length - 1

        for current_step in range(1, playlist_length - 1):
            last_song = playlist_tracks[-1]
            s_last_va = np.array([last_song["valence"], last_song["arousal"]], dtype=np.float64)
            last_audio = np.asarray(last_song["audio_vector"], dtype=np.float64)

            # last_song sits at index (current_step - 1); destination sits at index (playlist_length - 1).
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
                current_step=current_step,
            )
            if not candidates:
                raise RuntimeError(f"No available candidates at step {current_step}.")

            target_dir = s_dest_va - s_last_va
            target_audio_step = (dest_audio - last_audio) / float(max(remaining_steps, 1))
            chosen_tid = self._select_candidate(
                candidates, last_song, target_dir, target_audio_step
            )
            playlist_tracks.append(self.dataset.get_song(chosen_tid))
            visited_ids.add(chosen_tid)

        playlist_tracks.append(dest_song)

        rows = []
        for step_idx, song in enumerate(playlist_tracks):
            traj = self.trajectories.get(song["track_id"], {})
            intro_va = traj.get("intro_va", np.array([song["valence"], song["arousal"]]))
            outro_va = traj.get("outro_va", np.array([song["valence"], song["arousal"]]))
            row_dict = {
                "step": step_idx,
                "track_id": song["track_id"],
                "song_title": song["song_title"],
                "valence": song["valence"],
                "arousal": song["arousal"],
                "intro_v": float(intro_va[0]),
                "intro_a": float(intro_va[1]),
                "outro_v": float(outro_va[0]),
                "outro_a": float(outro_va[1]),
            }
            for i, val in enumerate(song["audio_vector"]):
                row_dict[self.dataset.audio_feature_cols[i]] = val
            rows.append(row_dict)

        return pd.DataFrame(rows)
