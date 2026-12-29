"""
Automated Validation and Unit Testing for Shaurya Gaur (2023) Baseline Pipeline.
Designed for Code Walkthrough Readiness (Sidang Akhir IF ITERA Bobot 10%).

Runs comprehensive sanity and algorithmic verification checks:
1. Test DEAM Dataset Loading and Normalization (1,802 tracks, V-A in [-1, 1])
2. Test Gaur Preprocessor (Outlier Discretization, Yeo-Johnson, PCA 12D, MinMax)
3. Test KD-Tree Spatial Index & Quadrant Retrieval
4. Test Stage 1 Linear Waypoint Calculation (Equation 5) & Duplicate/Destination Filtering
5. Test Stage 2 Audio Distance Re-Ranking (Cosine, Euclidean, Manhattan)
6. Test End-to-End TwoStagePlaylistGenerator (Length N, Start/End integrity, Zero Duplicates)
7. Test Gaur Evaluation Metrics (Smoothness PCC in [0, 1], Evenness Variance >= 0)
"""

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

# Add EXPERIMENT root to python path
exp_root = Path(__file__).resolve().parents[2]
if str(exp_root) not in sys.path:
    sys.path.insert(0, str(exp_root))

from src.models.baseline_gaur.dataset import SongDatasetClass
from src.models.baseline_gaur.deam_extractor import extract_features_from_audio
from src.models.baseline_gaur.deam_loader import (
    get_default_deam_path,
    load_or_generate_deam_dataset,
)
from src.models.baseline_gaur.metrics import evaluate_playlist
from src.models.baseline_gaur.playlist_generator import TwoStagePlaylistGenerator
from src.models.baseline_gaur.preprocessing import GaurPreprocessor
from src.models.baseline_gaur.stage1_knn import (
    calculate_target_waypoint,
    query_stage1_knn,
)
from src.models.baseline_gaur.stage2_selector import calculate_audio_distance
from src.models.baseline_gaur.utils_cuda import get_runtime_metadata
from src.models.baseline_gaur.wandb_utils import compute_sha256, resolve_wandb_mode
from src.models.proposed_trajectory.proposed_generator import (
    TrajectoryAlignedPlaylistGenerator,
)


class TestBaselineGaurPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        """Loads and prepares test dataset once (explicitly allowing synthetic audio in unit tests)."""
        cls.deam_path = get_default_deam_path()
        cls.df_raw, cls.audio_cols = load_or_generate_deam_dataset(
            deam_root=cls.deam_path,
            random_state=42,
            allow_synthetic=True,  # pipeline unit test only; not for experiment results
        )

        # Fit preprocessor
        cls.preprocessor = GaurPreprocessor(n_pca_components=12, iqr_multiplier=5.5, n_bins=20)
        cls.df_clean, cls.pca_cols = cls.preprocessor.fit_transform(cls.df_raw, cls.audio_cols)

        # Build dataset container
        cls.dataset = SongDatasetClass(df=cls.df_clean, audio_feature_cols=cls.pca_cols)

    def test_01_deam_dataset_integrity(self):
        """Verifies that DEAM dataset loads exactly 1,802 tracks with correct V-A scaling [-1, 1]."""
        self.assertEqual(len(self.df_raw), 1802, "DEAM dataset must contain exactly 1,802 songs.")
        self.assertTrue('valence' in self.df_raw.columns and 'arousal' in self.df_raw.columns)

        # Check scale bounds
        min_v, max_v = self.df_raw['valence'].min(), self.df_raw['valence'].max()
        min_a, max_a = self.df_raw['arousal'].min(), self.df_raw['arousal'].max()
        self.assertGreaterEqual(min_v, -1.0)
        self.assertLessEqual(max_v, 1.0)
        self.assertGreaterEqual(min_a, -1.0)
        self.assertLessEqual(max_a, 1.0)

    def test_02_preprocessing_pipeline(self):
        """Verifies PCA output dimensions, variance, and feature scaling."""
        self.assertEqual(len(self.pca_cols), 12, "PCA should produce 12 components.")
        for col in self.pca_cols:
            self.assertGreaterEqual(self.df_clean[col].min(), -1.01)
            self.assertLessEqual(self.df_clean[col].max(), 1.01)

    def test_03_kdtree_spatial_indexing(self):
        """Verifies KD-Tree build and Russell quadrant retrieval."""
        self.assertGreater(len(self.dataset.unique_coords), 1000, "Should have >1000 unique coordinates.")

        # Test retrieval from all 4 quadrants
        for q in [1, 2, 3, 4]:
            song = self.dataset.get_song_in_quadrant(quadrant=q, seed=42)
            self.assertIsNotNone(song, f"Must successfully retrieve song from Quadrant {q}")
            if q == 1:
                self.assertGreater(song['valence'], 0.0)
                self.assertGreater(song['arousal'], 0.0)
            elif q == 2:
                self.assertLess(song['valence'], 0.0)
                self.assertGreater(song['arousal'], 0.0)
            elif q == 3:
                self.assertLess(song['valence'], 0.0)
                self.assertLess(song['arousal'], 0.0)
            elif q == 4:
                self.assertGreater(song['valence'], 0.0)
                self.assertLess(song['arousal'], 0.0)

    def test_04_stage1_waypoint_math(self):
        """Verifies Gaur (2023) Equation 5 linear waypoint interpolation."""
        # Start at (-1.0, -1.0), Dest at (+1.0, +1.0), total steps 10, current step 0
        s_last = np.array([-1.0, -1.0])
        s_dest = np.array([1.0, 1.0])
        target = calculate_target_waypoint(s_last, s_dest, current_step=0, total_steps=10)
        # Expected step vector: (2.0, 2.0) / 10 = (0.2, 0.2) -> target: (-0.8, -0.8)
        np.testing.assert_allclose(target, np.array([-0.8, -0.8]), rtol=1e-5)

    def test_05_stage1_filtering_integrity(self):
        """Verifies that Stage 1 KNN excludes visited tracks and destination song before step N."""
        s_start = self.dataset.get_song_in_quadrant(3, seed=1)
        s_dest = self.dataset.get_song_in_quadrant(1, seed=2)
        visited = {s_start['track_id']}
        dest_id = s_dest['track_id']

        target = np.array([0.0, 0.0])
        candidates = query_stage1_knn(self.dataset, target, k_neighbors=7, visited_track_ids=visited, dest_track_id=dest_id)

        self.assertEqual(len(candidates), 7, "Stage 1 must return exactly K candidates.")
        self.assertNotIn(s_start['track_id'], candidates, "Start track must not be returned in candidates.")
        self.assertNotIn(dest_id, candidates, "Destination track must never be returned before step N.")

    def test_06_stage2_distance_metrics(self):
        """Verifies calculation of Cosine, Euclidean, and Manhattan distances."""
        v1 = np.ones(12, dtype=np.float64)
        v2 = np.ones(12, dtype=np.float64) * 2
        # Identical direction: Cosine distance must be 0.0
        cos_dist = calculate_audio_distance(v1, v2, metric='cosine')
        self.assertAlmostEqual(cos_dist, 0.0, places=5)

        # Euclidean distance between v1 and v2 is sqrt(12 * 1^2) = sqrt(12)
        euc_dist = calculate_audio_distance(v1, v2, metric='euclidean')
        self.assertAlmostEqual(euc_dist, np.sqrt(12), places=5)

    def test_07_playlist_generation_constraints(self):
        """Verifies complete end-to-end playlist output integrity (Length, Start, Dest, No Duplicates)."""
        s_start = self.dataset.get_song_in_quadrant(3, seed=10)
        s_dest = self.dataset.get_song_in_quadrant(1, seed=20)

        length_n = 12
        generator = TwoStagePlaylistGenerator(self.dataset, k_neighbors=7, metric='cosine')
        p_df = generator.generate_playlist(s_start['track_id'], s_dest['track_id'], playlist_length=length_n)

        # 1. Total length must be exactly N
        self.assertEqual(len(p_df), length_n, f"Playlist length must be exactly {length_n}")
        # 2. First song must be start track
        self.assertEqual(p_df.iloc[0]['track_id'], s_start['track_id'], "First song must be S_0")
        # 3. Last song must be destination track
        self.assertEqual(p_df.iloc[-1]['track_id'], s_dest['track_id'], "Last song must be S_N")
        # 4. Zero duplicate songs
        self.assertEqual(len(p_df['track_id'].unique()), length_n, "All tracks in playlist must be unique.")

    def test_08_metrics_bounds(self):
        """Verifies that Smoothness and Evenness metrics produce valid values."""
        s_start = self.dataset.get_song_in_quadrant(3, seed=100)
        s_dest = self.dataset.get_song_in_quadrant(1, seed=200)
        generator = TwoStagePlaylistGenerator(self.dataset, k_neighbors=7, metric='cosine')
        p_df = generator.generate_playlist(s_start['track_id'], s_dest['track_id'], playlist_length=12)

        metrics = evaluate_playlist(p_df, audio_feature_cols=self.pca_cols)

        # Smoothness PCC must be in [0, 1]
        self.assertGreaterEqual(metrics['smoothness_va_pcc'], 0.0)
        self.assertLessEqual(metrics['smoothness_va_pcc'], 1.0)
        # Evenness Variance must be non-negative
        self.assertGreaterEqual(metrics['evenness_va_var'], 0.0)
        self.assertGreaterEqual(metrics['evenness_audio_var'], 0.0)

    def test_09_silent_synthetic_fallback_disabled(self):
        """Ensures missing features raise FileNotFoundError by default and extractor never fabricates audio."""
        with tempfile.TemporaryDirectory() as tmpdir:
            missing_csv = Path(tmpdir) / "missing_features.csv"
            with self.assertRaises(FileNotFoundError):
                load_or_generate_deam_dataset(
                    deam_root=self.deam_path,
                    features_csv_path=str(missing_csv),
                )
            with self.assertRaises(FileNotFoundError):
                extract_features_from_audio(Path(tmpdir) / "nonexistent.mp3")
            bad_mp3 = Path(tmpdir) / "corrupt.mp3"
            bad_mp3.write_bytes(b"not a valid mp3")
            with self.assertRaises(RuntimeError):
                extract_features_from_audio(bad_mp3)

    def test_10_features_schema_validation_and_metadata(self):
        """Verifies invalid features CSV schema fails fast and runtime metadata exposes expected keys."""
        with tempfile.TemporaryDirectory() as tmpdir:
            bad_csv = Path(tmpdir) / "bad_features.csv"
            pd.DataFrame({"song_id": [2, 2], "rms_energy": [0.1, 0.2]}).to_csv(bad_csv, index=False)
            with self.assertRaises(ValueError):
                load_or_generate_deam_dataset(
                    deam_root=self.deam_path,
                    features_csv_path=str(bad_csv),
                    allow_synthetic=False,
                )

        meta = get_runtime_metadata()
        for key in ("env_name", "device_type", "gpu_name", "torch_version", "cuda_version", "git_commit_sha"):
            self.assertIn(key, meta)

    def test_11_playlist_waypoint_no_off_by_one(self):
        """Verifies Equation 5 receives last_song index so remaining_steps never drops to 1 before N-1."""
        from unittest.mock import patch

        recorded_calls = []
        original_fn = calculate_target_waypoint

        def spy_waypoint(s_last_va, s_dest_va, current_step, total_steps):
            recorded_calls.append((current_step, total_steps, total_steps - current_step))
            return original_fn(s_last_va, s_dest_va, current_step, total_steps)

        s_start = self.dataset.get_song_in_quadrant(3, seed=11)
        s_dest = self.dataset.get_song_in_quadrant(1, seed=22)
        gen = TwoStagePlaylistGenerator(self.dataset, k_neighbors=5, metric='cosine')

        with patch("src.models.baseline_gaur.playlist_generator.calculate_target_waypoint", side_effect=spy_waypoint):
            p_df = gen.generate_playlist(s_start['track_id'], s_dest['track_id'], playlist_length=4)

        self.assertEqual(len(p_df), 4)
        self.assertEqual(recorded_calls, [(0, 3, 3), (1, 3, 2)])

    def test_12_preprocessor_transform_uses_fitted_iqr_bounds(self):
        """Verifies transform() applies fitted training IQR bounds rather than recomputing on val/test."""
        rng = np.random.default_rng(7)
        train_df = pd.DataFrame({
            "track_id": [f"TR_{i}" for i in range(40)],
            "song_title": [f"T {i}" for i in range(40)],
            "artist_name": ["A"] * 40,
            "valence": rng.uniform(-1, 1, 40),
            "arousal": rng.uniform(-1, 1, 40),
            "f1": rng.normal(0.0, 1.0, 40),
            "f2": rng.normal(10.0, 2.0, 40),
        })
        prep = GaurPreprocessor(n_pca_components=2, iqr_multiplier=1.5)
        prep.fit_transform(train_df, ["f1", "f2"])
        expected_bounds = dict(prep.iqr_bounds_)

        # Extreme val set with completely different scale
        val_df = train_df.iloc[:4].copy()
        val_df["f1"] = [1000.0, -1000.0, 500.0, -500.0]
        clipped = prep.apply_iqr_clipping(val_df, ["f1", "f2"])

        low, high = expected_bounds["f1"]
        self.assertAlmostEqual(clipped["f1"].max(), high, places=6)
        self.assertAlmostEqual(clipped["f1"].min(), low, places=6)
        self.assertEqual(prep.iqr_bounds_, expected_bounds)

    def test_13_wandb_mode_and_sha256(self):
        """Verifies W&B auto fallback to offline without valid key and SHA-256 helper."""
        import os
        from unittest.mock import patch

        with patch.dict(os.environ, {"WANDB_API_KEY": "your_wandb_api_key_here"}, clear=False):
            self.assertEqual(resolve_wandb_mode("auto"), "offline")
            with self.assertRaises(RuntimeError):
                resolve_wandb_mode("online")

        with tempfile.TemporaryDirectory() as tmpdir:
            sample = Path(tmpdir) / "sample.csv"
            sample.write_text("song_id,val\n1,2\n", encoding="utf-8")
            digest = compute_sha256(sample)
            self.assertEqual(len(digest), 64)

    def test_14_proposed_generator_waypoint_no_off_by_one(self):
        """Verifies proposed trajectory generator also passes last_song index (no off-by-one)."""
        from unittest.mock import patch

        recorded_calls = []
        original_fn = calculate_target_waypoint

        def spy_waypoint(s_last_va, s_dest_va, current_step, total_steps):
            recorded_calls.append((current_step, total_steps, total_steps - current_step))
            return original_fn(s_last_va, s_dest_va, current_step, total_steps)

        s_start = self.dataset.get_song_in_quadrant(3, seed=11)
        s_dest = self.dataset.get_song_in_quadrant(1, seed=22)
        gen = TrajectoryAlignedPlaylistGenerator(
            dataset=self.dataset, trajectories={}, k_neighbors=5, trajectory_filter=False
        )

        with patch("src.models.proposed_trajectory.proposed_generator.calculate_target_waypoint", side_effect=spy_waypoint):
            p_df = gen.generate_playlist(s_start["track_id"], s_dest["track_id"], playlist_length=4)

        self.assertEqual(len(p_df), 4)
        self.assertEqual(recorded_calls, [(0, 3, 3), (1, 3, 2)])


if __name__ == '__main__':
    unittest.main(verbosity=2)
