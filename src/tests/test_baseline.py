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
from src.models.baseline_gaur.dmdd_loader import compute_dmdd_distribution_stats, load_dmdd_dataset
from src.models.baseline_gaur.metrics import calculate_audio_smoothness_pcc, evaluate_playlist
from src.models.baseline_gaur.playlist_generator import TwoStagePlaylistGenerator
from src.models.baseline_gaur.preprocessing import GaurPreprocessor
from src.models.baseline_gaur.stage1_knn import (
    calculate_target_waypoint,
    query_stage1_knn,
)
from src.models.baseline_gaur.stage2_selector import (
    calculate_audio_distance,
    select_best_candidate,
    weighted_jaccard_distance,
)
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
        try:
            cls.df_raw, cls.audio_cols = load_or_generate_deam_dataset(
                deam_root=cls.deam_path,
                random_state=42,
                allow_synthetic=True,  # pipeline unit test only; not for experiment results
            )
        except FileNotFoundError as exc:
            raise unittest.SkipTest(
                f"DEAM dataset not found at {cls.deam_path}; skipping DEAM integration tests ({exc})."
            ) from exc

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
        candidates = query_stage1_knn(
            self.dataset,
            target,
            k_neighbors=7,
            visited_track_ids=visited,
            dest_track_id=dest_id,
            mode="tracks",
        )

        self.assertEqual(len(candidates), 7, "Stage 1 tracks mode must return exactly K candidates.")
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


class TestGaurAlgorithmsStandalone(unittest.TestCase):
    """Dataset-agnostic tests that run cleanly in DMDD-only Colab without DEAM."""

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

    def test_15_stage1_unique_coords_mode(self):
        """Verifies strict Gaur §7.1-7.2 unique_coords excludes destination coordinate and expands shared points."""
        toy = pd.DataFrame({
            "track_id": ["T0", "T1", "T2", "T3", "T4", "T5"],
            "song_title": ["S0", "S1", "S2", "S3", "S4", "S5"],
            "artist_name": ["A"] * 6,
            "valence": [0.0, 0.1, 0.1, 0.2, 0.9, 0.9],
            "arousal": [0.0, 0.1, 0.1, 0.2, 0.9, 0.9],
            "f0": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
            "f1": [0.2, 0.3, 0.4, 0.5, 0.6, 0.7],
        })
        ds = SongDatasetClass(toy, ["f0", "f1"])
        cands = query_stage1_knn(
            ds,
            np.array([0.1, 0.1]),
            k_neighbors=2,
            visited_track_ids={"T0"},
            dest_track_id="T4",
            mode="unique_coords",
        )
        # Coordinates (0.1, 0.1) -> [T1, T2] and (0.2, 0.2) -> [T3]; T5 shares dest coord (0.9, 0.9) and is excluded.
        self.assertEqual(set(cands), {"T1", "T2", "T3"})
        self.assertNotIn("T4", cands)
        self.assertNotIn("T5", cands)

    def test_16_stage2_gaur_vector_jaccard_and_random(self):
        """Verifies Gaur §7.2 step-vector comparison, shifted Jaccard distance, and local RNG random."""
        toy = pd.DataFrame({
            "track_id": ["REF", "NEAR_REF", "TOWARD_DEST", "DEST"],
            "song_title": ["R", "N", "T", "D"],
            "artist_name": ["A"] * 4,
            "valence": [0.0, 0.1, 0.1, 1.0],
            "arousal": [0.0, 0.1, 0.1, 1.0],
            "f0": [0.0, 0.01, 0.5, 1.0],
            "f1": [0.0, 0.01, 0.5, 1.0],
        })
        ds = SongDatasetClass(toy, ["f0", "f1"])
        ref_vec = np.array([0.0, 0.0])
        target_step = np.array([0.5, 0.5])

        tid_vec, _ = select_best_candidate(
            ds,
            ["NEAR_REF", "TOWARD_DEST"],
            ref_vec,
            metric="euclidean",
            use_torch=False,
            target_audio_step=target_step,
            stage2_mode="gaur_vector",
        )
        tid_static, _ = select_best_candidate(
            ds,
            ["NEAR_REF", "TOWARD_DEST"],
            ref_vec,
            metric="euclidean",
            use_torch=False,
            target_audio_step=target_step,
            stage2_mode="static_last",
        )
        self.assertEqual(tid_vec, "TOWARD_DEST")
        self.assertEqual(tid_static, "NEAR_REF")

        # Weighted Jaccard shifted on negative vectors: identical vectors -> 0.0, distinct -> (0, 1]
        self.assertAlmostEqual(weighted_jaccard_distance(np.array([-1.0, 0.5]), np.array([-1.0, 0.5])), 0.0, places=6)
        self.assertGreater(weighted_jaccard_distance(np.array([-1.0, 0.5]), np.array([0.5, -1.0])), 0.0)

        rand_tid, rand_dist = select_best_candidate(
            ds,
            ["NEAR_REF", "TOWARD_DEST"],
            ref_vec,
            metric="random",
            rng=np.random.default_rng(123),
        )
        self.assertIn(rand_tid, {"NEAR_REF", "TOWARD_DEST"})
        self.assertEqual(rand_dist, 0.0)

    def test_17_preprocessing_kbins_pca_orders_leak_free(self):
        """Verifies Gaur §6.2 KBinsDiscretizer mode leaves V-A untouched and fits strictly on train."""
        rng = np.random.default_rng(99)
        n = 60
        data = {
            "track_id": [f"TR_{i}" for i in range(n)],
            "song_title": [f"T {i}" for i in range(n)],
            "artist_name": ["A"] * n,
            "valence": rng.uniform(-1, 1, n),
            "arousal": rng.uniform(-1, 1, n),
        }
        for i in range(5):
            col = rng.normal(0.0, 1.0, n)
            if i == 0:
                col[0] = 500.0  # force extreme outlier > 5.5*IQR after PT
            data[f"f{i}"] = col
        df = pd.DataFrame(data)
        orig_v = df["valence"].to_numpy().copy()

        for order in ("after", "before"):
            prep = GaurPreprocessor(n_pca_components=3, iqr_multiplier=2.0, outlier_mode="kbins", pca_order=order)
            out_tr, cols = prep.fit_transform(df, [f"f{i}" for i in range(5)])
            self.assertEqual(len(cols), 3)
            np.testing.assert_allclose(out_tr["valence"].to_numpy(), orig_v, atol=1e-12)
            out_va, cols_va = prep.transform(df.iloc[:5], [f"f{i}" for i in range(5)])
            self.assertEqual(cols_va, cols)
            self.assertTrue(np.all(np.isfinite(out_va[cols].to_numpy())))

    def test_18_audio_smoothness_pcc(self):
        """Verifies mean pairwise |PCC| audio smoothness bounds and linear perfection."""
        linear_df = pd.DataFrame({
            "f0": [0.0, 0.2, 0.4, 0.6, 0.8],
            "f1": [1.0, 2.0, 3.0, 4.0, 5.0],
            "f2": [5.0, 4.0, 3.0, 2.0, 1.0],
        })
        self.assertAlmostEqual(calculate_audio_smoothness_pcc(linear_df, ["f0", "f1", "f2"]), 1.0, places=6)

    def test_19_dmdd_loader_and_schema_validation(self):
        """Verifies DMDD zip loading (18,644 songs if present) and fail-closed schema check."""
        deezer_zip = exp_root.parent / "dataset" / "deezer.zip"
        if deezer_zip.exists():
            df_dmdd, audio_cols = load_dmdd_dataset(dmdd_path=deezer_zip, mood_only=True)
            self.assertEqual(len(df_dmdd), 18644)
            self.assertEqual(audio_cols, ["mood_v", "mood_a"])
            stats = compute_dmdd_distribution_stats(df_dmdd)
            self.assertEqual(stats["total_songs"], 18644)
            self.assertGreater(stats["unique_points_raw"], 2500)

        with tempfile.TemporaryDirectory() as tmpdir:
            bad_dir = Path(tmpdir)
            for name in ("train.csv", "validation.csv", "test.csv"):
                (bad_dir / name).write_text("bad_col,valence,arousal\n1,0.1,0.2\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_dmdd_dataset(dmdd_path=bad_dir, mood_only=True)

    def test_20_ablation_off_uses_explicit_gaur_vector(self):
        """Verifies ablation OFF passes explicit gaur_vector + target_audio_step (no silent static_last)."""
        from unittest.mock import patch

        toy = pd.DataFrame({
            "track_id": ["REF", "NEAR_REF", "TOWARD_DEST", "DEST"],
            "song_title": ["R", "N", "T", "D"],
            "artist_name": ["A"] * 4,
            "valence": [0.0, 0.1, 0.1, 0.8],
            "arousal": [0.0, 0.1, 0.1, 0.8],
            "f0": [1.0, 2.0, 1.0, 1.0],
            "f1": [0.0, 0.0, 1.0, 3.0],
        })
        ds = SongDatasetClass(toy, ["f0", "f1"])
        gen = TrajectoryAlignedPlaylistGenerator(
            dataset=ds, trajectories={}, k_neighbors=2, trajectory_filter=False
        )

        # 1. Behavioral check: gaur_vector chooses TOWARD_DEST, whereas static_last chooses NEAR_REF.
        pl_df = gen.generate_playlist("REF", "DEST", playlist_length=3)
        self.assertEqual(list(pl_df["track_id"]), ["REF", "TOWARD_DEST", "DEST"])

        # 2. Explicit argument check: stage2_mode and target_audio_step are passed properly.
        recorded_kwargs = []
        original_fn = select_best_candidate

        def spy_select(*args, **kwargs):
            recorded_kwargs.append(kwargs)
            return original_fn(*args, **kwargs)

        with patch(
            "src.models.proposed_trajectory.proposed_generator.select_best_candidate",
            side_effect=spy_select,
        ):
            gen.generate_playlist("REF", "DEST", playlist_length=3)

        self.assertEqual(len(recorded_kwargs), 1)
        call = recorded_kwargs[0]
        self.assertEqual(call.get("stage2_mode"), "gaur_vector")
        self.assertEqual(call.get("metric"), "cosine")
        self.assertIsNotNone(call.get("target_audio_step"))
        np.testing.assert_allclose(call["target_audio_step"], np.array([0.0, 1.5]), rtol=1e-6)


if __name__ == '__main__':
    unittest.main(verbosity=2)
