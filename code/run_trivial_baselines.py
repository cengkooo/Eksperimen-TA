"""
Trivial Baseline Comparisons for Shaurya Gaur (2023) Evaluation Context.

Provides paired non-acoustic / naive baselines over the exact same (Route, Trial, N)
start/destination pairs as `run_quadrant_batch.py` so that Smoothness (PCC) and
Evenness variance scores of Gaur (2023) can be interpreted against meaningful anchors:
  1. random_walk    : Random unique intermediate songs between S_0 and S_N.
  2. stage1_only    : Waypoint interpolation + KD-Tree nearest emotion match (no Stage 2 audio re-ranking).
  3. valence_sorted : Linearly spaced intermediate tracks ordered strictly by Valence.
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

exp_root = str(Path(__file__).resolve().parents[1])
if exp_root not in sys.path:
    sys.path.insert(0, exp_root)

try:
    from dotenv import load_dotenv

    load_dotenv(Path(exp_root) / ".env")
except ImportError:
    pass

from src.models.baseline_gaur.dataset import SongDatasetClass
from src.models.baseline_gaur.deam_loader import (
    get_default_deam_path,
    load_or_generate_deam_dataset,
)
from src.models.baseline_gaur.metrics import evaluate_playlist
from src.models.baseline_gaur.preprocessing import GaurPreprocessor
from src.models.baseline_gaur.stage1_knn import (
    calculate_target_waypoint,
    query_stage1_knn,
)
from src.models.baseline_gaur.utils_cuda import get_runtime_metadata


def _songs_to_dataframe(songs: list[dict], audio_cols: list[str]) -> pd.DataFrame:
    rows = []
    for step_idx, song in enumerate(songs):
        row = {
            "step": step_idx,
            "track_id": song["track_id"],
            "song_title": song["song_title"],
            "artist_name": song["artist_name"],
            "valence": song["valence"],
            "arousal": song["arousal"],
        }
        for i, val in enumerate(song["audio_vector"]):
            row[audio_cols[i]] = val
        rows.append(row)
    return pd.DataFrame(rows)


def generate_random_walk(
    dataset: SongDatasetClass,
    start_id: str,
    dest_id: str,
    playlist_length: int,
    seed: int,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    pool = [tid for tid in dataset.track_lookup if tid not in (start_id, dest_id)]
    chosen = rng.choice(pool, size=playlist_length - 2, replace=False)
    songs = [dataset.get_song(start_id)] + [dataset.get_song(str(tid)) for tid in chosen] + [dataset.get_song(dest_id)]
    return _songs_to_dataframe(songs, dataset.audio_feature_cols)


def generate_stage1_only(
    dataset: SongDatasetClass,
    start_id: str,
    dest_id: str,
    playlist_length: int,
) -> pd.DataFrame:
    start_song = dataset.get_song(start_id)
    dest_song = dataset.get_song(dest_id)
    s_dest_va = np.array([dest_song["valence"], dest_song["arousal"]], dtype=np.float64)

    songs = [start_song]
    visited = {start_id}
    for current_step in range(1, playlist_length - 1):
        last_song = songs[-1]
        s_last_va = np.array([last_song["valence"], last_song["arousal"]], dtype=np.float64)
        target_va = calculate_target_waypoint(
            s_last_va=s_last_va,
            s_dest_va=s_dest_va,
            current_step=current_step - 1,
            total_steps=playlist_length - 1,
        )
        candidates = query_stage1_knn(
            dataset=dataset,
            target_va=target_va,
            k_neighbors=1,
            visited_track_ids=visited,
            dest_track_id=dest_id,
        )
        chosen = dataset.get_song(candidates[0])
        songs.append(chosen)
        visited.add(chosen["track_id"])

    songs.append(dest_song)
    return _songs_to_dataframe(songs, dataset.audio_feature_cols)


def generate_valence_sorted(
    dataset: SongDatasetClass,
    start_id: str,
    dest_id: str,
    playlist_length: int,
) -> pd.DataFrame:
    start_song = dataset.get_song(start_id)
    dest_song = dataset.get_song(dest_id)
    v_start, v_dest = start_song["valence"], dest_song["valence"]
    targets = np.linspace(v_start, v_dest, playlist_length)[1:-1]

    pool = [song for tid, song in dataset.track_lookup.items() if tid not in (start_id, dest_id)]
    visited = {start_id, dest_id}
    chosen_songs = []
    for target_v in targets:
        best_song = min(
            (s for s in pool if s["track_id"] not in visited),
            key=lambda s: abs(s["valence"] - target_v),
        )
        chosen_songs.append(best_song)
        visited.add(best_song["track_id"])

    songs = [start_song, *chosen_songs, dest_song]
    return _songs_to_dataframe(songs, dataset.audio_feature_cols)


def run_trivial_baselines(
    n_trials: int = 5,
    output_csv: str | None = None,
    deam_path: str | None = None,
    features_csv: str | None = None,
    allow_synthetic: bool = False,
    n_values: list[int] | None = None,
    n_pca: int = 12,
    iqr_mult: float = 5.5,
    random_state: int = 42,
) -> pd.DataFrame:
    meta = get_runtime_metadata()
    print(
        f"[*] Runtime: env={meta['env_name']} | device={meta['device_type']} "
        f"| gpu={meta['gpu_name']} | git={meta['git_commit_sha']}"
    )

    deam_dir = deam_path or get_default_deam_path()
    df_raw, audio_cols = load_or_generate_deam_dataset(
        deam_root=deam_dir,
        features_csv_path=features_csv,
        random_state=random_state,
        allow_synthetic=allow_synthetic,
    )
    preprocessor = GaurPreprocessor(n_pca_components=n_pca, iqr_multiplier=iqr_mult)
    df_clean, pca_cols = preprocessor.fit_transform(df_raw, audio_feature_cols=audio_cols)
    dataset = SongDatasetClass(df=df_clean, audio_feature_cols=pca_cols)

    routes = [
        ("Diagonal_Q3_to_Q1", 3, 1),
        ("Diagonal_Q2_to_Q4", 2, 4),
        ("Horizontal_Q1_to_Q2", 1, 2),
        ("Horizontal_Q3_to_Q4", 3, 4),
        ("Vertical_Q1_to_Q4", 1, 4),
        ("Vertical_Q2_to_Q3", 2, 3),
    ]
    n_options = n_values if n_values is not None else [5, 12, 19]

    records = []
    for route_name, q_start, q_dest in routes:
        for length in n_options:
            for trial_idx in range(n_trials):
                seed = 1000 + trial_idx * 17
                s_start = dataset.get_song_in_quadrant(q_start, seed=seed)
                s_dest = dataset.get_song_in_quadrant(q_dest, seed=seed + 999)

                variants = {
                    "random_walk": generate_random_walk(
                        dataset, s_start["track_id"], s_dest["track_id"], length, seed=seed + 2026
                    ),
                    "stage1_only": generate_stage1_only(
                        dataset, s_start["track_id"], s_dest["track_id"], length
                    ),
                    "valence_sorted": generate_valence_sorted(
                        dataset, s_start["track_id"], s_dest["track_id"], length
                    ),
                }
                for method_name, p_df in variants.items():
                    eval_res = evaluate_playlist(p_df, audio_feature_cols=pca_cols)
                    records.append({
                        "Route": route_name,
                        "Start_Quadrant": q_start,
                        "Dest_Quadrant": q_dest,
                        "Playlist_Length": length,
                        "Trial": trial_idx,
                        "Method": method_name,
                        "Smoothness_PCC": eval_res["smoothness_va_pcc"],
                        "Evenness_VA_Var": eval_res["evenness_va_var"],
                        "Evenness_Audio_Var": eval_res["evenness_audio_var"],
                        "Mean_VA_Step": eval_res["evenness_va_mean_rmse"],
                        "Mean_Audio_Step": eval_res["evenness_audio_mean_rmse"],
                    })

    results_df = pd.DataFrame(records)
    if output_csv is None:
        out_dir = os.path.join(exp_root, "results", "tables")
        os.makedirs(out_dir, exist_ok=True)
        output_csv = os.path.join(out_dir, "trivial_baselines_comparison_deam.csv")

    results_df.to_csv(output_csv, index=False)
    print(f"[+] Saved {len(results_df)} trivial baseline rows to: {output_csv}")

    summary = (
        results_df.groupby(["Method"])[["Smoothness_PCC", "Evenness_VA_Var", "Evenness_Audio_Var"]]
        .agg(["mean", "std"])
        .reset_index()
    )
    print("\n=== TRIVIAL BASELINES SUMMARY ===")
    print(summary.to_string(index=False))
    return results_df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run paired trivial baselines for Gaur (2023) comparison.")
    parser.add_argument("--deam-path", type=str, default=None, help="Override DEAM root directory")
    parser.add_argument("--features-csv", type=str, default=None, help="Optional extracted DEAM features CSV")
    parser.add_argument("--n-trials", type=int, default=5, help="Number of trials per config (default: 5)")
    parser.add_argument("--n-values", nargs="+", type=int, default=[5, 12, 19], help="List of playlist lengths N")
    parser.add_argument("--n-pca", type=int, default=12, help="Number of PCA components (default: 12)")
    parser.add_argument("--iqr-mult", type=float, default=5.5, help="IQR outlier clipping multiplier (default: 5.5)")
    parser.add_argument("--random-state", type=int, default=42, help="Random state (default: 42)")
    parser.add_argument("--output", type=str, default=None, help="Output CSV path")
    parser.add_argument("--allow-synthetic", action="store_true", help="Allow synthetic audio features for dry-runs")
    args = parser.parse_args()
    run_trivial_baselines(
        n_trials=args.n_trials,
        output_csv=args.output,
        deam_path=args.deam_path,
        features_csv=args.features_csv,
        allow_synthetic=args.allow_synthetic,
        n_values=args.n_values,
        n_pca=args.n_pca,
        iqr_mult=args.iqr_mult,
        random_state=args.random_state,
    )
