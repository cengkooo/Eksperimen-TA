"""
Trivial Baseline Comparisons for Shaurya Gaur (2023) Evaluation Context.

Provides paired non-acoustic / naive baselines over the exact same (Route, Trial, N)
start/destination pairs:
  1. random_walk            : Random unique intermediate songs from the entire catalog.
  2. random_stage1_neighbor : Random pick among Stage 1 unique_coords candidates (Gaur §9.1 'Random').
  3. stage1_only            : Waypoint interpolation + nearest emotion match (no Stage 2 re-ranking).
  4. valence_sorted         : Linearly spaced intermediate tracks ordered strictly by Valence.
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
from src.models.baseline_gaur.dmdd_loader import load_dmdd_dataset
from src.models.baseline_gaur.metrics import evaluate_playlist
from src.models.baseline_gaur.playlist_generator import TwoStagePlaylistGenerator
from src.models.baseline_gaur.preprocessing import GaurPreprocessor
from src.models.baseline_gaur.stage1_knn import (
    calculate_target_waypoint,
    query_stage1_knn,
)
from src.models.baseline_gaur.utils_cuda import get_runtime_metadata
from src.models.baseline_gaur.wandb_utils import (
    compute_sha256,
    finish_wandb_run,
    init_wandb_run,
    log_dataframe_table,
    log_file_artifact,
)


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
            mode="unique_coords",
            current_step=current_step,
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
    dataset_name: str = "deam",
    deam_path: str | None = None,
    dmdd_path: str | None = None,
    dmdd_mood_only: bool = False,
    download_dmdd: bool = False,
    features_csv: str | None = None,
    allow_synthetic: bool = False,
    n_values: list[int] | None = None,
    k_random_stage1: int = 7,
    n_pca: int = 12,
    outlier_mode: str = "kbins",
    pca_order: str = "after",
    iqr_mult: float = 5.5,
    random_state: int = 42,
    wandb_mode: str = "disabled",
    wandb_group: str | None = None,
    wandb_run_name: str | None = None,
    upload_artifacts: bool = False,
) -> pd.DataFrame:
    meta = get_runtime_metadata()
    print(
        f"[*] Runtime: env={meta['env_name']} | device={meta['device_type']} "
        f"| gpu={meta['gpu_name']} | git={meta['git_commit_sha']}"
    )

    if dataset_name == "dmdd":
        df_raw, audio_cols = load_dmdd_dataset(
            dmdd_path=dmdd_path,
            features_csv_path=features_csv,
            mood_only=dmdd_mood_only or (features_csv is None),
            download_if_missing=download_dmdd,
        )
        slug_ds = "dmdd"
    else:
        deam_dir = deam_path or get_default_deam_path()
        df_raw, audio_cols = load_or_generate_deam_dataset(
            deam_root=deam_dir,
            features_csv_path=features_csv,
            random_state=random_state,
            allow_synthetic=allow_synthetic,
        )
        slug_ds = "deam"

    is_mood_only = df_raw.attrs.get("feature_source") == "dmdd_mood_only"
    if is_mood_only:
        df_clean = df_raw.copy()
        feat_cols = list(audio_cols)
    else:
        preprocessor = GaurPreprocessor(
            n_pca_components=n_pca,
            iqr_multiplier=iqr_mult,
            outlier_mode=outlier_mode,
            pca_order=pca_order,
            random_state=random_state,
        )
        df_clean, feat_cols = preprocessor.fit_transform(df_raw, audio_feature_cols=audio_cols)

    dataset = SongDatasetClass(df=df_clean, audio_feature_cols=feat_cols)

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

                rand_stage1_gen = TwoStagePlaylistGenerator(
                    dataset=dataset,
                    k_neighbors=k_random_stage1,
                    metric="random",
                    stage1_mode="unique_coords",
                    random_state=seed + 3030,
                )
                variants = {
                    "random_walk": generate_random_walk(
                        dataset, s_start["track_id"], s_dest["track_id"], length, seed=seed + 2026
                    ),
                    "random_stage1_neighbor": rand_stage1_gen.generate_playlist(
                        s_start["track_id"], s_dest["track_id"], length
                    ),
                    "stage1_only": generate_stage1_only(
                        dataset, s_start["track_id"], s_dest["track_id"], length
                    ),
                    "valence_sorted": generate_valence_sorted(
                        dataset, s_start["track_id"], s_dest["track_id"], length
                    ),
                }
                for method_name, p_df in variants.items():
                    eval_res = evaluate_playlist(p_df, audio_feature_cols=feat_cols)
                    records.append({
                        "Route": route_name,
                        "Start_Quadrant": q_start,
                        "Dest_Quadrant": q_dest,
                        "Playlist_Length": length,
                        "Trial": trial_idx,
                        "Method": method_name,
                        "Smoothness_PCC": eval_res["smoothness_va_pcc"],
                        "Audio_Smoothness_PCC": eval_res["smoothness_audio_pcc"],
                        "Evenness_VA_Var": eval_res["evenness_va_var"],
                        "Evenness_Audio_Var": eval_res["evenness_audio_var"],
                        "Mean_VA_Step": eval_res["evenness_va_mean_rmse"],
                        "Mean_Audio_Step": eval_res["evenness_audio_mean_rmse"],
                    })

    results_df = pd.DataFrame(records)
    if output_csv is None:
        out_dir = os.path.join(exp_root, "results", "tables")
        os.makedirs(out_dir, exist_ok=True)
        output_csv = os.path.join(out_dir, f"trivial_baselines_comparison_{slug_ds}.csv")

    results_df.to_csv(output_csv, index=False)
    print(f"[+] Saved {len(results_df)} trivial baseline rows to: {output_csv}")

    summary = (
        results_df.groupby(["Method"])[
            ["Smoothness_PCC", "Audio_Smoothness_PCC", "Evenness_VA_Var", "Evenness_Audio_Var"]
        ]
        .agg(["mean", "std"])
        .reset_index()
    )
    print("\n=== TRIVIAL BASELINES SUMMARY ===")
    print(summary.to_string(index=False))

    features_csv_used = df_raw.attrs.get("features_csv_path")
    features_sha256 = compute_sha256(features_csv_used) if features_csv_used else None
    run, _ = init_wandb_run(
        job_type=f"trivial-baselines-{slug_ds}",
        mode=wandb_mode,
        group=wandb_group,
        run_name=wandb_run_name,
        config={
            "dataset_slug": slug_ds,
            "feature_source": df_raw.attrs.get("feature_source", "unknown"),
            "is_synthetic_audio": bool(df_raw.attrs.get("is_synthetic_audio", False)),
            "features_csv_sha256": features_sha256,
            "n_trials": n_trials,
            "n_values": n_options,
            "k_random_stage1": k_random_stage1,
            "random_state": random_state,
            "total_rows": int(len(results_df)),
        },
        tags=["gaur-2023", slug_ds, "trivial-baselines"],
    )
    if run is not None:
        means = results_df.groupby("Method")[
            ["Smoothness_PCC", "Audio_Smoothness_PCC", "Evenness_VA_Var", "Evenness_Audio_Var"]
        ].mean()
        payload: dict[str, float] = {"trivial/rows": float(len(results_df))}
        for method_name, row in means.iterrows():
            payload[f"trivial/{method_name}/smoothness_va_pcc_mean"] = float(row["Smoothness_PCC"])
            payload[f"trivial/{method_name}/smoothness_audio_pcc_mean"] = float(row["Audio_Smoothness_PCC"])
            payload[f"trivial/{method_name}/evenness_va_var_mean"] = float(row["Evenness_VA_Var"])
            payload[f"trivial/{method_name}/evenness_audio_var_mean"] = float(row["Evenness_Audio_Var"])
        run.log(payload)
        log_dataframe_table(run, f"tables/trivial_baselines_summary_{slug_ds}", summary)
        if upload_artifacts:
            log_file_artifact(
                run,
                name=f"trivial-baselines-{slug_ds}-results",
                artifact_type="evaluation",
                paths=[output_csv],
                metadata={
                    "features_csv_sha256": features_sha256,
                    "total_rows": int(len(results_df)),
                },
            )
        finish_wandb_run(run)

    return results_df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run paired trivial baselines for Gaur (2023) comparison.")
    parser.add_argument("--dataset", choices=["deam", "dmdd"], default="deam")
    parser.add_argument("--deam-path", type=str, default=None)
    parser.add_argument("--dmdd-path", type=str, default=None)
    parser.add_argument("--dmdd-mood-only", action="store_true")
    parser.add_argument("--download-dmdd", action="store_true")
    parser.add_argument("--features-csv", type=str, default=None)
    parser.add_argument("--n-trials", type=int, default=5)
    parser.add_argument("--n-values", nargs="+", type=int, default=[5, 12, 19])
    parser.add_argument("--k-random-stage1", type=int, default=7)
    parser.add_argument("--n-pca", type=int, default=12)
    parser.add_argument("--outlier-mode", choices=["kbins", "iqr_clip"], default="kbins")
    parser.add_argument("--pca-order", choices=["after", "before"], default="after")
    parser.add_argument("--iqr-mult", type=float, default=5.5)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--allow-synthetic", action="store_true")
    parser.add_argument("--wandb-mode", choices=["auto", "online", "offline", "disabled"], default="disabled")
    parser.add_argument("--wandb-group", type=str, default=None)
    parser.add_argument("--wandb-run-name", type=str, default=None)
    parser.add_argument("--upload-artifacts", action="store_true")
    args = parser.parse_args()
    run_trivial_baselines(
        n_trials=args.n_trials,
        output_csv=args.output,
        dataset_name=args.dataset,
        deam_path=args.deam_path,
        dmdd_path=args.dmdd_path,
        dmdd_mood_only=args.dmdd_mood_only,
        download_dmdd=args.download_dmdd,
        features_csv=args.features_csv,
        allow_synthetic=args.allow_synthetic,
        n_values=args.n_values,
        k_random_stage1=args.k_random_stage1,
        n_pca=args.n_pca,
        outlier_mode=args.outlier_mode,
        pca_order=args.pca_order,
        iqr_mult=args.iqr_mult,
        random_state=args.random_state,
        wandb_mode=args.wandb_mode,
        wandb_group=args.wandb_group,
        wandb_run_name=args.wandb_run_name,
        upload_artifacts=args.upload_artifacts,
    )
