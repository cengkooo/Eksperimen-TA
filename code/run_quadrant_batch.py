"""
Batch Quadrant Experiments for Shaurya Gaur (2023) Baseline Replication.
Supports:
  - 6 unidirectional routes or 12 bidirectional routes (matching Gaur Table 18)
  - Datasets: `dmdd` (original Gaur dataset) or `deam`
  - Strict Gaur modes: `stage1_mode="unique_coords"`, `stage2_mode="gaur_vector"`,
    `outlier_mode="kbins"|"iqr_clip"`, `pca_order="after"|"before"`
  - Presets: `standard` (fast 12-route grid) or `gaur-full` (K=[3..31], N=[3..19])
"""

import argparse
import itertools
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from tqdm import tqdm
except ImportError:
    class tqdm:
        def __init__(self, iterable=None, total=None, desc=None, **kwargs):
            self.iterable = iterable or []
            self.total = total or (len(self.iterable) if hasattr(self.iterable, "__len__") else 0)
            self.n = 0

        def __iter__(self):
            return iter(self.iterable)

        def update(self, n=1):
            self.n += n

        def close(self):
            pass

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
from src.models.baseline_gaur.utils_cuda import (
    get_runtime_metadata,
    get_torch_device,
    log_vram_usage,
)
from src.models.baseline_gaur.wandb_utils import (
    compute_sha256,
    finish_wandb_run,
    init_wandb_run,
    log_dataframe_table,
    log_file_artifact,
)

ROUTES_6 = [
    ("Diagonal_Q3_to_Q1", 3, 1),
    ("Diagonal_Q2_to_Q4", 2, 4),
    ("Horizontal_Q1_to_Q2", 1, 2),
    ("Horizontal_Q3_to_Q4", 3, 4),
    ("Vertical_Q1_to_Q4", 1, 4),
    ("Vertical_Q2_to_Q3", 2, 3),
]

ROUTES_12 = [
    ("Horizontal_Q1_to_Q2", 1, 2),
    ("Horizontal_Q2_to_Q1", 2, 1),
    ("Diagonal_Q1_to_Q3", 1, 3),
    ("Diagonal_Q3_to_Q1", 3, 1),
    ("Vertical_Q1_to_Q4", 1, 4),
    ("Vertical_Q4_to_Q1", 4, 1),
    ("Vertical_Q2_to_Q3", 2, 3),
    ("Vertical_Q3_to_Q2", 3, 2),
    ("Diagonal_Q2_to_Q4", 2, 4),
    ("Diagonal_Q4_to_Q2", 4, 2),
    ("Horizontal_Q3_to_Q4", 3, 4),
    ("Horizontal_Q4_to_Q3", 4, 3),
]


def _sample_unique_coord_tracks(
    dataset: SongDatasetClass,
    quadrant: int,
    n_points: int,
    seed: int,
) -> list[dict]:
    """Samples up to `n_points` unique V-A coordinates in a quadrant (Gaur §8.1)."""
    rng = np.random.default_rng(seed)
    df = dataset.df
    if quadrant == 1:
        sub = df[(df["valence"] >= 0) & (df["arousal"] >= 0)]
    elif quadrant == 2:
        sub = df[(df["valence"] < 0) & (df["arousal"] >= 0)]
    elif quadrant == 3:
        sub = df[(df["valence"] < 0) & (df["arousal"] < 0)]
    elif quadrant == 4:
        sub = df[(df["valence"] >= 0) & (df["arousal"] < 0)]
    else:
        raise ValueError(f"Invalid quadrant: {quadrant}")

    coord_map: dict[tuple[float, float], list[str]] = {}
    for _, row in sub.iterrows():
        pt = (round(float(row["valence"]), 4), round(float(row["arousal"]), 4))
        coord_map.setdefault(pt, []).append(str(row["track_id"]))

    coords = list(coord_map.keys())
    if not coords:
        return []
    pick_n = min(n_points, len(coords))
    chosen_idx = rng.choice(len(coords), size=pick_n, replace=False)
    songs: list[dict] = []
    for idx in chosen_idx:
        tids = coord_map[coords[int(idx)]]
        tid = tids[int(rng.integers(0, len(tids)))]
        song = dataset.get_song(tid)
        if song is not None:
            songs.append(song)
    return songs


def run_batch_quadrant_experiments(
    n_trials: int = 5,
    output_csv: str | None = None,
    dataset_name: str = "deam",
    deam_path: str | None = None,
    dmdd_path: str | None = None,
    dmdd_mood_only: bool = False,
    download_dmdd: bool = False,
    features_csv: str | None = None,
    allow_synthetic: bool = False,
    k_values: list[int] | None = None,
    n_values: list[int] | None = None,
    metrics: list[str] | None = None,
    n_pca: int = 12,
    use_pca: bool = True,
    pca_order: str = "after",
    outlier_mode: str = "kbins",
    iqr_mult: float = 5.5,
    stage1_mode: str = "unique_coords",
    stage2_mode: str = "gaur_vector",
    bidirectional: bool = True,
    sampling_mode: str = "random",
    gaur_points_per_quadrant: int = 100,
    max_pairs_per_route: int | None = None,
    random_state: int = 42,
    wandb_mode: str = "disabled",
    wandb_group: str | None = None,
    wandb_run_name: str | None = None,
    upload_artifacts: bool = False,
):
    print("=" * 75)
    print(f" BATCH QUADRANT EXPERIMENTS | DATASET={dataset_name.upper()} | BIDIRECTIONAL={bidirectional}")
    print(f" stage1={stage1_mode} | stage2={stage2_mode} | outlier={outlier_mode} | pca_order={pca_order}")
    print("=" * 75)

    meta = get_runtime_metadata()
    print(
        f"[*] Runtime: env={meta['env_name']} | device={meta['device_type']} "
        f"| gpu={meta['gpu_name']} | git={meta['git_commit_sha']}"
    )
    get_torch_device(prefer_cuda=True)
    log_vram_usage()

    if dataset_name == "dmdd":
        df_raw, audio_cols = load_dmdd_dataset(
            dmdd_path=dmdd_path,
            features_csv_path=features_csv,
            mood_only=dmdd_mood_only or (features_csv is None),
            download_if_missing=download_dmdd,
        )
        print(f"[+] Loaded DMDD ({df_raw.attrs.get('feature_source')}): {len(df_raw)} songs, {len(audio_cols)} features.")
        slug_ds = "dmdd"
    else:
        deam_dir = deam_path or get_default_deam_path()
        df_raw, audio_cols = load_or_generate_deam_dataset(
            deam_root=deam_dir,
            features_csv_path=features_csv,
            random_state=random_state,
            allow_synthetic=allow_synthetic,
        )
        audio_mode = "SYNTHETIC AUDIO DRY-RUN" if df_raw.attrs.get("is_synthetic_audio") else "REAL AUDIO"
        print(f"[+] Loaded DEAM ({audio_mode}): {len(df_raw)} songs, {len(audio_cols)} audio features.")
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
            use_pca=use_pca,
            random_state=random_state,
        )
        df_clean, feat_cols = preprocessor.fit_transform(df_raw, audio_feature_cols=audio_cols)

    dataset = SongDatasetClass(df=df_clean, audio_feature_cols=feat_cols)
    print(f"[+] KD-Tree indexed on {len(dataset.unique_coords)} unique points.")

    routes = ROUTES_12 if bidirectional else ROUTES_6
    k_options = k_values if k_values is not None else [3, 7, 11, 15, 19]
    n_options = n_values if n_values is not None else [5, 12, 19]
    metrics_options = metrics if metrics is not None else ["euclidean", "manhattan", "cosine", "jaccard", "random"]

    quadrant_pools: dict[int, list[dict]] = {}
    if sampling_mode == "gaur_100pts":
        for q in (1, 2, 3, 4):
            quadrant_pools[q] = _sample_unique_coord_tracks(
                dataset,
                quadrant=q,
                n_points=gaur_points_per_quadrant,
                seed=random_state + q,
            )

    def _route_pairs(q_start: int, q_dest: int) -> list[tuple[int, dict, dict]]:
        if sampling_mode == "gaur_100pts":
            pairs = [
                (idx, s0, s1)
                for idx, (s0, s1) in enumerate(itertools.product(quadrant_pools[q_start], quadrant_pools[q_dest]))
            ]
            if max_pairs_per_route is not None:
                pairs = pairs[:max_pairs_per_route]
            return pairs
        return [
            (
                trial_idx,
                dataset.get_song_in_quadrant(q_start, seed=1000 + trial_idx * 17),
                dataset.get_song_in_quadrant(q_dest, seed=1999 + trial_idx * 17),
            )
            for trial_idx in range(n_trials)
        ]

    route_pair_map = {(r, qs, qd): _route_pairs(qs, qd) for r, qs, qd in routes}
    total_combinations = (
        sum(len(v) for v in route_pair_map.values())
        * len(k_options)
        * len(n_options)
        * len(metrics_options)
    )
    print(f"[*] Running {total_combinations} playlist evaluations across {len(routes)} routes...")

    records = []
    pbar = tqdm(total=total_combinations, desc="Evaluating Playlists")
    for (route_name, q_start, q_dest), pairs in route_pair_map.items():
        for k in k_options:
            for length in n_options:
                for metric in metrics_options:
                    generator = TwoStagePlaylistGenerator(
                        dataset=dataset,
                        k_neighbors=k,
                        metric=metric,
                        stage1_mode=stage1_mode,
                        stage2_mode=stage2_mode,
                        random_state=random_state,
                    )
                    for trial_idx, s_start, s_dest in pairs:
                        try:
                            p_df = generator.generate_playlist(
                                start_track_id=s_start["track_id"],
                                dest_track_id=s_dest["track_id"],
                                playlist_length=length,
                            )
                            eval_res = evaluate_playlist(p_df, audio_feature_cols=feat_cols)
                            records.append({
                                "Route": route_name,
                                "Start_Quadrant": q_start,
                                "Dest_Quadrant": q_dest,
                                "K_Neighbors": k,
                                "Playlist_Length": length,
                                "Distance_Metric": metric,
                                "Trial": trial_idx,
                                "Smoothness_PCC": eval_res["smoothness_va_pcc"],
                                "Audio_Smoothness_PCC": eval_res["smoothness_audio_pcc"],
                                "Evenness_VA_Var": eval_res["evenness_va_var"],
                                "Evenness_Audio_Var": eval_res["evenness_audio_var"],
                                "Mean_VA_Step": eval_res["evenness_va_mean_rmse"],
                                "Mean_Audio_Step": eval_res["evenness_audio_mean_rmse"],
                            })
                        except Exception as exc:
                            print(
                                f"[WARN] Failed {route_name} K={k} N={length} metric={metric} "
                                f"trial={trial_idx}: {exc}"
                            )
                        pbar.update(1)
    pbar.close()

    results_df = pd.DataFrame(records)
    if output_csv is None:
        out_dir = os.path.join(exp_root, "results", "tables")
        os.makedirs(out_dir, exist_ok=True)
        output_csv = os.path.join(out_dir, f"batch_quadrant_experiments_{slug_ds}.csv")

    results_df.to_csv(output_csv, index=False)
    print(f"\n[+] Successfully saved {len(results_df)} batch experiment rows to:\n    {output_csv}")

    grouped = (
        results_df.groupby(["Route", "Distance_Metric"])[
            ["Smoothness_PCC", "Audio_Smoothness_PCC", "Evenness_VA_Var", "Evenness_Audio_Var"]
        ]
        .agg(["mean", "std"])
        .reset_index()
    )
    print("\n=== AGGREGATED BENCHMARK BY ROUTE & METRIC (MEAN / STD) ===")
    print(grouped.to_string(index=False))

    overall = (
        results_df.groupby("Distance_Metric")[
            ["Smoothness_PCC", "Audio_Smoothness_PCC", "Evenness_VA_Var", "Evenness_Audio_Var"]
        ]
        .agg(["mean", "std", "median"])
        .reset_index()
    )
    print("\n=== OVERALL SUMMARY BY METRIC (GAUR TABLE 13 / 15 FORMAT) ===")
    print(overall.to_string(index=False))

    stats_df = pd.DataFrame()
    out_stem = Path(output_csv).stem
    if out_stem == f"batch_quadrant_experiments_{slug_ds}":
        stats_name = f"batch_wilcoxon_metrics_{slug_ds}.csv"
    else:
        stats_name = f"{out_stem}_wilcoxon.csv"
    stats_path = os.path.join(os.path.dirname(output_csv), stats_name)
    try:
        from scipy.stats import wilcoxon

        pivot_pcc = results_df.pivot(
            index=["Route", "K_Neighbors", "Playlist_Length", "Trial"],
            columns="Distance_Metric",
            values="Smoothness_PCC",
        ).dropna()
        stat_records = []
        avail_metrics = list(pivot_pcc.columns)
        for m_a, m_b in itertools.combinations(avail_metrics, 2):
            diff = pivot_pcc[m_a] - pivot_pcc[m_b]
            if (diff != 0).any():
                stat, p_val = wilcoxon(pivot_pcc[m_a], pivot_pcc[m_b])
            else:
                stat, p_val = 0.0, 1.0
            stat_records.append({
                "Metric_A": m_a,
                "Metric_B": m_b,
                "N_Pairs": len(pivot_pcc),
                "Mean_Diff_A_minus_B": float(diff.mean()),
                "Wilcoxon_Stat": float(stat),
                "p_value": float(p_val),
                "Significant_0.05": bool(p_val < 0.05),
            })
        if stat_records:
            stats_df = pd.DataFrame(stat_records)
            stats_df.to_csv(stats_path, index=False)
            print("\n=== PAIRED WILCOXON SIGNED-RANK TEST (MOOD SMOOTHNESS PCC) ===")
            print(stats_df.to_string(index=False))
            print(f"[+] Saved Wilcoxon summary to: {stats_path}")
    except Exception as exc:
        print(f"[WARN] Could not compute Wilcoxon summary: {exc}")

    features_csv_used = df_raw.attrs.get("features_csv_path")
    features_sha256 = compute_sha256(features_csv_used) if features_csv_used else None
    run, _ = init_wandb_run(
        job_type=f"baseline-{slug_ds}-batch",
        mode=wandb_mode,
        group=wandb_group,
        run_name=wandb_run_name,
        config={
            "dataset_slug": slug_ds,
            "feature_source": df_raw.attrs.get("feature_source", "unknown"),
            "is_synthetic_audio": bool(df_raw.attrs.get("is_synthetic_audio", False)),
            "features_csv_sha256": features_sha256,
            "stage1_mode": stage1_mode,
            "stage2_mode": stage2_mode,
            "outlier_mode": outlier_mode,
            "pca_order": pca_order,
            "use_pca": use_pca and not is_mood_only,
            "bidirectional": bidirectional,
            "n_routes": len(routes),
            "sampling_mode": sampling_mode,
            "n_trials": n_trials,
            "k_values": k_options,
            "n_values": n_options,
            "metrics": metrics_options,
            "n_pca": n_pca,
            "iqr_mult": iqr_mult,
            "random_state": random_state,
            "total_evaluations": int(len(results_df)),
        },
        tags=["gaur-2023", slug_ds, "quadrant-batch"],
    )
    if run is not None:
        metric_summary = (
            results_df.groupby("Distance_Metric")[
                ["Smoothness_PCC", "Audio_Smoothness_PCC", "Evenness_VA_Var", "Evenness_Audio_Var"]
            ]
            .mean()
            .to_dict(orient="index")
        )
        payload: dict[str, float] = {"batch/rows": float(len(results_df))}
        for metric_name, vals in metric_summary.items():
            payload[f"batch/{metric_name}/smoothness_va_pcc_mean"] = float(vals["Smoothness_PCC"])
            payload[f"batch/{metric_name}/smoothness_audio_pcc_mean"] = float(vals["Audio_Smoothness_PCC"])
            payload[f"batch/{metric_name}/evenness_va_var_mean"] = float(vals["Evenness_VA_Var"])
            payload[f"batch/{metric_name}/evenness_audio_var_mean"] = float(vals["Evenness_Audio_Var"])
        run.log(payload)
        log_dataframe_table(run, f"tables/batch_overall_{slug_ds}", overall)
        log_dataframe_table(run, f"tables/batch_summary_by_route_metric_{slug_ds}", grouped)
        if not stats_df.empty:
            log_dataframe_table(run, f"tables/batch_wilcoxon_metrics_{slug_ds}", stats_df)
        if upload_artifacts:
            artifact_paths = [output_csv]
            if not stats_df.empty and os.path.exists(stats_path):
                artifact_paths.append(stats_path)
            log_file_artifact(
                run,
                name=f"baseline-{slug_ds}-batch-results",
                artifact_type="evaluation",
                paths=artifact_paths,
                metadata={
                    "features_csv_sha256": features_sha256,
                    "total_evaluations": int(len(results_df)),
                },
            )
        finish_wandb_run(run)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Batch quadrant evaluation for Gaur (2023) baseline.")
    parser.add_argument("--dataset", choices=["deam", "dmdd"], default="deam")
    parser.add_argument("--deam-path", type=str, default=None)
    parser.add_argument("--dmdd-path", type=str, default=None)
    parser.add_argument("--dmdd-mood-only", action="store_true")
    parser.add_argument("--download-dmdd", action="store_true")
    parser.add_argument("--features-csv", type=str, default=None)
    parser.add_argument("--preset", choices=["standard", "gaur-full"], default="standard")
    parser.add_argument("--sampling-mode", choices=["random", "gaur_100pts"], default=None)
    parser.add_argument("--gaur-points-per-quadrant", type=int, default=100)
    parser.add_argument("--max-pairs-per-route", type=int, default=None)
    parser.add_argument("--n-trials", type=int, default=5)
    parser.add_argument("--k-values", nargs="+", type=int, default=None)
    parser.add_argument("--n-values", nargs="+", type=int, default=None)
    parser.add_argument("--metrics", nargs="+", default=None)
    parser.add_argument("--bidirectional", action="store_true", default=True)
    parser.add_argument("--unidirectional", action="store_true", help="Override to 6 one-way routes")
    parser.add_argument("--n-pca", type=int, default=12)
    parser.add_argument("--no-pca", action="store_true")
    parser.add_argument("--pca-order", choices=["after", "before"], default="after")
    parser.add_argument("--outlier-mode", choices=["kbins", "iqr_clip"], default="kbins")
    parser.add_argument("--iqr-mult", type=float, default=5.5)
    parser.add_argument("--stage1-mode", choices=["unique_coords", "tracks"], default="unique_coords")
    parser.add_argument("--stage2-mode", choices=["gaur_vector", "static_last"], default="gaur_vector")
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--allow-synthetic", action="store_true")
    parser.add_argument("--wandb-mode", choices=["auto", "online", "offline", "disabled"], default="disabled")
    parser.add_argument("--wandb-group", type=str, default=None)
    parser.add_argument("--wandb-run-name", type=str, default=None)
    parser.add_argument("--upload-artifacts", action="store_true")
    args = parser.parse_args()

    if args.preset == "gaur-full":
        k_vals = args.k_values or [3, 7, 11, 15, 19, 23, 27, 31]
        n_vals = args.n_values or [3, 5, 7, 11, 13, 15, 17, 19]
        samp_mode = args.sampling_mode or "gaur_100pts"
    else:
        k_vals = args.k_values or [3, 7, 11, 15, 19]
        n_vals = args.n_values or [5, 12, 19]
        samp_mode = args.sampling_mode or "random"

    run_batch_quadrant_experiments(
        n_trials=args.n_trials,
        output_csv=args.output,
        dataset_name=args.dataset,
        deam_path=args.deam_path,
        dmdd_path=args.dmdd_path,
        dmdd_mood_only=args.dmdd_mood_only,
        download_dmdd=args.download_dmdd,
        features_csv=args.features_csv,
        allow_synthetic=args.allow_synthetic,
        k_values=k_vals,
        n_values=n_vals,
        metrics=args.metrics,
        n_pca=args.n_pca,
        use_pca=not args.no_pca,
        pca_order=args.pca_order,
        outlier_mode=args.outlier_mode,
        iqr_mult=args.iqr_mult,
        stage1_mode=args.stage1_mode,
        stage2_mode=args.stage2_mode,
        bidirectional=not args.unidirectional,
        sampling_mode=samp_mode,
        gaur_points_per_quadrant=args.gaur_points_per_quadrant,
        max_pairs_per_route=args.max_pairs_per_route,
        random_state=args.random_state,
        wandb_mode=args.wandb_mode,
        wandb_group=args.wandb_group,
        wandb_run_name=args.wandb_run_name,
        upload_artifacts=args.upload_artifacts,
    )
