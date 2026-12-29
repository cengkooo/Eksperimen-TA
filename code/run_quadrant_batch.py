"""
Batch Quadrant Experiments on DEAM Dataset (Shaurya Gaur 2023 Baseline Replication).
Tests 6 quadrant transition routes:
  1. Horizontal: Q1 <-> Q2, Q3 <-> Q4
  2. Vertical:   Q1 <-> Q4, Q2 <-> Q3
  3. Diagonal:   Q1 <-> Q3, Q2 <-> Q4
Evaluates across variations of K neighbors and playlist length N.
Outputs comprehensive summary statistics to experiments/results/
"""

import argparse
import os
import sys
from pathlib import Path

import pandas as pd

try:
    from tqdm import tqdm
except ImportError:
    class tqdm:
        def __init__(self, iterable=None, total=None, desc=None, **kwargs):
            self.iterable = iterable or []
            self.total = total or (len(self.iterable) if hasattr(self.iterable, '__len__') else 0)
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


def run_batch_quadrant_experiments(
    n_trials: int = 5,
    output_csv: str | None = None,
    deam_path: str | None = None,
    features_csv: str | None = None,
    allow_synthetic: bool = False,
    k_values: list[int] | None = None,
    n_values: list[int] | None = None,
    metrics: list[str] | None = None,
    n_pca: int = 12,
    iqr_mult: float = 5.5,
    random_state: int = 42,
    wandb_mode: str = "disabled",
    wandb_group: str | None = None,
    wandb_run_name: str | None = None,
    upload_artifacts: bool = False,
):
    print("=" * 75)
    print(" BATCH QUADRANT EXPERIMENTS ON DEAM DATASET (GAUR 2023 BASELINE)")
    print("=" * 75)

    meta = get_runtime_metadata()
    print(
        f"[*] Runtime: env={meta['env_name']} | device={meta['device_type']} "
        f"| gpu={meta['gpu_name']} | git={meta['git_commit_sha']}"
    )
    get_torch_device(prefer_cuda=True)
    log_vram_usage()

    deam_dir = deam_path or get_default_deam_path()
    df_raw, audio_cols = load_or_generate_deam_dataset(
        deam_root=deam_dir,
        features_csv_path=features_csv,
        random_state=random_state,
        allow_synthetic=allow_synthetic,
    )
    audio_mode = "SYNTHETIC AUDIO DRY-RUN" if df_raw.attrs.get("is_synthetic_audio") else "REAL AUDIO"
    print(f"[+] Loaded DEAM ({audio_mode}): {len(df_raw)} songs, {len(audio_cols)} audio features.")

    preprocessor = GaurPreprocessor(n_pca_components=n_pca, iqr_multiplier=iqr_mult)
    df_clean, pca_cols = preprocessor.fit_transform(df_raw, audio_feature_cols=audio_cols)

    dataset = SongDatasetClass(df=df_clean, audio_feature_cols=pca_cols)
    print(f"[+] KD-Tree indexed on {len(dataset.unique_coords)} unique DEAM points.")

    routes = [
        ("Diagonal_Q3_to_Q1", 3, 1),
        ("Diagonal_Q2_to_Q4", 2, 4),
        ("Horizontal_Q1_to_Q2", 1, 2),
        ("Horizontal_Q3_to_Q4", 3, 4),
        ("Vertical_Q1_to_Q4", 1, 4),
        ("Vertical_Q2_to_Q3", 2, 3),
    ]

    k_options = k_values if k_values is not None else [5, 7, 15]
    n_options = n_values if n_values is not None else [5, 12, 19]
    metrics_options = metrics if metrics is not None else ['cosine', 'euclidean', 'manhattan']

    records = []
    total_combinations = len(routes) * len(k_options) * len(n_options) * len(metrics_options) * n_trials
    print(f"[*] Running {total_combinations} playlist evaluations...")

    pbar = tqdm(total=total_combinations, desc="Evaluating Playlists")

    for route_name, q_start, q_dest in routes:
        for k in k_options:
            for length in n_options:
                for metric in metrics_options:
                    generator = TwoStagePlaylistGenerator(dataset=dataset, k_neighbors=k, metric=metric)
                    for trial_idx in range(n_trials):
                        seed = 1000 + trial_idx * 17
                        try:
                            s_start = dataset.get_song_in_quadrant(q_start, seed=seed)
                            s_dest = dataset.get_song_in_quadrant(q_dest, seed=seed + 999)

                            p_df = generator.generate_playlist(
                                start_track_id=s_start['track_id'],
                                dest_track_id=s_dest['track_id'],
                                playlist_length=length
                            )
                            eval_res = evaluate_playlist(p_df, audio_feature_cols=pca_cols)

                            records.append({
                                'Route': route_name,
                                'Start_Quadrant': q_start,
                                'Dest_Quadrant': q_dest,
                                'K_Neighbors': k,
                                'Playlist_Length': length,
                                'Distance_Metric': metric,
                                'Trial': trial_idx,
                                'Smoothness_PCC': eval_res['smoothness_va_pcc'],
                                'Evenness_VA_Var': eval_res['evenness_va_var'],
                                'Evenness_Audio_Var': eval_res['evenness_audio_var'],
                                'Mean_VA_Step': eval_res['evenness_va_mean_rmse'],
                                'Mean_Audio_Step': eval_res['evenness_audio_mean_rmse']
                            })
                        except Exception as exc:
                            print(f"[WARN] Failed {route_name} K={k} N={length} metric={metric} trial={trial_idx}: {exc}")
                        pbar.update(1)

    pbar.close()

    results_df = pd.DataFrame(records)
    if output_csv is None:
        out_dir = os.path.join(exp_root, "results", "tables")
        os.makedirs(out_dir, exist_ok=True)
        output_csv = os.path.join(out_dir, "batch_quadrant_experiments_deam.csv")

    results_df.to_csv(output_csv, index=False)
    print(f"\n[+] Successfully saved {len(results_df)} batch experiment rows to:\n    {output_csv}")

    # Summary table (mean ± std)
    grouped = (
        results_df.groupby(['Route', 'Distance_Metric'])[
            ['Smoothness_PCC', 'Evenness_VA_Var', 'Evenness_Audio_Var']
        ]
        .agg(['mean', 'std'])
        .reset_index()
    )
    print("\n=== AGGREGATED BENCHMARK BY ROUTE & METRIC (MEAN / STD) ===")
    print(grouped.to_string(index=False))

    # Paired Wilcoxon signed-rank test across distance metrics (paired by Route, K, N, Trial)
    stats_df = pd.DataFrame()
    stats_path = os.path.join(os.path.dirname(output_csv), "batch_wilcoxon_metrics_deam.csv")
    try:
        from scipy.stats import wilcoxon

        pivot_pcc = results_df.pivot(
            index=['Route', 'K_Neighbors', 'Playlist_Length', 'Trial'],
            columns='Distance_Metric',
            values='Smoothness_PCC',
        ).dropna()
        stat_records = []
        metric_pairs = [('cosine', 'euclidean'), ('cosine', 'manhattan'), ('euclidean', 'manhattan')]
        for m_a, m_b in metric_pairs:
            if m_a in pivot_pcc.columns and m_b in pivot_pcc.columns:
                diff = pivot_pcc[m_a] - pivot_pcc[m_b]
                if (diff != 0).any():
                    stat, p_val = wilcoxon(pivot_pcc[m_a], pivot_pcc[m_b])
                else:
                    stat, p_val = 0.0, 1.0
                stat_records.append({
                    'Metric_A': m_a,
                    'Metric_B': m_b,
                    'N_Pairs': len(pivot_pcc),
                    'Mean_Diff_A_minus_B': float(diff.mean()),
                    'Wilcoxon_Stat': float(stat),
                    'p_value': float(p_val),
                    'Significant_0.05': bool(p_val < 0.05),
                })
        if stat_records:
            stats_df = pd.DataFrame(stat_records)
            stats_df.to_csv(stats_path, index=False)
            print("\n=== PAIRED WILCOXON SIGNED-RANK TEST (SMOOTHNESS PCC) ===")
            print(stats_df.to_string(index=False))
            print(f"[+] Saved Wilcoxon summary to: {stats_path}")
    except Exception as exc:
        print(f"[WARN] Could not compute Wilcoxon summary: {exc}")

    # Optional Weights & Biases logging
    features_csv_used = df_raw.attrs.get("features_csv_path")
    features_sha256 = compute_sha256(features_csv_used) if features_csv_used else None
    run, _ = init_wandb_run(
        job_type="baseline-quadrant-batch",
        mode=wandb_mode,
        group=wandb_group,
        run_name=wandb_run_name,
        config={
            "feature_source": df_raw.attrs.get("feature_source", "unknown"),
            "is_synthetic_audio": bool(df_raw.attrs.get("is_synthetic_audio", False)),
            "features_csv_sha256": features_sha256,
            "n_trials": n_trials,
            "k_values": k_options,
            "n_values": n_options,
            "metrics": metrics_options,
            "n_pca": n_pca,
            "iqr_mult": iqr_mult,
            "random_state": random_state,
            "total_evaluations": int(len(results_df)),
        },
        tags=["baseline-gaur", "quadrant-batch"],
    )
    if run is not None:
        metric_summary = (
            results_df.groupby("Distance_Metric")[["Smoothness_PCC", "Evenness_VA_Var", "Evenness_Audio_Var"]]
            .mean()
            .to_dict(orient="index")
        )
        payload: dict[str, float] = {"batch/rows": float(len(results_df))}
        for metric_name, vals in metric_summary.items():
            payload[f"batch/{metric_name}/smoothness_pcc_mean"] = float(vals["Smoothness_PCC"])
            payload[f"batch/{metric_name}/evenness_va_var_mean"] = float(vals["Evenness_VA_Var"])
            payload[f"batch/{metric_name}/evenness_audio_var_mean"] = float(vals["Evenness_Audio_Var"])
        run.log(payload)
        log_dataframe_table(run, "tables/batch_summary_by_route_metric", grouped)
        if not stats_df.empty:
            log_dataframe_table(run, "tables/batch_wilcoxon_metrics_deam", stats_df)
        if upload_artifacts:
            artifact_paths = [output_csv]
            if not stats_df.empty and os.path.exists(stats_path):
                artifact_paths.append(stats_path)
            log_file_artifact(
                run,
                name="baseline-quadrant-batch-results",
                artifact_type="evaluation",
                paths=artifact_paths,
                metadata={
                    "features_csv_sha256": features_sha256,
                    "total_evaluations": int(len(results_df)),
                },
            )
        finish_wandb_run(run)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Batch 6-route quadrant evaluation for Gaur (2023) baseline.")
    parser.add_argument("--deam-path", type=str, default=None, help="Override DEAM root directory")
    parser.add_argument("--features-csv", type=str, default=None, help="Optional extracted DEAM features CSV")
    parser.add_argument("--n-trials", type=int, default=5, help="Number of trials per config (default: 5)")
    parser.add_argument("--k-values", nargs="+", type=int, default=[5, 7, 15], help="List of Stage 1 K values")
    parser.add_argument("--n-values", nargs="+", type=int, default=[5, 12, 19], help="List of playlist lengths N")
    parser.add_argument("--metrics", nargs="+", default=["cosine", "euclidean", "manhattan"], help="Stage 2 distance metrics")
    parser.add_argument("--n-pca", type=int, default=12, help="Number of PCA components (default: 12)")
    parser.add_argument("--iqr-mult", type=float, default=5.5, help="IQR outlier clipping multiplier (default: 5.5)")
    parser.add_argument("--random-state", type=int, default=42, help="Random state (default: 42)")
    parser.add_argument("--output", type=str, default=None, help="Output CSV path")
    parser.add_argument("--allow-synthetic", action="store_true", help="Allow synthetic audio features for dry-runs")
    parser.add_argument("--wandb-mode", choices=["auto", "online", "offline", "disabled"], default="disabled", help="W&B logging mode (default: disabled)")
    parser.add_argument("--wandb-group", type=str, default=None, help="Optional W&B run group")
    parser.add_argument("--wandb-run-name", type=str, default=None, help="Optional W&B run name")
    parser.add_argument("--upload-artifacts", action="store_true", help="Upload batch CSV outputs as W&B Artifacts")
    args = parser.parse_args()
    run_batch_quadrant_experiments(
        n_trials=args.n_trials,
        output_csv=args.output,
        deam_path=args.deam_path,
        features_csv=args.features_csv,
        allow_synthetic=args.allow_synthetic,
        k_values=args.k_values,
        n_values=args.n_values,
        metrics=args.metrics,
        n_pca=args.n_pca,
        iqr_mult=args.iqr_mult,
        random_state=args.random_state,
        wandb_mode=args.wandb_mode,
        wandb_group=args.wandb_group,
        wandb_run_name=args.wandb_run_name,
        upload_artifacts=args.upload_artifacts,
    )
