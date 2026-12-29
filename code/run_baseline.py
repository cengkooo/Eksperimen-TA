"""
End-to-End Experiment Execution for Shaurya Gaur (2023) Baseline Replication.
Supports:
  - `--dataset dmdd` (Deezer Mood Detection Dataset, 18,644 songs; Gaur's original dataset)
  - `--dataset deam` (DEAM, 1,802 songs; thesis comparison bridge)
"""

import argparse
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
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

from src.models.baseline_gaur.dataset import (
    SongDatasetClass,
    generate_synthetic_dataset,
)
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
    log_image_file,
)


def plot_playlist_trajectory(playlist_dfs: dict, save_path: str, dataset_label: str = "DEAM"):
    """Visualizes the 2D emotional path on the Russell Circumplex Model."""
    plt.figure(figsize=(8, 8))
    plt.axhline(0, color="gray", linestyle="--", alpha=0.5)
    plt.axvline(0, color="gray", linestyle="--", alpha=0.5)

    plt.text(0.5, 0.85, "Q1: Happy / Exuberant", fontsize=11, color="green", ha="center", weight="bold")
    plt.text(-0.5, 0.85, "Q2: Angry / Anxious", fontsize=11, color="red", ha="center", weight="bold")
    plt.text(-0.5, -0.85, "Q3: Sad / Depressed", fontsize=11, color="blue", ha="center", weight="bold")
    plt.text(0.5, -0.85, "Q4: Calm / Relaxed", fontsize=11, color="teal", ha="center", weight="bold")

    markers = ["o-", "s--", "^:", "D-.", "x-"]
    for idx, (label, df) in enumerate(playlist_dfs.items()):
        marker = markers[idx % len(markers)]
        plt.plot(df["valence"], df["arousal"], marker, label=label, linewidth=2, markersize=6)
        plt.scatter(df.iloc[0]["valence"], df.iloc[0]["arousal"], color="black", s=120, zorder=5)
        plt.scatter(df.iloc[-1]["valence"], df.iloc[-1]["arousal"], color="gold", edgecolor="black", s=150, zorder=5)

    plt.title(
        f"Baseline Gaur (2023): Mood-Dynamic Playlist on {dataset_label}\n2D Emotion Space Traversal",
        fontsize=12,
        weight="bold",
    )
    plt.xlabel("Valence (Negative -> Positive)", fontsize=11)
    plt.ylabel("Arousal (Calm -> Energetic)", fontsize=11)
    plt.xlim(-1.05, 1.05)
    plt.ylim(-1.05, 1.05)
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.legend(loc="lower left")
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"[+] Trajectory plot successfully saved to: {save_path}")


def main():
    parser = argparse.ArgumentParser(description="Run Shaurya Gaur (2023) Baseline Replication.")
    parser.add_argument("--dataset", choices=["deam", "dmdd"], default="deam", help="Dataset: dmdd or deam")
    parser.add_argument("--deam_path", type=str, default=None, help="Path to DEAM dataset directory")
    parser.add_argument("--dmdd-path", type=str, default=None, help="Path to deezer.zip or extracted DMDD dir")
    parser.add_argument("--dmdd-mood-only", action="store_true", help="Use V-A directly as Stage 2 features (Gaur Table 15 'Deezer')")
    parser.add_argument("--download-dmdd", action="store_true", help="Download DMDD CSVs from GitHub if missing")
    parser.add_argument("--k_neighbors", type=int, default=7, help="K candidates in Stage 1 KNN (Gaur default: 7)")
    parser.add_argument("--playlist_length", type=int, default=12, help="Length N of generated playlist (Gaur default: 12)")
    parser.add_argument("--n-pca", type=int, default=12, help="Number of PCA components (default: 12)")
    parser.add_argument("--no-pca", action="store_true", help="Disable PCA reduction")
    parser.add_argument("--pca-order", choices=["after", "before"], default="after", help="PCA position vs PT/outlier step")
    parser.add_argument("--outlier-mode", choices=["kbins", "iqr_clip"], default="kbins", help="Outlier handling mode (Gaur §6.2 kbins vs §9.4 iqr_clip)")
    parser.add_argument("--iqr-mult", type=float, default=5.5, help="IQR outlier multiplier (default: 5.5)")
    parser.add_argument("--stage1-mode", choices=["unique_coords", "tracks"], default="unique_coords")
    parser.add_argument("--stage2-mode", choices=["gaur_vector", "static_last"], default="gaur_vector")
    parser.add_argument(
        "--metrics",
        nargs="+",
        default=["euclidean", "manhattan", "cosine", "jaccard", "random"],
        help="Stage 2 distance metrics",
    )
    parser.add_argument("--seed-start", type=int, default=101, help="Seed for start song selection")
    parser.add_argument("--seed-dest", type=int, default=202, help="Seed for destination song selection")
    parser.add_argument("--random-state", type=int, default=42, help="Random state for reproducibility")
    parser.add_argument("--features-csv", type=str, default=None, help="Optional extracted audio features CSV")
    parser.add_argument("--allow-synthetic", action="store_true", help="Allow synthetic audio features strictly for dry-runs")
    parser.add_argument("--output_dir", type=str, default=None, help="Output directory for results and plots")
    parser.add_argument("--wandb-mode", choices=["auto", "online", "offline", "disabled"], default="disabled")
    parser.add_argument("--wandb-group", type=str, default=None)
    parser.add_argument("--wandb-run-name", type=str, default=None)
    parser.add_argument("--upload-artifacts", action="store_true")
    args = parser.parse_args()

    out_dir = args.output_dir or os.path.join(exp_root, "results")
    tables_dir = os.path.join(out_dir, "tables") if args.output_dir is None else out_dir
    playlists_dir = os.path.join(out_dir, "playlists") if args.output_dir is None else out_dir
    figures_dir = os.path.join(out_dir, "figures") if args.output_dir is None else out_dir
    for d in (tables_dir, playlists_dir, figures_dir):
        os.makedirs(d, exist_ok=True)

    print("=" * 75)
    print(f" BASELINE REPLICATION: SHAURYA GAUR (2023) | DATASET={args.dataset.upper()}")
    print(f" stage1={args.stage1_mode} | stage2={args.stage2_mode} | outlier={args.outlier_mode} | pca_order={args.pca_order}")
    print("=" * 75)

    meta = get_runtime_metadata()
    print(
        f"[*] Runtime: env={meta['env_name']} | device={meta['device_type']} "
        f"| gpu={meta['gpu_name']} | git={meta['git_commit_sha']}"
    )
    get_torch_device(prefer_cuda=True)
    log_vram_usage()

    if args.dataset == "dmdd":
        df_raw, audio_cols = load_dmdd_dataset(
            dmdd_path=args.dmdd_path,
            features_csv_path=args.features_csv,
            mood_only=args.dmdd_mood_only or (args.features_csv is None),
            download_if_missing=args.download_dmdd,
        )
        dataset_name = (
            "DMDD (18,644 Tracks, Mood-Only)"
            if df_raw.attrs.get("feature_source") == "dmdd_mood_only"
            else f"DMDD + External Features ({len(df_raw)} Tracks)"
        )
        slug_ds = "dmdd"
    else:
        deam_dir = args.deam_path or get_default_deam_path()
        if os.path.exists(deam_dir):
            print(f"[*] Loading Primary Dataset: DEAM from {deam_dir}...")
            df_raw, audio_cols = load_or_generate_deam_dataset(
                deam_root=deam_dir,
                features_csv_path=args.features_csv,
                random_state=args.random_state,
                allow_synthetic=args.allow_synthetic,
            )
            is_synthetic = bool(df_raw.attrs.get("is_synthetic_audio", False))
            dataset_name = (
                "DEAM (Real V-A + SYNTHETIC AUDIO DRY-RUN)"
                if is_synthetic
                else f"DEAM ({len(df_raw)} Tracks, Real Audio)"
            )
        elif args.allow_synthetic:
            print("[WARNING] DEAM directory not found; generating full synthetic dataset (--allow-synthetic).")
            df_raw, audio_cols = generate_synthetic_dataset(n_samples=1500, random_state=args.random_state)
            dataset_name = "Synthetic Baseline (DRY-RUN)"
        else:
            raise FileNotFoundError(
                f"DEAM directory not found at: {deam_dir}. "
                "Set DEAM_ROOT or pass --deam_path (or --allow-synthetic for dry-runs only)."
            )
        slug_ds = "deam"

    print(f"[+] Active Dataset: {dataset_name} | Total Tracks: {len(df_raw)} | Audio Features: {len(audio_cols)}")

    is_mood_only = df_raw.attrs.get("feature_source") == "dmdd_mood_only"
    if is_mood_only:
        print("[*] Mood-only mode: passing scaled V-A directly to Stage 2 (exact Gaur Table 15 'Deezer' row).")
        df_clean = df_raw.copy()
        feat_cols = list(audio_cols)
        var_exp = np.array([], dtype=np.float64)
    else:
        use_pca = not args.no_pca
        print(
            f"[*] Preprocessing: outlier={args.outlier_mode} ({args.iqr_mult}x IQR), "
            f"Yeo-Johnson, use_pca={use_pca} (order={args.pca_order}, k={args.n_pca}), MinMax [-1, 1]..."
        )
        preprocessor = GaurPreprocessor(
            n_pca_components=args.n_pca,
            iqr_multiplier=args.iqr_mult,
            outlier_mode=args.outlier_mode,
            pca_order=args.pca_order,
            use_pca=use_pca,
            random_state=args.random_state,
        )
        df_clean, feat_cols = preprocessor.fit_transform(df_raw, audio_feature_cols=audio_cols)
        var_exp = preprocessor.get_explained_variance_ratio()
        if var_exp.size > 0:
            print(f"[+] PCA {len(feat_cols)} Components Fitted. Cumulative Explained Variance: {np.sum(var_exp)*100:.2f}%")
        if preprocessor.discretized_col_indices_:
            print(f"[+] KBinsDiscretizer(20) applied to column indices: {preprocessor.discretized_col_indices_}")

    dataset = SongDatasetClass(df=df_clean, audio_feature_cols=feat_cols)
    print(f"[+] KD-Tree indexed over {len(dataset.unique_coords)} unique coordinate points.")

    song_start = dataset.get_song_in_quadrant(quadrant=3, seed=args.seed_start)
    song_dest = dataset.get_song_in_quadrant(quadrant=1, seed=args.seed_dest)

    print("\n" + "-" * 75)
    print(f"[*] Benchmark Traversal on {dataset_name}:")
    print(f"    Origin (Q3 Sad)  : '{song_start['song_title']}' [V={song_start['valence']:.3f}, A={song_start['arousal']:.3f}]")
    print(f"    Target (Q1 Happy): '{song_dest['song_title']}' [V={song_dest['valence']:.3f}, A={song_dest['arousal']:.3f}]")
    print(f"    Parameters       : Length N={args.playlist_length}, Stage 1 K={args.k_neighbors}")
    print("-" * 75)

    results_summary = []
    playlist_dict = {}

    for metric in args.metrics:
        generator = TwoStagePlaylistGenerator(
            dataset=dataset,
            k_neighbors=args.k_neighbors,
            metric=metric,
            stage1_mode=args.stage1_mode,
            stage2_mode=args.stage2_mode,
            random_state=args.random_state,
        )
        playlist_df = generator.generate_playlist(
            start_track_id=song_start["track_id"],
            dest_track_id=song_dest["track_id"],
            playlist_length=args.playlist_length,
        )
        playlist_dict[f"Stage 2: {metric.capitalize()}"] = playlist_df

        eval_metrics = evaluate_playlist(playlist_df, audio_feature_cols=feat_cols)
        results_summary.append({
            "Metric": metric.capitalize(),
            "Smoothness (PCC)": eval_metrics["smoothness_va_pcc"],
            "Audio Smoothness (PCC)": eval_metrics["smoothness_audio_pcc"],
            "Evenness V-A Var": eval_metrics["evenness_va_var"],
            "Evenness Audio Var": eval_metrics["evenness_audio_var"],
            "Mean V-A Step": eval_metrics["evenness_va_mean_rmse"],
            "Mean Audio Step": eval_metrics["evenness_audio_mean_rmse"],
        })

    summary_df = pd.DataFrame(results_summary)
    print(f"\n=== EXPERIMENTAL RESULTS SUMMARY ON {args.dataset.upper()} (Gaur 2023 Metrics) ===")
    print(summary_df.to_string(index=False))

    summary_path = os.path.join(tables_dir, f"metrics_comparison_{slug_ds}.csv")
    summary_df.to_csv(summary_path, index=False)
    print(f"\n[+] Saved metrics comparison table to: {summary_path}")

    # Default primary metric follows Gaur §9 (Euclidean p-Norm).
    preferred_key = "Stage 2: Euclidean" if "Stage 2: Euclidean" in playlist_dict else next(iter(playlist_dict))
    winning_df = playlist_dict[preferred_key]
    slug_metric = preferred_key.split(": ", 1)[-1].lower()
    winning_path = os.path.join(playlists_dir, f"baseline_{slug_metric}_{slug_ds}_playlist.csv")
    winning_df.to_csv(winning_path, index=False)
    print(f"[+] Saved baseline {preferred_key} playlist (length {len(winning_df)}) to: {winning_path}")

    plot_path = os.path.join(figures_dir, f"baseline_{slug_ds}_traversal_plot.png")
    plot_playlist_trajectory(playlist_dict, plot_path, dataset_label=dataset_name)

    features_csv_used = df_raw.attrs.get("features_csv_path")
    features_sha256 = compute_sha256(features_csv_used) if features_csv_used else None
    run, _ = init_wandb_run(
        job_type=f"baseline-{slug_ds}-single",
        mode=args.wandb_mode,
        group=args.wandb_group,
        run_name=args.wandb_run_name,
        config={
            "dataset": dataset_name,
            "dataset_slug": slug_ds,
            "feature_source": df_raw.attrs.get("feature_source", "synthetic_full"),
            "is_synthetic_audio": bool(df_raw.attrs.get("is_synthetic_audio", False)),
            "features_csv_sha256": features_sha256,
            "stage1_mode": args.stage1_mode,
            "stage2_mode": args.stage2_mode,
            "outlier_mode": args.outlier_mode,
            "pca_order": args.pca_order,
            "use_pca": not args.no_pca and not is_mood_only,
            "k_neighbors": args.k_neighbors,
            "playlist_length": args.playlist_length,
            "n_pca": args.n_pca,
            "iqr_mult": args.iqr_mult,
            "metrics": args.metrics,
            "seed_start": args.seed_start,
            "seed_dest": args.seed_dest,
            "random_state": args.random_state,
            "pca_explained_variance_cum": float(np.sum(var_exp)) if var_exp.size else None,
        },
        tags=["gaur-2023", slug_ds, "single-run"],
    )
    if run is not None:
        log_payload: dict[str, float] = {}
        if var_exp.size:
            log_payload["pca/explained_variance_cum"] = float(np.sum(var_exp))
        for row in results_summary:
            m_key = row["Metric"].lower()
            log_payload[f"{m_key}/smoothness_va_pcc"] = float(row["Smoothness (PCC)"])
            log_payload[f"{m_key}/smoothness_audio_pcc"] = float(row["Audio Smoothness (PCC)"])
            log_payload[f"{m_key}/evenness_va_var"] = float(row["Evenness V-A Var"])
            log_payload[f"{m_key}/evenness_audio_var"] = float(row["Evenness Audio Var"])
            log_payload[f"{m_key}/mean_va_step"] = float(row["Mean V-A Step"])
            log_payload[f"{m_key}/mean_audio_step"] = float(row["Mean Audio Step"])
        run.log(log_payload)
        log_dataframe_table(run, f"tables/metrics_comparison_{slug_ds}", summary_df)
        log_dataframe_table(run, f"tables/selected_playlist_{slug_ds}", winning_df)
        log_image_file(run, f"figures/baseline_{slug_ds}_traversal_plot", plot_path)
        if args.upload_artifacts:
            log_file_artifact(
                run,
                name=f"baseline-{slug_ds}-single-results",
                artifact_type="evaluation",
                paths=[summary_path, winning_path, plot_path],
                metadata={
                    "features_csv_sha256": features_sha256,
                    "feature_source": df_raw.attrs.get("feature_source", "synthetic_full"),
                },
            )
        finish_wandb_run(run)

    print(f"\n[V] {args.dataset.upper()} Baseline experiment execution completed successfully!")
    print("=" * 75)


if __name__ == "__main__":
    main()
