"""
End-to-End Experiment Execution for Shaurya Gaur (2023) Baseline.
Primary Dataset: DEAM (Database for Emotion Analysis in Music)
Hardware: Auto-detects CUDA GPU (PyTorch) with CPU fallback (NumPy/SciPy).

Runs:
1. Loads primary dataset DEAM (1,802 songs) from DEAM_ROOT / src/data/raw/DEAM/ with normalized Valence-Arousal [-1, 1]
2. Preprocessing: IQR Discretizer -> Yeo-Johnson PowerTransformer -> 12D PCA -> MinMaxScaler [-1, 1]
3. SongDatasetClass & KD-Tree indexing on 2D emotion space
4. 4-Quadrant Traversal experiment (e.g. Sad (Q3) -> Happy (Q1))
5. Stage 2 Distance Metric Evaluation (Cosine vs. Euclidean vs. Manhattan)
6. Metrics: Smoothness (PCC) and Evenness (Var(RMSE) / sqrt(D))
7. Trajectory visualization plot saved to results/
"""

import argparse
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Ensure EXPERIMENT root is importable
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
    plt.axhline(0, color='gray', linestyle='--', alpha=0.5)
    plt.axvline(0, color='gray', linestyle='--', alpha=0.5)

    # Quadrant labels
    plt.text(0.5, 0.85, 'Q1: Happy / Exuberant', fontsize=11, color='green', ha='center', weight='bold')
    plt.text(-0.5, 0.85, 'Q2: Angry / Anxious', fontsize=11, color='red', ha='center', weight='bold')
    plt.text(-0.5, -0.85, 'Q3: Sad / Depressed', fontsize=11, color='blue', ha='center', weight='bold')
    plt.text(0.5, -0.85, 'Q4: Calm / Relaxed', fontsize=11, color='teal', ha='center', weight='bold')

    markers = ['o-', 's--', '^:']
    for idx, (label, df) in enumerate(playlist_dfs.items()):
        marker = markers[idx % len(markers)]
        plt.plot(df['valence'], df['arousal'], marker, label=label, linewidth=2, markersize=7)
        # Highlight start and end
        plt.scatter(df.iloc[0]['valence'], df.iloc[0]['arousal'], color='black', s=120, zorder=5)
        plt.scatter(df.iloc[-1]['valence'], df.iloc[-1]['arousal'], color='gold', edgecolor='black', s=150, zorder=5)

    plt.title(f"Baseline Gaur (2023): Mood-Dynamic Playlist on {dataset_label}\n2D Emotion Space Traversal", fontsize=12, weight='bold')
    plt.xlabel("Valence (Negative -> Positive)", fontsize=11)
    plt.ylabel("Arousal (Calm -> Energetic)", fontsize=11)
    plt.xlim(-1.05, 1.05)
    plt.ylim(-1.05, 1.05)
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.legend(loc='lower left')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"[+] Trajectory plot successfully saved to: {save_path}")


def main():
    parser = argparse.ArgumentParser(description="Run Shaurya Gaur (2023) Baseline Replication with DEAM Dataset")
    parser.add_argument('--deam_path', type=str, default=None, help="Path to DEAM dataset directory")
    parser.add_argument('--use_deam', action='store_true', default=True, help="Use primary DEAM dataset (default: True)")
    parser.add_argument('--k_neighbors', type=int, default=7, help="K candidates in Stage 1 KNN (Gaur default: 7)")
    parser.add_argument('--playlist_length', type=int, default=12, help="Length N of generated playlist (Gaur default: 12)")
    parser.add_argument('--n-pca', type=int, default=12, help="Number of PCA components (default: 12)")
    parser.add_argument('--iqr-mult', type=float, default=5.5, help="IQR outlier clipping multiplier (default: 5.5)")
    parser.add_argument('--metrics', nargs='+', default=['cosine', 'euclidean', 'manhattan'], help="Stage 2 distance metrics")
    parser.add_argument('--seed-start', type=int, default=101, help="Seed for start song selection (default: 101)")
    parser.add_argument('--seed-dest', type=int, default=202, help="Seed for destination song selection (default: 202)")
    parser.add_argument('--random-state', type=int, default=42, help="Random state for synthetic dry-run / reproducibility")
    parser.add_argument('--features-csv', type=str, default=None, help="Optional path to extracted DEAM acoustic features CSV")
    parser.add_argument('--allow-synthetic', action='store_true', help="Allow synthetic audio features strictly for pipeline dry-runs")
    parser.add_argument('--output_dir', type=str, default=None, help="Output directory for results and plots")
    parser.add_argument('--wandb-mode', choices=['auto', 'online', 'offline', 'disabled'], default='disabled', help="W&B logging mode (default: disabled)")
    parser.add_argument('--wandb-group', type=str, default=None, help="Optional W&B run group")
    parser.add_argument('--wandb-run-name', type=str, default=None, help="Optional W&B run name")
    parser.add_argument('--upload-artifacts', action='store_true', help="Upload CSV/PNG outputs as W&B Artifacts")
    args = parser.parse_args()

    out_dir = args.output_dir or os.path.join(exp_root, "results")
    tables_dir = os.path.join(out_dir, "tables") if args.output_dir is None else out_dir
    playlists_dir = os.path.join(out_dir, "playlists") if args.output_dir is None else out_dir
    figures_dir = os.path.join(out_dir, "figures") if args.output_dir is None else out_dir
    for d in (tables_dir, playlists_dir, figures_dir):
        os.makedirs(d, exist_ok=True)

    print("=" * 75)
    print(" BASELINE REPLICATION: SHAURYA GAUR (2023 / EvoMUSART 2024)")
    print(" Mood-Dynamic Playlist Interpolating Emotions Using Two-Stage KNN")
    print(" Primary Dataset: DEAM (Database for Emotion Analysis in Music)")
    print("=" * 75)

    # 0. Hardware / CUDA status check
    meta = get_runtime_metadata()
    print(
        f"[*] Runtime: env={meta['env_name']} | device={meta['device_type']} "
        f"| gpu={meta['gpu_name']} | git={meta['git_commit_sha']}"
    )
    get_torch_device(prefer_cuda=True)
    log_vram_usage()

    # 1. Load Dataset (DEAM as Primary Dataset)
    deam_dir = args.deam_path or get_default_deam_path()
    if args.use_deam and os.path.exists(deam_dir):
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
            else "DEAM (1,802 Tracks, Real Audio)"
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

    print(f"[+] Active Dataset: {dataset_name} | Total Tracks: {len(df_raw)} | Audio Features: {len(audio_cols)}")

    # 2. Preprocessing Pipeline
    print(f"[*] Running Gaur Preprocessing (IQR Clipping {args.iqr_mult}x -> Yeo-Johnson -> {args.n_pca}D PCA -> MinMaxScaler [-1, 1])...")
    preprocessor = GaurPreprocessor(n_pca_components=args.n_pca, iqr_multiplier=args.iqr_mult)
    df_clean, pca_cols = preprocessor.fit_transform(df_raw, audio_feature_cols=audio_cols)
    var_exp = preprocessor.get_explained_variance_ratio()
    print(f"[+] PCA {len(pca_cols)} Components Fitted. Cumulative Explained Variance: {np.sum(var_exp)*100:.2f}%")

    # 3. Build Spatial Index & Dataset Container
    print("[*] Building KD-Tree over unique Valence-Arousal coordinates...")
    dataset = SongDatasetClass(df=df_clean, audio_feature_cols=pca_cols)
    print(f"[+] KD-Tree indexed over {len(dataset.unique_coords)} unique coordinate points.")

    # 4. Define 4-Quadrant Traversal Test
    # Q3 (Sad) -> Q1 (Happy): Valence [- -> +], Arousal [- -> +]
    song_start = dataset.get_song_in_quadrant(quadrant=3, seed=args.seed_start)
    song_dest = dataset.get_song_in_quadrant(quadrant=1, seed=args.seed_dest)

    print("\n" + "-" * 75)
    print(f"[*] Benchmark Traversal on {dataset_name}:")
    print(f"    Origin (Q3 Sad)  : '{song_start['song_title']}' [V={song_start['valence']:.3f}, A={song_start['arousal']:.3f}]")
    print(f"    Target (Q1 Happy): '{song_dest['song_title']}' [V={song_dest['valence']:.3f}, A={song_dest['arousal']:.3f}]")
    print(f"    Parameters       : Length N={args.playlist_length}, Stage 1 K={args.k_neighbors}")
    print("-" * 75)

    # 5. Compare Stage 2 Distance Metrics (Cosine vs. Euclidean vs. Manhattan)
    metrics_to_test = args.metrics
    results_summary = []
    playlist_dict = {}

    for metric in metrics_to_test:
        generator = TwoStagePlaylistGenerator(dataset=dataset, k_neighbors=args.k_neighbors, metric=metric)
        playlist_df = generator.generate_playlist(
            start_track_id=song_start['track_id'],
            dest_track_id=song_dest['track_id'],
            playlist_length=args.playlist_length
        )
        playlist_dict[f"Stage 2: {metric.capitalize()}"] = playlist_df

        # Calculate Gaur's Evaluation Metrics
        eval_metrics = evaluate_playlist(playlist_df, audio_feature_cols=pca_cols)
        results_summary.append({
            'Metric': metric.capitalize(),
            'Smoothness (PCC)': eval_metrics['smoothness_va_pcc'],
            'Evenness V-A Var': eval_metrics['evenness_va_var'],
            'Evenness Audio Var': eval_metrics['evenness_audio_var'],
            'Mean V-A Step': eval_metrics['evenness_va_mean_rmse'],
            'Mean Audio Step': eval_metrics['evenness_audio_mean_rmse']
        })

    summary_df = pd.DataFrame(results_summary)
    print("\n=== EXPERIMENTAL RESULTS SUMMARY ON DEAM (Gaur 2023 Metrics) ===")
    print(summary_df.to_string(index=False))

    # Save CSV outputs
    summary_path = os.path.join(tables_dir, "metrics_comparison_deam.csv")
    summary_df.to_csv(summary_path, index=False)
    print(f"\n[+] Saved metrics comparison table to: {summary_path}")

    # Save detailed playlist for primary metric (prefer Cosine when available)
    preferred_key = "Stage 2: Cosine" if "Stage 2: Cosine" in playlist_dict else next(iter(playlist_dict))
    winning_df = playlist_dict[preferred_key]
    slug = preferred_key.split(": ", 1)[-1].lower()
    winning_path = os.path.join(playlists_dir, f"baseline_{slug}_deam_playlist.csv")
    winning_df.to_csv(winning_path, index=False)
    print(f"[+] Saved baseline {preferred_key} playlist (length {len(winning_df)}) to: {winning_path}")

    # 6. Plot and save trajectory visualization
    plot_path = os.path.join(figures_dir, "baseline_deam_traversal_plot.png")
    plot_playlist_trajectory(playlist_dict, plot_path, dataset_label="DEAM Dataset")

    # 7. Optional Weights & Biases logging
    features_csv_used = df_raw.attrs.get("features_csv_path")
    features_sha256 = compute_sha256(features_csv_used) if features_csv_used else None
    run, _ = init_wandb_run(
        job_type="baseline-single-run",
        mode=args.wandb_mode,
        group=args.wandb_group,
        run_name=args.wandb_run_name,
        config={
            "dataset": dataset_name,
            "feature_source": df_raw.attrs.get("feature_source", "synthetic_full"),
            "is_synthetic_audio": bool(df_raw.attrs.get("is_synthetic_audio", False)),
            "features_csv_sha256": features_sha256,
            "k_neighbors": args.k_neighbors,
            "playlist_length": args.playlist_length,
            "n_pca": args.n_pca,
            "iqr_mult": args.iqr_mult,
            "metrics": args.metrics,
            "seed_start": args.seed_start,
            "seed_dest": args.seed_dest,
            "random_state": args.random_state,
            "pca_explained_variance_cum": float(np.sum(var_exp)),
        },
        tags=["baseline-gaur", "single-run"],
    )
    if run is not None:
        log_payload = {"pca/explained_variance_cum": float(np.sum(var_exp))}
        for row in results_summary:
            m_key = row["Metric"].lower()
            log_payload[f"{m_key}/smoothness_pcc"] = float(row["Smoothness (PCC)"])
            log_payload[f"{m_key}/evenness_va_var"] = float(row["Evenness V-A Var"])
            log_payload[f"{m_key}/evenness_audio_var"] = float(row["Evenness Audio Var"])
            log_payload[f"{m_key}/mean_va_step"] = float(row["Mean V-A Step"])
            log_payload[f"{m_key}/mean_audio_step"] = float(row["Mean Audio Step"])
        run.log(log_payload)
        log_dataframe_table(run, "tables/metrics_comparison_deam", summary_df)
        log_dataframe_table(run, "tables/selected_playlist", winning_df)
        log_image_file(run, "figures/baseline_deam_traversal_plot", plot_path)
        if args.upload_artifacts:
            log_file_artifact(
                run,
                name="baseline-single-run-results",
                artifact_type="evaluation",
                paths=[summary_path, winning_path, plot_path],
                metadata={
                    "features_csv_sha256": features_sha256,
                    "feature_source": df_raw.attrs.get("feature_source", "synthetic_full"),
                },
            )
        finish_wandb_run(run)

    print("\n[V] DEAM Baseline experiment execution completed successfully!")
    print("=" * 75)


if __name__ == '__main__':
    main()
