"""
Smoke Test: Baseline Gaur (2023) vs Proposed Dynamic Trajectory Alignment on DEAM.
Tests Q3 (Sad) -> Q1 (Happy) transition with M=12 songs.

Pass `--allow-synthetic` only for pipeline dry-runs when real extracted audio
features (`src/data/processed/deam_extracted_features.csv`) are not yet available.
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

EXP_ROOT = Path(__file__).resolve().parents[1]
if str(EXP_ROOT) not in sys.path:
    sys.path.insert(0, str(EXP_ROOT))

try:
    from dotenv import load_dotenv

    load_dotenv(EXP_ROOT / ".env")
except ImportError:
    pass

from src.models.baseline_gaur.dataset import SongDatasetClass
from src.models.baseline_gaur.deam_loader import (
    get_default_deam_path,
    load_deam_dynamic_annotations,
    load_or_generate_deam_dataset,
)
from src.models.baseline_gaur.metrics import evaluate_playlist
from src.models.baseline_gaur.playlist_generator import TwoStagePlaylistGenerator
from src.models.baseline_gaur.preprocessing import GaurPreprocessor
from src.models.baseline_gaur.utils_cuda import get_runtime_metadata
from src.models.proposed_trajectory.proposed_generator import (
    TrajectoryAlignedPlaylistGenerator,
)
from src.models.proposed_trajectory.trajectory_extractor import (
    extract_deam_trajectories,
)
from src.models.proposed_trajectory.trajectory_metrics import (
    calculate_boundary_jump_metrics,
)


def attach_boundary_coords(playlist_df: pd.DataFrame, trajectories: dict) -> pd.DataFrame:
    """Attaches intro/outro V-A coordinates to baseline playlist DataFrame for fair BJC evaluation."""
    df = playlist_df.copy()
    df["intro_v"] = [trajectories[tid]["intro_va"][0] for tid in df["track_id"]]
    df["intro_a"] = [trajectories[tid]["intro_va"][1] for tid in df["track_id"]]
    df["outro_v"] = [trajectories[tid]["outro_va"][0] for tid in df["track_id"]]
    df["outro_a"] = [trajectories[tid]["outro_va"][1] for tid in df["track_id"]]
    return df


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Smoke test comparing Baseline Gaur (2023) vs Proposed Trajectory Alignment on DEAM."
    )
    parser.add_argument("--deam-root", type=str, default=None, help="Override DEAM root directory")
    parser.add_argument(
        "--features-csv",
        type=str,
        default=None,
        help="Optional path to pre-extracted DEAM acoustic features CSV",
    )
    parser.add_argument(
        "--allow-synthetic",
        action="store_true",
        help="Allow simulated acoustic features strictly for pipeline dry-runs (NOT for thesis tables)",
    )
    args = parser.parse_args()

    meta = get_runtime_metadata()
    print(
        f"[*] Runtime: env={meta['env_name']} | device={meta['device_type']} "
        f"| gpu={meta['gpu_name']} | python={meta['python_version']} | git={meta['git_commit_sha']}"
    )

    deam_root = args.deam_root or get_default_deam_path()
    print(f"[*] Loading DEAM static & dynamic (2 Hz) annotations from: {deam_root}")
    df_raw, audio_cols = load_or_generate_deam_dataset(
        deam_root=deam_root,
        features_csv_path=args.features_csv,
        random_state=42,
        allow_synthetic=args.allow_synthetic,
    )
    is_synthetic = bool(df_raw.attrs.get("is_synthetic_audio", False))
    if is_synthetic:
        print("[MODE: UJI ALUR SINTETIS — BUKAN HASIL EKSPERIMEN DEAM ASLI]")
    audio_label = "SYNTHETIC AUDIO DRY-RUN" if is_synthetic else "REAL DEAM AUDIO FEATURES"

    df_val_dyn, df_aro_dyn = load_deam_dynamic_annotations(deam_root=deam_root)
    trajectories = extract_deam_trajectories(df_val_dyn, df_aro_dyn)
    print(
        f"[+] Loaded {len(df_raw)} static tracks ({audio_label}) "
        f"and {len(trajectories)} dynamic trajectories."
    )

    preprocessor = GaurPreprocessor(n_pca_components=12, iqr_multiplier=5.5, n_bins=20)
    df_clean, pca_cols = preprocessor.fit_transform(df_raw, audio_feature_cols=audio_cols)
    dataset = SongDatasetClass(df=df_clean, audio_feature_cols=pca_cols)

    song_start = dataset.get_song_in_quadrant(quadrant=3, seed=101)
    song_dest = dataset.get_song_in_quadrant(quadrant=1, seed=202)
    print(f"[*] Route Q3->Q1: {song_start['track_id']} -> {song_dest['track_id']}")

    baseline_gen = TwoStagePlaylistGenerator(dataset=dataset, k_neighbors=7, metric="cosine")
    pl_base = baseline_gen.generate_playlist(song_start["track_id"], song_dest["track_id"], playlist_length=12)
    pl_base = attach_boundary_coords(pl_base, trajectories)

    ablation_gen = TrajectoryAlignedPlaylistGenerator(
        dataset=dataset, trajectories=trajectories, k_neighbors=20, trajectory_filter=False
    )
    pl_ablation = ablation_gen.generate_playlist(song_start["track_id"], song_dest["track_id"], playlist_length=12)

    proposed_gen = TrajectoryAlignedPlaylistGenerator(
        dataset=dataset, trajectories=trajectories, k_neighbors=20, trajectory_filter=True
    )
    pl_prop = proposed_gen.generate_playlist(song_start["track_id"], song_dest["track_id"], playlist_length=12)

    rows = []
    for name, pl_df in [
        ("Baseline Gaur (K=7)", pl_base),
        ("Proposed Ablation OFF (K=20)", pl_ablation),
        ("Proposed Trajectory ON (K=20)", pl_prop),
    ]:
        base_m = evaluate_playlist(pl_df, audio_feature_cols=pca_cols)
        bjc_m = calculate_boundary_jump_metrics(pl_df)
        rows.append({
            "Model": name,
            "Smoothness (PCC)": round(base_m["smoothness_va_pcc"], 4),
            "Evenness VA Var": round(base_m["evenness_va_var"], 6),
            "CBJC": round(bjc_m["cbjc"], 4),
            "Mean BJC": round(bjc_m["mean_bjc"], 4),
            "Max BJC": round(bjc_m["max_bjc"], 4),
        })

    summary = pd.DataFrame(rows)
    print(f"\n=== SMOKE TEST ({audio_label}): Q3 (Sad) -> Q1 (Happy), M=12 ===")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
