"""
analyze_intra_song_dynamics.py
---------------------------------
Skrip analisis empiris komputasional untuk membuktikan dan mengkuantifikasi
variasi emosi intra-lagu (intra-song emotional variance) pada dataset DEAM (1.802 klip lagu).
Menghasilkan metrik statistik keras untuk membuktikan urgensi pemodelan Dynamic Trajectory
dibandingkan representasi titik statis (static-point matching).
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

EXP_ROOT = Path(__file__).resolve().parents[1]
if str(EXP_ROOT) not in sys.path:
    sys.path.insert(0, str(EXP_ROOT))

try:
    from dotenv import load_dotenv

    load_dotenv(EXP_ROOT / ".env")
except ImportError:
    pass

from src.models.baseline_gaur.deam_loader import get_default_deam_path
from src.models.baseline_gaur.wandb_utils import (
    finish_wandb_run,
    init_wandb_run,
    log_file_artifact,
)


def main():
    parser = argparse.ArgumentParser(description="Analyze DEAM 2 Hz intra-song emotional dynamics.")
    parser.add_argument(
        "--deam-root",
        type=str,
        default=None,
        help="Path to DEAM root directory (fallback: DEAM_ROOT env var, then repo default)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output JSON path (default: results/tables/deam_intra_song_stats.json)",
    )
    parser.add_argument(
        "--wandb-mode",
        choices=["auto", "online", "offline", "disabled"],
        default="disabled",
        help="W&B logging mode (default: disabled)",
    )
    parser.add_argument("--wandb-group", type=str, default=None, help="Optional W&B run group")
    parser.add_argument("--wandb-run-name", type=str, default=None, help="Optional W&B run name")
    parser.add_argument("--upload-artifacts", action="store_true", help="Upload output JSON as W&B Artifact")
    args = parser.parse_args()

    deam_root = Path(args.deam_root) if args.deam_root else Path(get_default_deam_path())
    deam_dir = (
        deam_root
        / "DEAM_Annotations"
        / "annotations"
        / "annotations averaged per song"
        / "dynamic (per second annotations)"
    )

    v_path = deam_dir / "valence.csv"
    a_path = deam_dir / "arousal.csv"

    if not v_path.exists() or not a_path.exists():
        raise FileNotFoundError(
            f"Berkas anotasi dinamis DEAM tidak ditemukan di: {deam_dir}. "
            "Setel env DEAM_ROOT atau kirim --deam-root."
        )

    print(f"[*] Memuat anotasi dinamis DEAM 2 Hz dari: {deam_dir}")
    v_df = pd.read_csv(v_path)
    a_df = pd.read_csv(a_path)

    # Filter kolom waktu untuk klip 45 detik standar (15.000 ms s/d 44.500 ms, sampling 2 Hz = 500 ms -> tepat 60 frame)
    # Catatan:
    # - 15 detik pertama dibuang mengikuti rekomendasi Aljanaki et al. (2017) & Eerola (2026) karena adaptasi persepsi anotator.
    # - Kolom sample_45000ms dikecualikan karena bernilai NaN pada 1.744 / 1.802 lagu DEAM.
    time_cols = [f"sample_{t}ms" for t in range(15000, 45000, 500) if f"sample_{t}ms" in v_df.columns]
    if len(time_cols) != 60:
        raise ValueError(f"Expected 60 valid 2 Hz columns (15000ms-44500ms), found {len(time_cols)}.")

    v_mat = v_df[time_cols].to_numpy(dtype=np.float64)
    a_mat = a_df[time_cols].to_numpy(dtype=np.float64)

    if np.isnan(v_mat).any() or np.isnan(a_mat).any():
        v_nan = int(np.isnan(v_mat).sum())
        a_nan = int(np.isnan(a_mat).sum())
        raise ValueError(
            f"Unexpected NaN values in dynamic annotation window ({time_cols[0]}..{time_cols[-1]}): "
            f"valence_nan={v_nan}, arousal_nan={a_nan}."
        )

    # 1. Variansi & Rentang Intra-Lagu
    v_std = np.std(v_mat, axis=1)
    a_std = np.std(a_mat, axis=1)
    v_range = np.max(v_mat, axis=1) - np.min(v_mat, axis=1)
    a_range = np.max(a_mat, axis=1) - np.min(a_mat, axis=1)

    # 2. Vektor Pergeseran Titik Awal (15.0s) ke Titik Akhir (44.5s)
    start_v = v_mat[:, 0]
    start_a = a_mat[:, 0]
    end_v = v_mat[:, -1]
    end_a = a_mat[:, -1]
    euclidean_displacement = np.sqrt((end_v - start_v)**2 + (end_a - start_a)**2)

    # 3. Perpindahan Kuadran Emosi (Quadrant Crossing)
    def get_quadrant(v, a):
        q = np.zeros(len(v), dtype=int)
        q[(v >= 0) & (a >= 0)] = 1
        q[(v < 0) & (a >= 0)] = 2
        q[(v < 0) & (a < 0)] = 3
        q[(v >= 0) & (a < 0)] = 4
        if np.any(q == 0):
            raise ValueError("Invalid quadrant assignment (0) detected.")
        return q

    q_start = get_quadrant(start_v, start_a)
    q_end = get_quadrant(end_v, end_a)
    quadrant_crossing = (q_start != q_end)

    results = {
        "dataset": "DEAM (MediaEval 2017)",
        "total_songs": int(len(v_df)),
        "analyzed_time_window": "15.0s - 44.5s (30 detik efektif, 60 timeframes, 0 NaN)",
        "sampling_rate_hz": 2.0,
        "metrics": {
            "mean_intra_song_v_std": float(np.mean(v_std)),
            "max_intra_song_v_std": float(np.max(v_std)),
            "mean_intra_song_a_std": float(np.mean(a_std)),
            "max_intra_song_a_std": float(np.max(a_std)),
            "mean_intra_song_v_range": float(np.mean(v_range)),
            "max_intra_song_v_range": float(np.max(v_range)),
            "mean_intra_song_a_range": float(np.mean(a_range)),
            "max_intra_song_a_range": float(np.max(a_range)),
            "mean_euclidean_displacement": float(np.mean(euclidean_displacement)),
            "max_euclidean_displacement": float(np.max(euclidean_displacement)),
            "quadrant_crossing_songs_count": int(np.sum(quadrant_crossing)),
            "quadrant_crossing_percentage": float(np.mean(quadrant_crossing) * 100.0)
        }
    }

    out_json = (
        Path(args.output)
        if args.output
        else EXP_ROOT / "results" / "tables" / "deam_intra_song_stats.json"
    )
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=4)

    print("\n" + "=" * 60)
    print(" [HASIL ANALISIS EMPIRIS DINAMIKA INTRA-LAGU DEAM] ")
    print("=" * 60)
    print(f"Total Lagu Dianalisis       : {results['total_songs']} lagu")
    print(
        f"Rata-rata Rentang V (Max-Min): {results['metrics']['mean_intra_song_v_range']:.4f} "
        f"(Maks: {results['metrics']['max_intra_song_v_range']:.4f})"
    )
    print(
        f"Rata-rata Rentang A (Max-Min): {results['metrics']['mean_intra_song_a_range']:.4f} "
        f"(Maks: {results['metrics']['max_intra_song_a_range']:.4f})"
    )
    print(
        f"Rata-rata Pergeseran Awal->Akhir: {results['metrics']['mean_euclidean_displacement']:.4f} "
        f"(Maks: {results['metrics']['max_euclidean_displacement']:.4f})"
    )
    print(
        f"Lagu Berpindah Kuadran      : {results['metrics']['quadrant_crossing_songs_count']} / "
        f"{results['total_songs']} ({results['metrics']['quadrant_crossing_percentage']:.2f}%)"
    )
    print(f"[OK] Statistik tersimpan di: {out_json}\n")

    run, _ = init_wandb_run(
        job_type="intra-song-eda",
        mode=args.wandb_mode,
        group=args.wandb_group,
        run_name=args.wandb_run_name,
        config={
            "dataset": results["dataset"],
            "total_songs": results["total_songs"],
            "sampling_rate_hz": results["sampling_rate_hz"],
            "analyzed_time_window": results["analyzed_time_window"],
        },
        tags=["deam", "eda"],
    )
    if run is not None:
        run.log({f"deam_eda/{k}": v for k, v in results["metrics"].items()})
        if args.upload_artifacts:
            log_file_artifact(
                run,
                name="deam-intra-song-stats",
                artifact_type="analysis",
                paths=[out_json],
                metadata=results["metrics"],
            )
        finish_wandb_run(run)

if __name__ == "__main__":
    main()
