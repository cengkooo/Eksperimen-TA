"""
analyze_intra_song_dynamics.py
---------------------------------
Skrip analisis empiris komputasional untuk membuktikan dan mengkuantifikasi
variasi emosi intra-lagu (intra-song emotional variance) pada dataset DEAM (1.802 klip lagu).
Menghasilkan metrik statistik keras untuk membuktikan urgensi pemodelan Dynamic Trajectory
dibandingkan representasi titik statis (static-point matching).
"""

import os
import json
import numpy as np
import pandas as pd

def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    exp_root = os.path.abspath(os.path.join(base_dir, ".."))
    deam_dir = os.path.join(exp_root, "src", "data", "raw", "DEAM", "DEAM_Annotations", "annotations", "annotations averaged per song", "dynamic (per second annotations)")
    
    v_path = os.path.join(deam_dir, "valence.csv")
    a_path = os.path.join(deam_dir, "arousal.csv")
    
    if not os.path.exists(v_path) or not os.path.exists(a_path):
        print(f"[ERROR] Berkas anotasi tidak ditemukan di {deam_dir}")
        return

    print("[*] Memuat anotasi dinamis DEAM 2 Hz (1.802 lagu)...")
    v_df = pd.read_csv(v_path)
    a_df = pd.read_csv(a_path)

    # Filter kolom waktu untuk klip 45 detik standar (15.000 ms s/d 45.000 ms, sampling 2 Hz = 500 ms)
    # Catatan: 15 detik pertama dibuang mengikuti rekomendasi Aljanaki et al. (2017) & Eerola (2026) karena persepsi adaptasi anotator
    time_cols = [f"sample_{t}ms" for t in range(15000, 45500, 500) if f"sample_{t}ms" in v_df.columns]
    
    v_mat = v_df[time_cols].values
    a_mat = a_df[time_cols].values

    # 1. Variansi & Rentang Intra-Lagu
    v_std = np.nanstd(v_mat, axis=1)
    a_std = np.nanstd(a_mat, axis=1)
    v_range = np.nanmax(v_mat, axis=1) - np.nanmin(v_mat, axis=1)
    a_range = np.nanmax(a_mat, axis=1) - np.nanmin(a_mat, axis=1)

    # 2. Vektor Pergeseran Titik Awal (15s) ke Titik Akhir (45s)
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
        return q

    q_start = get_quadrant(start_v, start_a)
    q_end = get_quadrant(end_v, end_a)
    quadrant_crossing = (q_start != q_end)

    results = {
        "dataset": "DEAM (MediaEval 2017)",
        "total_songs": int(len(v_df)),
        "analyzed_time_window": "15.0s - 45.0s (30 detik efektif, 60 timeframes)",
        "sampling_rate_hz": 2.0,
        "metrics": {
            "mean_intra_song_v_std": float(np.nanmean(v_std)),
            "max_intra_song_v_std": float(np.nanmax(v_std)),
            "mean_intra_song_a_std": float(np.nanmean(a_std)),
            "max_intra_song_a_std": float(np.nanmax(a_std)),
            "mean_intra_song_v_range": float(np.nanmean(v_range)),
            "max_intra_song_v_range": float(np.nanmax(v_range)),
            "mean_intra_song_a_range": float(np.nanmean(a_range)),
            "max_intra_song_a_range": float(np.nanmax(a_range)),
            "mean_euclidean_displacement": float(np.nanmean(euclidean_displacement)),
            "max_euclidean_displacement": float(np.nanmax(euclidean_displacement)),
            "quadrant_crossing_songs_count": int(np.sum(quadrant_crossing)),
            "quadrant_crossing_percentage": float(np.mean(quadrant_crossing) * 100.0)
        }
    }

    out_dir = os.path.join(exp_root, "results", "tables")
    os.makedirs(out_dir, exist_ok=True)
    out_json = os.path.join(out_dir, "deam_intra_song_stats.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4)

    print("\n" + "="*60)
    print(" [HASIL ANALISIS EMPIRIS DINAMIKA INTRA-LAGU DEAM] ")
    print("="*60)
    print(f"Total Lagu Dianalisis       : {results['total_songs']} lagu")
    print(f"Rata-rata Rentang V (Max-Min): {results['metrics']['mean_intra_song_v_range']:.4f} (Maks: {results['metrics']['max_intra_song_v_range']:.4f})")
    print(f"Rata-rata Rentang A (Max-Min): {results['metrics']['mean_intra_song_a_range']:.4f} (Maks: {results['metrics']['max_intra_song_a_range']:.4f})")
    print(f"Rata-rata Pergeseran Awal->Akhir: {results['metrics']['mean_euclidean_displacement']:.4f} (Maks: {results['metrics']['max_euclidean_displacement']:.4f})")
    print(f"Lagu Berpindah Kuadran      : {results['metrics']['quadrant_crossing_songs_count']} / {results['total_songs']} ({results['metrics']['quadrant_crossing_percentage']:.2f}%)")
    print(f"[✔] Statistik tersimpan di: {out_json}\n")

if __name__ == "__main__":
    main()
