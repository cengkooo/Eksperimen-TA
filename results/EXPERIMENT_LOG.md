# Experiment Log

Seluruh run eksperimen (hasil positif maupun negatif) dicatat di sini agar mudah dirujuk saat penulisan Bab IV dan *Code Walkthrough*.

## Experiment Runs

| Tanggal | Config / Skrip | Deskripsi | Metrik Utama | Catatan |
| :--- | :--- | :--- | :--- | :--- |
| 2026-11-19 | `code/run_baseline.py` (`src/configs/params_deam.json`) | Replikasi baseline Gaur (2023) single run `Q3->Q1` (`M=12`, `K=7`) | Cosine PCC `0.9781`, Euclidean PCC `0.9876`, Manhattan PCC `0.9762` | Rincian di `results/tables/metrics_comparison_deam.csv` |
| 2026-11-17 | `code/run_quadrant_batch.py` | Batch 6 rute kuadran DEAM (540 evaluasi) | Tersimpan per rute & metrik | Rincian di `results/tables/batch_quadrant_experiments_deam.csv` |
| 2026-11-20 | `code/analyze_intra_song.py` | Analisis dinamika intra-lagu DEAM 2 Hz (15s–45s) | Tersimpan di JSON statistik | Rincian di `results/tables/deam_intra_song_stats.json` |

## Negative Results

| Tanggal | Config / Skrip | Deskripsi | Yang Gagal | Penyebab | Pelajaran |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 2026-12-27 | `deam_loader.py` / `deam_extractor.py` | Audit integritas fitur DEAM di laptop `redmibook-cpu` | CSV fitur asli (`deam_extracted_features.csv`) belum tersedia di lokal/Drive | File di-ignore Git (`data/processed/`); kode punya fallback acak diam-diam | Harus ubah default ke `allow_synthetic=False` dan ekstrak ulang MP3 asli di mesin komputasi utama |
