# Experiment Log

Seluruh run eksperimen (hasil positif maupun negatif) dicatat di sini agar mudah dirujuk saat penulisan Bab IV dan *Code Walkthrough*.

## Experiment Runs

| Tanggal | Config / Skrip | Deskripsi | Metrik Utama | Catatan |
| :--- | :--- | :--- | :--- | :--- |
| 2026-11-19 | `code/run_baseline.py` (`src/configs/params_deam.json`) | Replikasi baseline Gaur (2023) single run `Q3->Q1` (`M=12`, `K=7`) | Cosine PCC `0.9781`, Euclidean PCC `0.9876`, Manhattan PCC `0.9762` | Rincian di `results/tables/metrics_comparison_deam.csv` |
| 2026-11-17 | `code/run_quadrant_batch.py` | Batch 6 rute kuadran DEAM (540 evaluasi) | Tersimpan per rute & metrik | Rincian di `results/tables/batch_quadrant_experiments_deam.csv` |
| 2026-11-20 | `code/analyze_intra_song.py` | Analisis dinamika intra-lagu DEAM 2 Hz (15s–45s) | Tersimpan di JSON statistik | Rincian di `results/tables/deam_intra_song_stats.json` |
| 2026-12-28 | `code/smoke_test.py --allow-synthetic` (`git=4a55f33`) | Uji alur CPU end-to-end (`Q3->Q1`, `M=12`) di `redmibook-cpu` | **Tidak dicatat sebagai hasil Bab IV** (fitur audio sintetis) | Hanya verifikasi alur teknis; banner `[MODE: UJI ALUR SINTETIS]` aktif dan data asli belum diekstrak |
| 2026-12-28 | `deam_extractor.py --limit 3` (`git=4a55f33`) | Uji codec `ffmpeg 9.1` + `librosa` pada 3 MP3 DEAM asli (`song_id`: `2, 3, 4`) | `3/3` berhasil, `16` kolom, `all_finite=True` | Output sementara di `$env:TEMP\deam_3_check.csv` sudah dihapus; ekstraksi penuh 1.802 MP3 ditunda ke `pc-5060ti`/Colab |

## Negative Results

| Tanggal | Config / Skrip | Deskripsi | Yang Gagal | Penyebab | Pelajaran |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 2026-12-27 | `deam_loader.py` / `deam_extractor.py` | Audit integritas fitur DEAM di laptop `redmibook-cpu` | CSV fitur asli (`deam_extracted_features.csv`) belum tersedia di lokal/Drive | File di-ignore Git (`data/processed/`); kode punya fallback acak diam-diam | Harus ubah default ke `allow_synthetic=False` dan ekstrak ulang MP3 asli di mesin komputasi utama (**guardrail ditutup 2026-12-28 / `Padat-1B`**; `smoke_test.py` default kini fail-closed `FileNotFoundError`, `pytest` 10/10 lulus) |
