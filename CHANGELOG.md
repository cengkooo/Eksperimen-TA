# Changelog

Seluruh perubahan penting pada kode dan struktur folder `EXPERIMENT/` dicatat di berkas ini.

## [Unreleased]

### Planned
- Menambahkan `allow_synthetic=False` pada `src/models/baseline_gaur/deam_loader.py` dan menghapus fallback acak diam-diam di `deam_extractor.py`.
- Ekstraksi penuh 1.802 berkas MP3 DEAM ke `src/data/processed/deam_extracted_features.csv` (atau `.parquet`).
- Menambahkan unit test `pytest` untuk `src/models/proposed_trajectory/`.
- Menyiapkan `src/notebooks/colab_runner.ipynb`.

## [0.2.0] - 2026-12-27

### Changed
- Reorganisasi penuh `EXPERIMENT/` mengikuti konvensi `mctosima/ta_if_mct` (tanpa `thesis/` dan `references/`):
  - Entry point disatukan di `code/`.
  - Modul inti, konfigurasi, dataset, manifest split, dan unit test disatukan di `src/`.
  - Output dipisahkan ke `results/figures/`, `results/tables/`, `results/playlists/`, dan `results/EXPERIMENT_LOG.md`.
  - Catatan kerja dan dokumen lama dirapikan ke `docs/` dan `docs/archive/`.
- Backup `.git` dan `wandb/` lama dari `baseline_gaur` dipindahkan ke `../arsip/`.
- Setup environment `redmibook-cpu` (`uv 0.12.12`, `ffmpeg 9.1`, venv Python `3.11.15` di `C:\dev\venvs\ta-experiment`) dan dokumentasi `ENVIRONMENT.md`.

## [0.1.0] - 2026-11-19

### Added
- Replikasi awal baseline Gaur & Donnelly (2023) pada dataset DEAM (`baseline_gaur`).
- Modul awal `proposed_trajectory` dan `smoke_test.py`.
- Hasil baseline awal (single run & batch quadrant 540 evaluasi) serta statistik dinamika intra-lagu DEAM (`deam_intra_song_stats.json`).
