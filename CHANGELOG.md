# Changelog

Seluruh perubahan penting pada kode dan struktur folder `EXPERIMENT/` dicatat di berkas ini.

## [Unreleased]

### Planned
- Ekstraksi penuh 1.802 berkas MP3 DEAM ke `src/data/processed/deam_extracted_features.csv` (atau `.parquet`).
- Menambahkan unit test `pytest` untuk `src/models/proposed_trajectory/`.
- Menyiapkan `src/notebooks/colab_runner.ipynb`.

## [0.2.1] - 2026-12-28

### Fixed
- **Pengamanan integritas data (`Padat-1B`, commit `860e05d`, `e82d84e`):**
  - Menambahkan default `allow_synthetic=False` pada `load_or_generate_deam_dataset(...)` di `src/models/baseline_gaur/deam_loader.py` sehingga ketiadaan CSV fitur melempar `FileNotFoundError`, dilengkapi validasi skema/finiteness, peringatan eksplisit `[WARNING: SYNTHETIC FEATURES - BUKAN DATA DEAM ASLI]`, penanda `df.attrs["feature_source"]` serta `is_synthetic_audio`, dan pembacaan env `DEAM_ROOT`.
  - Menghapus fallback angka acak di `src/models/baseline_gaur/deam_extractor.py`; menambahkan `fail_fast=True` (konsisten untuk gagal ekstrak maupun nama file non-integer), ringkasan `[SUMMARY]`, laporan `<stem>_errors.json` / `<stem>.partial.csv`, argumen `--deam-root`, dan dukungan eksekusi langsung maupun `python -m`.
  - Menjadikan entry point CLI (`code/smoke_test.py`, `code/run_baseline.py`, `code/run_quadrant_batch.py`) fail-closed secara default dengan flag `--allow-synthetic` eksplisit, menambahkan banner sintetis di `smoke_test.py`, mengganti `except ... pass` di `run_quadrant_batch.py` dengan log `[WARN]`, mengalihkan `split_utils.py` `__main__` ke `load_deam_static_annotations()`, dan menambah uji `test_09` serta `test_10` di `src/tests/test_baseline.py`.

### Changed
- **Label hardware dinamis & kerapian repo (commit `860e05d`, `e82d84e`, `4a55f33`):**
  - Menghapus label hardcoded `RTX 3070 Ti` di `utils_cuda.py`, `stage2_selector.py`, dan `code/run_baseline.py`; menambahkan `get_runtime_metadata()` dan log VRAM dinamis (`[CPU]` saat tanpa CUDA); mengubah `src/configs/params_deam.json` ke `"auto"`.
  - Menambahkan aturan `*.ipynb text eol=lf` dan `*.ps1 text eol=crlf` di `.gitattributes`, serta menjalankan `ruff check --fix` terarah pada 7 file `Padat-1B` (temuan global turun dari 139 menjadi 94 error).
  - Verifikasi CPU `redmibook-cpu`: `pytest` 10/10 lulus, `smoke_test.py` default fail-closed (`FileNotFoundError`), `smoke_test.py --allow-synthetic` lulus sebagai uji alur (bukan data Bab IV), dan `deam_extractor.py --limit 3` lulus `3/3` tanpa error codec.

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
