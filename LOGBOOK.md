# Logbook Eksperimen

Catatan kronologis aktivitas pengembangan kode, setup environment, dan eksperimen TA.

## Desember 2026

### 2026-12-28 (`Padat-1B`)
- Menutup celah fallback sintetis diam-diam di `deam_loader.py` (`allow_synthetic=False`, validasi skema, banner peringatan eksplisit) dan `deam_extractor.py` (hapus fallback acak, tambah `fail_fast=True`, ringkasan `[SUMMARY]`, `--deam-root`, dan dukungan CLI langsung maupun `-m`).
- Menggeneralisasi label GPU dinamis di `utils_cuda.py`, `stage2_selector.py`, `run_baseline.py`, dan `params_deam.json`, serta membuat CLI dan test suite fail-closed (`smoke_test.py`, `run_baseline.py`, `run_quadrant_batch.py`, `split_utils.py`, `test_baseline.py`).
- Menambahkan aturan `*.ipynb` / `*.ps1` di `.gitattributes` dan menjalankan `ruff check --fix` terarah pada 7 file `Padat-1B` (sisa 1 `BLE001` di `run_quadrant_batch.py:145`; total global 139 → 94 error). Commit kode: `860e05d`, `e82d84e`, `4a55f33`.
- Verifikasi CPU `redmibook-cpu`: `pytest` 10/10 lulus, `smoke_test.py` default berhenti dengan `FileNotFoundError`, `smoke_test.py --allow-synthetic` lulus khusus uji alur (bukan hasil Bab IV), dan `deam_extractor.py --limit 3` berhasil `3/3` (`all_finite=True`, file temporer dihapus).

### 2026-12-27
- Setup environment lokal `redmibook-cpu`: `uv 0.12.12`, `ffmpeg 9.1` (portabel), venv Python `3.11.15` di `C:\dev\venvs\ta-experiment` (99 paket), `.env`, `.env.example`, `.gitattributes`, dan `ENVIRONMENT.md`.
- Reorganisasi struktur folder `EXPERIMENT/` mengikuti pola `mctosima/ta_if_mct` (tanpa `thesis/` dan `references/`).
- Backup repo Git nested `baseline_gaur/.git` dan log `wandb/` lama ke `../arsip/`.

## November 2026

### 2026-11-27
- Penyusunan modul awal `proposed_trajectory` (`trajectory_extractor.py`, `trajectory_alignment.py`, `proposed_generator.py`, `trajectory_metrics.py`, dan `smoke_test.py`).

### 2026-11-19
- Pengujian awal replikasi baseline Gaur & Donnelly (2023) pada DEAM (1.802 lagu) dan pencatatan hasil awal ke `results/`.
