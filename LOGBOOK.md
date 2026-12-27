# Logbook Eksperimen

Catatan kronologis aktivitas pengembangan kode, setup environment, dan eksperimen TA.

## Desember 2026

### 2026-12-27
- Setup environment lokal `redmibook-cpu`: `uv 0.12.12`, `ffmpeg 9.1` (portabel), venv Python `3.11.15` di `C:\dev\venvs\ta-experiment` (99 paket), `.env`, `.env.example`, `.gitattributes`, dan `ENVIRONMENT.md`.
- Reorganisasi struktur folder `EXPERIMENT/` mengikuti pola `mctosima/ta_if_mct` (tanpa `thesis/` dan `references/`).
- Backup repo Git nested `baseline_gaur/.git` dan log `wandb/` lama ke `../arsip/`.

## November 2026

### 2026-11-27
- Penyusunan modul awal `proposed_trajectory` (`trajectory_extractor.py`, `trajectory_alignment.py`, `proposed_generator.py`, `trajectory_metrics.py`, dan `smoke_test.py`).

### 2026-11-19
- Pengujian awal replikasi baseline Gaur & Donnelly (2023) pada DEAM (1.802 lagu) dan pencatatan hasil awal ke `results/`.
