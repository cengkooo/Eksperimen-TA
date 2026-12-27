# Entry Points (`code/`)

Skrip eksekusi utama eksperimen (memanggil modul inti di `../src/models/`):

- `run_baseline.py`: single run replikasi baseline Gaur & Donnelly (2023) pada DEAM.
- `run_quadrant_batch.py`: batch 6 rute kuadran (540 evaluasi).
- `smoke_test.py`: perbandingan cepat Baseline vs Ablation OFF vs Trajectory ON (`Q3 -> Q1`, `M=12`).
- `analyze_intra_song.py`: analisis statistik dinamika intra-lagu DEAM 2 Hz (15s–45s).
- `wandb_test.py`: skrip uji koneksi awal Weights & Biases (template lama).
