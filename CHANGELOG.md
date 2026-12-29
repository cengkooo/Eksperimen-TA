# Changelog

Seluruh perubahan penting pada kode dan struktur folder `EXPERIMENT/` dicatat di berkas ini.

## [Unreleased]

### Planned
- Eksekusi penuh `src/notebooks/colab_runner.ipynb` (DEAM 1.802 MP3) dan pembuatan notebook perbandingan DEAM vs metode usulan trajectory `2 Hz`.
- Menambahkan unit test `pytest` tambahan untuk `src/models/proposed_trajectory/`.
- Mengunggah atau mengeksekusi cabang irisan `DMDD ∩ MSD-224` di Google Colab jika ingin melengkapi log W&B cloud.

## [0.4.1] - 2026-12-29

### Added
- `code/plot_gaur_report.py` — menghasilkan 5 grafik 300 dpi berbahasa Indonesia proporsional halaman UNESCO (`gaur_dmdd_traversal_plot_v2.png`, `gaur_dmdd_quadrant_skew.png`, `gaur_evenness_cosine_vs_pnorms.png`, `gaur_msd224_k_tradeoff.png`, `gaur_12routes_heatmap.png`) langsung dari CSV/JSON lokal tanpa mengubah gambar asli `baseline_dmdd_traversal_plot.png`.
- Laporan akademik bedah hasil replikasi Gaur (2023) pada `Catatan-Memori/Catatan-Memori-Logs/05-Eksperimen/12-Bedah-Hasil-Replikasi-Gaur-2023.md` mencakup audit 9 run W&B cloud (`qe1ub2bn`, `t74l7g2t`, `k1824nxd`, `2k68s0wx`, `0ispu2jl`, dan penandaan run dummy `lfbhhn5f`).

### Changed
- Mengarsipkan salinan ber-output `src/notebooks/gaur_dmdd_replication.ipynb` (commit `5f271af`, 559.014 byte) ke `../arsip/colab_outputs_20261229/gaur_dmdd_replication_executed_5f271af.ipynb`, lalu membersihkan output notebook di repositori menggunakan `nbstripout`.

## [0.4.0] - 2026-12-29

### Added
- **Replikasi ketat 100% algoritma Shaurya Gaur (2023) & dataset DMDD:**
  - `src/models/baseline_gaur/dmdd_loader.py` — loader Deezer Mood Detection Dataset (`train.csv`/`validation.csv`/`test.csv` dari `deezer.zip` atau folder/GitHub raw), validasi skema ketat, penyimpanan `valence_raw`/`arousal_raw`, penskalaan linear `[-1, 1]` sesuai Fig. 4, statistik Tabel 2 & Tabel 3 Gaur, serta dukungan `mood_only=True` dan `--features-csv` eksternal.
  - `src/models/baseline_gaur/msd_extractor.py` — ekstraktor `78` fitur MSD Gaur §5.2.2 (8 fitur global + 10 agregasi loudness segmen + 60 agregasi timbre 12 MFCC segmen) dari arsip `.tar.gz` (termasuk `millionsongsubset.zip`), `.zip`, maupun folder `.h5`.
  - `code/analyze_dmdd.py` — analisis distribusi DMDD terhadap Tabel 2 & Tabel 3 tesis Gaur + logging W&B/Artifact.
  - `src/notebooks/gaur_dmdd_replication.ipynb` — notebook launcher khusus replikasi standalone Gaur (9 sel idempotent, mengambil `deezer.zip` dari Google Drive mount dengan fallback raw GitHub, terpisah dari notebook perbandingan DEAM).
- Penambahan extra opsional `msd = ["h5py>=3.10.0"]` di `pyproject.toml` (terpasang `h5py 3.16.0` di `ta-experiment`).
- Unit test `test_15` sampai `test_19` di `src/tests/test_baseline.py` (`unique_coords`, `gaur_vector` + shifted Weighted Jaccard + `random`, `KBinsDiscretizer` leak-free + `pca_order`, `calculate_audio_smoothness_pcc`, dan `dmdd_loader`).

### Changed
- **Penyelarasan algoritma ketat Gaur (2023):**
  - `src/models/baseline_gaur/stage1_knn.py` — default `mode="unique_coords"` (mengambil `K` titik V-A unik terdekat, memfilter `visited_coords` dan seluruh titik koordinat tujuan, mengembalikan semua `track_id` pada `K` titik tersebut); tetap mempertahankan `mode="tracks"`.
  - `src/models/baseline_gaur/stage2_selector.py` — default `stage2_mode="gaur_vector"` (`cand_audio - ref_audio` vs `(dest_audio - ref_audio) / remaining_steps` sesuai Gaur §7.2 Fig. 13), tambah metrik `jaccard` (Weighted Jaccard Pers. 3 dengan pergeseran non-negatif) dan `random` (baseline §9.1), default metrik `euclidean`, dan hapus klaim keliru `Cosine -> Baseline Winner`.
  - `src/models/baseline_gaur/playlist_generator.py` — teruskan `stage1_mode`, `stage2_mode`, `visited_coords`, `target_audio_step`, dan `random_state`.
  - `src/models/baseline_gaur/preprocessing.py` — tambah `outlier_mode="kbins"|"iqr_clip"` (`KBinsDiscretizer(20)` untuk fitur `> 5.5× IQR` dari median sesuai Gaur §6.2, disimpan per kolom agar bebas data leakage) dan `pca_order="after"|"before"` serta `use_pca`; V-A dibiarkan linear di `[-1, 1]` tanpa PowerTransform/KBins.
  - `src/models/baseline_gaur/metrics.py` — tambah `calculate_audio_smoothness_pcc()` (rata-rata `|PCC|` seluruh pasangan fitur audio sesuai Gaur §8.2.1) dan catatan typo cetak Pers. (7) (`sqrt(N)` vs `sqrt(D)`).
  - `code/run_baseline.py`, `code/run_quadrant_batch.py`, `code/run_trivial_baselines.py`, dan `src/configs/params_deam.json` — tambah `--dataset {deam,dmdd}`, `--dmdd-path`, `--dmdd-mood-only`, `--bidirectional` (**12 rute dua arah** Tabel 18 Gaur), `--preset {standard,gaur-full}`, `--sampling-mode gaur_100pts`, `random_stage1_neighbor`, Wilcoxon seluruh pasangan metrik, dan perbaiki penamaan file Wilcoxon agar output kustom (`_msd224`) tidak menimpa `batch_wilcoxon_metrics_dmdd.csv`.

## [0.3.0] - 2026-12-29

### Added
- `src/models/baseline_gaur/wandb_utils.py` — helper W&B terpadu (`resolve_wandb_mode`, `compute_sha256`, `init_wandb_run`, `log_dataframe_table`, `log_image_file`, `log_file_artifact`).
- `pyproject.toml` di root `Eksperimen/` (menyatukan 20 dependensi inti, extra `cpu`/`cuda` `cu128`/`dev`, `[tool.pytest.ini_options]`, `[tool.ruff]`) dan `.pre-commit-config.yaml` (`nbstripout` + `ruff`).

### Fixed
- Integrasi penuh W&B + Artifacts pada `analyze_intra_song.py`, `deam_extractor.py`, `run_baseline.py`, `run_quadrant_batch.py`, `run_trivial_baselines.py`, dan `wandb_test.py`.
- `code/analyze_intra_song.py` kini membaca `DEAM_ROOT` / `--deam-root` dan melempar `FileNotFoundError` (exit code `1`) alih-alih gagal diam-diam dengan exit code `0`.
- `src/models/baseline_gaur/deam_extractor.py` mendukung ekstraksi paralel per *chunk* via `joblib.Parallel`, checkpoint atomik `.partial.csv`, resume otomatis, dan `--write-sha256`.
- `code/run_baseline.py` menghapus hardcode `"Stage 2: Cosine"` saat menyimpan playlist utama.
- `src/models/proposed_trajectory/proposed_generator.py` memperbaiki bug *off-by-one* Pers. 5 (`current_step=current_step - 1`).
- `src/notebooks/colab_runner.ipynb` dirombak menjadi 10 sel idempotent fail-fast (`run_cmd()` berbasis `subprocess.Popen`, path asli `DEAM.zip` tanpa subfolder `DEAM/`, `gdown` v5 tanpa `--id`, 1 sel W&B terpadu tanpa duplikat `getpass`).
- Pembaruan `ENVIRONMENT.md`, `src/notebooks/README.md`, dan `../scripts/backup_sync_gdrive.ps1`.

## [0.2.1] - 2026-12-28

### Fixed
- **Pengamanan integritas data (`Padat-1B`, commit `860e05d`, `e82d84e`):**
  - Default `allow_synthetic=False` di `deam_loader.py`, penghapusan fallback angka acak di `deam_extractor.py`, fail-closed CLI di `smoke_test.py`/`run_baseline.py`/`run_quadrant_batch.py`, label GPU dinamis di `utils_cuda.py`, serta `test_09` dan `test_10`.

## [0.2.0] - 2026-12-27

### Changed
- Reorganisasi penuh `EXPERIMENT/` mengikuti konvensi `mctosima/ta_if_mct` (`code/`, `src/`, `results/`, `docs/`), backup `.git` dan `wandb/` lama ke `../arsip/`, dan setup environment `redmibook-cpu` (`uv 0.12.12`, `ffmpeg 9.1`, Python `3.11.15`).

## [0.1.0] - 2026-11-19

### Added
- Replikasi awal baseline Gaur & Donnelly (2023) pada dataset DEAM (`baseline_gaur`), modul awal `proposed_trajectory`, dan hasil baseline awal.
