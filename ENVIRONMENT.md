# ENVIRONMENT.md: Dokumentasi Environment dan Tech Stack `EXPERIMENT/`

Dokumen ini menjelaskan spesifikasi **environment** dan **tech stack** yang digunakan pada eksperimen Tugas Akhir (`baseline_gaur` dibandingkan `proposed_trajectory` pada dataset DEAM 1.802 klip audio dengan anotasi dinamis 2 Hz).

- **Pembaruan terakhir:** 27 Desember 2026
- **Mesin yang diverifikasi langsung:** `redmibook-cpu` (`LAPTOP-7PGINF7R`, TIMI RedmiBook 15)
- **Acuan perencanaan lintas mesin:** [PLAN-ENVIRONMENT.md](PLAN-ENVIRONMENT.md)

---

## 1. Ringkasan Kesiapan Environment

| Profil (`ENV_NAME`) | Perangkat | Status Verifikasi | Peran Utama |
| :--- | :--- | :--- | :--- |
| **`redmibook-cpu`** | Laptop RedmiBook 15 (i3-1115G4, CPU) | **Terpasang & terverifikasi** (tanpa `torch` CPU) | Penulisan kode di VS Code, lint `ruff`, uji unit `pytest`, dan dry-run CPU ringan |
| **`asus-3070ti`** | Laptop Asus RTX 3070 Ti | **Terencana** (belum diverifikasi di mesin ini) | Eksekusi lokal saat mobile, uji batch menengah, dan verifikasi CUDA (`cu128`) |
| **`pc-5060ti`** | PC RTX 5060 Ti | **Terencana** (belum diverifikasi di mesin ini) | Mesin komputasi utama untuk ekstraksi paralel 1.802 MP3 dan tabel perbandingan final Bab IV |
| **`colab`** | Google Colab Web (T4 GPU High-RAM / CPU High-RAM) | **Siap pakai (`colab_runner.ipynb`, 10 sel idempotent)** | Runtime cloud via browser Colab Web (ekstensi VS Code `google.colab-0.9.7` rawan `ECONNRESET` dan tidak mendukung `userdata.get`) |

### Spesifikasi aktual mesin aktif (`redmibook-cpu`)

| Komponen | Nilai terverifikasi |
| :--- | :--- |
| **Hostname** | `LAPTOP-7PGINF7R` |
| **Pabrikan / Model** | TIMI / RedmiBook 15 |
| **CPU** | 11th Gen Intel(R) Core(TM) i3-1115G4 @ 3,00 GHz (2 core / 4 thread) |
| **RAM** | 7,8 GB |
| **GPU** | Tanpa GPU NVIDIA (`nvidia-smi` tidak tersedia) |
| **Sistem Operasi** | Microsoft Windows 10 Home Single Language (`10.0.19045`) |
| **Shell bawaan** | Windows PowerShell 5.1 *(PowerShell 7 belum dipasang)* |

> **Catatan konsistensi Bab IV:** Perbedaan generasi GPU dan versi CUDA dapat memicu selisih numerik kecil meskipun seed dikunci. Seluruh tabel perbandingan final Bab IV disarankan dijalankan pada satu mesin rujukan yang sama (`pc-5060ti`) dengan driver terbaru dan PyTorch `cu128` atau lebih baru (arsitektur Blackwell pada RTX 5060 Ti tidak cocok dengan build CUDA di bawah `cu128`).

---

## 2. Alur Kerja Lintas Environment

```mermaid
flowchart LR
    A["redmibook-cpu (VS Code + uv)"] -->|git push| B["GitHub (kode & config YAML)"]
    B -->|git pull| C["pc-5060ti / asus-3070ti (CUDA cu128)"]
    B -->|git pull| D["Google Colab GPU (colab_runner.ipynb)"]
    E["Google Drive (DEAM.zip / 04_DATASET_DAN_FITUR)"] --> C
    E --> D
    C -->|log metrik & metadata| F["Weights & Biases"]
    D -->|log metrik & metadata| F
    C -->|plot & CSV final| G["Google Drive (03_EKSPERIMEN_DAN_METRIK)"]
```

- **Kode dan konfigurasi** berpindah lewat **GitHub** (hindari menyinkronkan folder `.git` lintas OS via Google Drive).
- **Dataset statis (`DEAM.zip`, ~1,3 GB) dan hasil akhir** disimpan terpusat di **Google Drive** (`G:\My Drive\Tugas Akhir\`).
- **Virtualenv** selalu terpisah di SSD lokal masing-masing mesin dan tidak pernah masuk ke Git atau Drive.

---

## 3. Alat Pengembangan & Runtime Sistem (`redmibook-cpu`)

| Alat | Versi terverifikasi | Lokasi / Catatan | Peran dalam eksperimen |
| :--- | :--- | :--- | :--- |
| **Git** | `2.48.1.windows.1` | `D:\Git\cmd\git.exe` | Kontrol versi, snapshot eksperimen, dan kesiapan Open Data pasca-sidang |
| **`uv`** | `0.12.12` | `C:\Users\kadarisman\.local\bin\uv.exe` *(sudah di User `PATH`)* | Manajer virtualenv dan instalasi paket Python cepat |
| **Python (venv TA)** | `CPython 3.11.15` | `C:\dev\venvs\ta-experiment\Scripts\python.exe` | Runtime stabil untuk `librosa`, `numba`, dan seluruh stack ilmiah |
| **`ffmpeg`** | `9.1-essentials_build` | `C:\Users\kadarisman\AppData\Local\Programs\ffmpeg\ffmpeg-9.1-essentials_build\bin` *(portabel tanpa admin, sudah di User `PATH`)* | Decode stabil 1.802 berkas MP3 DEAM saat dipanggil `librosa.load()` |
| **VS Code** | Terpasang | `D:\Microsoft VS Code\bin\code.cmd` | Editor utama `.py`, `.ipynb`, config, dan review diff Git |
| **Extension VS Code** | Terpasang | `ms-python.python`, `ms-python.vscode-pylance`, `ms-toolsai.jupyter`, `google.colab`, `charliermarsh.ruff` | IntelliSense, type checking, notebook, kernel Colab jarak jauh, dan linting otomatis |
| **Warp** | Terpasang | `%LOCALAPPDATA%\Programs\Warp\warp.exe` | Terminal utama untuk perintah `uv`, `git`, `ruff`, `pytest` |
| **Google Drive for Desktop** | Terpasang | `G:\My Drive\Tugas Akhir\` | Penyimpanan dataset terpusat dan arsip artefak eksperimen |
| **Chocolatey** | `2.4.2` | `C:\ProgramData\chocolatey\bin\choco.exe` | Manajer paket sistem Windows *(memerlukan shell Administrator)* |
| **PowerShell 7 (`pwsh`)** | Belum dipasang | Opsional | Alternatif shell modern di Warp (saat ini memakai PowerShell 5.1) |

> **Catatan Python sistem:** Selain Python `3.11.15` milik `uv`, laptop ini memiliki Python `3.15` di `C:\Python315\python.exe`. Selalu gunakan interpreter venv **`C:\dev\venvs\ta-experiment\Scripts\python.exe`** untuk pekerjaan eksperimen agar dependensi tidak tercampur.

---

## 4. Tech Stack Python (Venv `C:\dev\venvs\ta-experiment`)

Total terpasang **99 paket** (termasuk dependensi transitif). Tabel berikut merangkum **27 paket inti dan penunjang** yang relevan untuk eksperimen, evaluasi statistik, dan visualisasi laporan.

### A. Numerik, Machine Learning, dan Pemrosesan Data

| Paket | Versi terpasang | Status | Fungsi spesifik dalam eksperimen |
| :--- | :--- | :--- | :--- |
| **`numpy`** | `2.4.6` | Terpasang | Operasi vektor/matriks koordinat Valence-Arousal, interpolasi waypoint, dan kalkulasi metrik |
| **`pandas`** | `3.1.2` | Terpasang | Pemuatan CSV anotasi statis/dinamis DEAM, penggabungan fitur, dan penyimpanan tabel hasil playlist |
| **`scipy`** | `1.17.1` | Terpasang | `cKDTree` untuk pencarian tetangga terdekat spasial V-A, korelasi Pearson/Spearman, dan uji Wilcoxon |
| **`scikit-learn`** | `1.9.1` | Terpasang | Preprocessing baseline Gaur (transformasi Yeo-Johnson, `PCA` 12 komponen, scaling) |
| **`statsmodels`** | `0.15.0` | Terpasang | Pemodelan dan pemeriksaan statistik pendukung evaluasi |
| **`joblib`** | `1.6.0` | Terpasang | Eksekusi paralel ekstraksi fitur audio dan caching objek Python |
| **`pyarrow`** | `27.0.0` | Terpasang | Backend baca/tulis format `.parquet` untuk cache fitur dan trajectory 2 Hz yang cepat dan ringkas |
| **`tqdm`** | `4.70.2` | Terpasang | Indikator progres batch ekstraksi audio dan evaluasi 540 run |

### B. Pemrosesan Audio dan Ekstraksi Fitur Akustik

| Paket | Versi terpasang | Status | Fungsi spesifik dalam eksperimen |
| :--- | :--- | :--- | :--- |
| **`librosa`** | `0.11.0` | Terpasang | Ekstraksi 15 fitur akustik (MFCC, spectral centroid/rolloff/flatness, ZCR, RMS, tempo, chroma) |
| **`soundfile`** | `0.14.0` | Terpasang | Backend baca/tulis berkas audio berkecepatan tinggi |
| **`audioread`** | `3.1.0` | Terpasang | Fallback decoding audio MP3 via `ffmpeg` untuk `librosa` |
| **`soxr`** | `1.2.0` | Terpasang | Resampling sinyal audio presisi tinggi saat pemuatan 22.050 Hz |
| **`numba`** | `0.68.1` | Terpasang | Akselerasi kompilasi JIT untuk fungsi pemrosesan sinyal di `librosa` |
| **`llvmlite`** | `0.50.0` | Terpasang | Backend compiler LLVM untuk `numba` |

### C. Evaluasi Statistik dan Visualisasi Standar UNESCO

| Paket | Versi terpasang | Status | Fungsi spesifik dalam eksperimen |
| :--- | :--- | :--- | :--- |
| **`pingouin`** | `0.7.0` | Terpasang | Uji signifikansi (Wilcoxon/paired t-test), *effect size*, dan koreksi *multiple testing* (Baseline vs Ablation OFF vs Proposed ON) |
| **`matplotlib`** | `3.11.2` | Terpasang | Pembuatan kurva traversal playlist, plot sensitivitas, dan ekspor minimal 300 dpi sesuai ukuran kertas UNESCO (`15,5 x 23 cm`) |
| **`seaborn`** | `0.13.2` | Terpasang | Visualisasi distribusi statistik (boxplot BJC per rute kuadran dan heatmap bobot) |

### D. Experiment Tracking dan Logging Terminal

| Paket | Versi terpasang | Status | Fungsi spesifik dalam eksperimen |
| :--- | :--- | :--- | :--- |
| **`wandb`** | `0.32.0` | Terpasang *(butuh `WANDB_API_KEY`)* | Pencatatan run, metrik (`Smoothness`, `Evenness`, `CBJC`, `Mean BJC`), hyperparameter, serta metadata hardware ke `andryanoshevchenkolimbong-itera/TA-123140205-KNN-GAUR-DEAM` |
| **`rich`** | `15.0.0` | Terpasang | Formatting output terminal agar mudah dibaca dan dicocokkan dengan `run_id` saat *Code Walkthrough* (10% bobot sidang) |

### E. Konfigurasi dan Manajemen Secret

| Paket | Versi terpasang | Status | Fungsi spesifik dalam eksperimen |
| :--- | :--- | :--- | :--- |
| **`pyyaml`** | `6.0.5` | Terpasang | Membaca dan menulis file konfigurasi eksperimen YAML |
| **`pydantic`** | `2.14.4` | Terpasang | Validasi skema dan tipe data parameter eksperimen |
| **`pydantic-settings`** | `2.16.4` | Terpasang | Pembacaan terstruktur variabel environment (`ENV_NAME`, `DEAM_ROOT`) lintas mesin |
| **`python-dotenv`** | `1.2.5` | Terpasang | Pemuatan variabel dari file lokal `.env` tanpa hardcoded secret |

### F. Kualitas Kode dan Pengujian

| Paket | Versi terpasang | Status | Fungsi spesifik dalam eksperimen |
| :--- | :--- | :--- | :--- |
| **`ruff`** | `0.17.8` | Terpasang | Linting dan formatting kode Python cepat |
| **`pytest`** | `9.2.0` | Terpasang | Menjalankan unit test `baseline_gaur` maupun pengujian baru `proposed_trajectory` |
| **`nbstripout`** | `0.9.2` | Terpasang | Membersihkan output sel `.ipynb` sebelum commit Git |
| **`pre-commit`** | `4.7.0` | Terpasang | Kerangka hook otomatis sebelum commit untuk menjaga kerapian kode |

### G. Komputasi Tensor dan GPU (Belum Dipasang di `redmibook-cpu`)

| Paket | Status di `redmibook-cpu` | Target per profil | Catatan |
| :--- | :--- | :--- | :--- |
| **`torch` & `torchaudio`** | Belum dipasang | `cpu` (opsional di laptop ini), `cu128` di `asus-3070ti` dan `pc-5060ti`, bawaan runtime di `colab` | Jangan menimpa PyTorch CUDA bawaan Google Colab; di `pc-5060ti` gunakan minimal `cu128` |

> **Stack yang sengaja tidak dipakai:** MLflow/TensorBoard/ClearML (cukup `W&B`), DVC (DEAM bersifat statis), Zed (digantikan VS Code + extension Colab), serta Warp AI berbayar.

---

## 5. Struktur Direktori & Pemisahan Data / Kode / Secret

### Pohon aktual `EXPERIMENT/`
```text
EXPERIMENT/
├── .env                          # Config lokal mesin ini (di-ignore Git)
├── .env.example                  # Template konfigurasi lintas mesin
├── .gitattributes                # Aturan line ending LF untuk kode/config
├── .gitignore                    # Mengabaikan src/data/raw/*.zip, *.mp3, MEMD_audio/, processed/, .env, .venv/, wandb/
├── README.md                     # Panduan utama & tautan ke Obsidian 03-Bimbingan/
├── AGENTS.md                     # Guardrails singkat khusus agen di EXPERIMENT/
├── CHANGELOG.md                  # Riwayat perubahan struktur & kode eksperimen
├── LOGBOOK.md                    # Catatan harian eksperimen
├── ENVIRONMENT.md                # Spesifikasi environment & tech stack aktual (berkas ini)
├── PLAN-ENVIRONMENT.md           # Blueprint lintas 3 mesin + Colab & daftar opsional
├── code/                         # Entry point eksekusi (run_baseline, run_quadrant_batch, smoke_test, analyze_intra_song, wandb_test)
├── src/                          # Modul inti, konfigurasi, data, dan test
│   ├── configs/                  # params_deam.json
│   ├── data/
│   │   ├── raw/                  # DEAM.zip (~1,38 GB) & DEAM/ (1.802 MP3 + anotasi 2 Hz)
│   │   ├── processed/            # Target output deam_extracted_features.csv / .parquet
│   │   └── splits/               # Manifest holdout train/val/test & split_summary.json
│   ├── models/
│   │   ├── baseline_gaur/        # Replikasi Gaur & Donnelly (2023)
│   │   └── proposed_trajectory/  # Metode usulan trajectory alignment & BJC
│   ├── notebooks/                # Tempat colab_runner.ipynb nanti
│   ├── scripts/                  # Utilitas bantu kecil
│   ├── tests/                    # test_baseline.py
│   ├── pyproject.toml
│   └── requirements.txt
├── results/                      # Keluaran terpisah: EXPERIMENT_LOG.md, figures/, tables/, playlists/
└── docs/                         # Dokumentasi teknis & archive/ catatan kerja lama
```

### Lokasi penyimpanan lintas alat
- **Virtualenv SSD lokal (di luar Drive & Git):** `C:\dev\venvs\ta-experiment\` (Windows); `~/.venvs/ta-experiment/` (target bila memakai Linux).
- **Google Drive (`G:\My Drive\Tugas Akhir\`):**
  - `03_EKSPERIMEN_DAN_METRIK\`: arsip plot, tabel metrik benchmark, dan snapshot hasil.
  - `04_DATASET_DAN_FITUR\DEAM\`: salinan corpus DEAM terpusat.
- **Google Colab (saat dipakai):** ekstrak `DEAM.zip` ke `/content/local_data/` per sesi agar tidak membaca 1.802 MP3 langsung dari Drive mount.
- **Status Git saat ini:** repositori Git lama `baseline_gaur/.git` dan log `wandb/` telah dicadangkan ke `../arsip/` (`baseline_gaur_git_backup_20261227/` dan `baseline_gaur_wandb_backup_20261227/`). Folder `EXPERIMENT/` kini siap diinisialisasi sebagai satu repo tunggal tanpa nested `.git`.

---

## 6. File Konfigurasi & Variabel Environment

| Berkas / Variabel | Nilai / Isi di `redmibook-cpu` | Fungsi |
| :--- | :--- | :--- |
| **`UV_PROJECT_ENVIRONMENT`** (User) | `C:\dev\venvs\ta-experiment` | Mengarahkan `uv` agar selalu memakai venv di SSD lokal |
| **User `PATH`** | Memuat `C:\Users\kadarisman\.local\bin` dan `...\ffmpeg\ffmpeg-9.1-essentials_build\bin` | Agar perintah `uv` dan `ffmpeg` langsung dikenali di terminal baru |
| **[.env.example](.env.example)** | Template `ENV_NAME`, `DEAM_ROOT`, `WANDB_API_KEY` | Acuan untuk disalin menjadi `.env` di mesin lain |
| **[.env](.env)** *(lokal, di-ignore Git)* | `ENV_NAME=redmibook-cpu`, `DEAM_ROOT=D:\Kuliah\Semester 7\Tugas Akhir\Proposal Tugas Akhir\Eksperimen\src\data\raw\DEAM` | Menentukan profil mesin dan lokasi dataset lokal (`WANDB_API_KEY` masih placeholder) |
| **[.gitattributes](.gitattributes)** | `* text=auto eol=lf` untuk `.py`, `.yaml`, `.yml`, `.json`, `.md` | Menjaga format baris LF konsisten antara Windows dan Linux |
| **[.gitignore](.gitignore)** | Mengabaikan `src/data/raw/DEAM.zip`, `*.mp3`, `MEMD_audio/`, `src/data/processed/*`, `.env`, `.venv/`, `wandb/` | Mencegah secret, virtualenv, log lokal, dan audio besar masuk ke Git |

---

## 7. Cheat Sheet Harian (`redmibook-cpu`)

Buka terminal baru (PowerShell atau Warp) agar User `PATH` terbaru terbaca:

```powershell
# 1. Cek alat sistem
uv --version
ffmpeg -version | Select-Object -First 1

# 2. Aktifkan virtualenv TA
C:\dev\venvs\ta-experiment\Scripts\Activate.ps1
python --version

# 3. Cek lint dan jalankan unit test (ketika siap)
ruff check "EXPERIMENT\code" "EXPERIMENT\src"
pytest "EXPERIMENT\src\tests\test_baseline.py"
```

Di **VS Code**, tekan `Ctrl + Shift + P` lalu pilih `Python: Select Interpreter` dan arahkan ke `C:\dev\venvs\ta-experiment\Scripts\python.exe`.

---

## 8. Catatan Reproduksibilitas & Ringkasan Siap-Rujuk Bab III

### Prinsip reproduksibilitas & kesiapan Code Walkthrough (10% bobot sidang)
- **Stabilitas versi Python:** CPython `3.11.15` dipilih di atas Python `3.15` karena kompatibilitas wheel `librosa`, `numba`, dan `llvmlite`.
- **Determinisme dasar:** pembangkit bilangan acak dikunci (`random_state=42`) dan tabel perbandingan final Bab IV dijalankan pada satu mesin rujukan (`pc-5060ti`).
- **Keterlacakan hasil:** pencatatan run dirancang menyimpan `env_name`, `device_type`, `gpu_name`, versi PyTorch/CUDA, OS, serta `git_commit_sha` pada `W&B`.
- **Keamanan data & integritas:** secret (`WANDB_API_KEY`) disimpan di `.env` lokal atau Colab Secrets; jangan memasukkan hasil fitur sintetis ke laporan.

### Ringkasan siap-rujuk untuk Bab III (Metodologi Penelitian)
Bagian berikut dapat diadaptasi langsung ke subbab *Perangkat Keras dan Perangkat Lunak Penelitian* pada `chapter-3.tex` (sesuaikan kolom perangkat komputasi utama setelah `pc-5060ti` terverifikasi):

> Penelitian ini dilaksanakan dengan dukungan lingkungan pengembangan dan pengujian kode pada laptop berspesifikasi prosesor Intel Core i3-1115G4 (2 core / 4 thread, 3,00 GHz), memori 7,8 GB RAM, dan sistem operasi Windows 10 Home 64-bit, sedangkan komputasi batch penuh dijadwalkan pada PC ber-GPU NVIDIA GeForce RTX 5060 Ti (backend CUDA 12.8 atau lebih baru). Perangkat lunak dibangun menggunakan Python 3.11.15 yang dikelola melalui `uv` 0.12.12 dengan pustaka pemrosesan numerik dan pembelajaran mesin meliputi NumPy 2.4.6, Pandas 3.1.2, SciPy 1.17.1, dan scikit-learn 1.9.1. Ekstraksi fitur akustik audio dilakukan menggunakan Librosa 0.11.0, SoundFile 0.14.0, dan FFmpeg 9.1 dengan dukungan akselerasi Numba 0.68.1 dan penyimpanan antara berbasis Apache Arrow (PyArrow 27.0.0). Evaluasi statistik dan visualisasi hasil memanfaatkan Pingouin 0.7.0, Statsmodels 0.15.0, Matplotlib 3.11.2, dan Seaborn 0.13.2 (resolusi ekspor minimal 300 dpi), sementara pencatatan eksperimen dikelola menggunakan Weights & Biases 0.32.0.

---

## 9. Belum Dikonfigurasi / Tindak Lanjut Lintas Mesin

Checklist ini mencatat item dari [PLAN-ENVIRONMENT.md](PLAN-ENVIRONMENT.md) yang **sengaja belum dikerjakan** pada sesi setup `redmibook-cpu`:

- [x] Buat `pyproject.toml` di root `Eksperimen/` dengan extra `cpu`/`cuda` (`cu128`)/`dev` dan `.pre-commit-config.yaml` (`nbstripout` + `ruff`).
- [x] Buat notebook launcher tipis `colab_runner.ipynb` (10 sel idempotent, fail-fast, paralel `joblib` + checkpoint, integrasi penuh W&B + Artifacts).
- [ ] Isi/verifikasi `WANDB_API_KEY` asli di Colab Secrets (lokal `.env` sudah terisi dan di-ignore Git).
- [ ] Pasang `torch` dan `torchaudio` (`cpu` bila diperlukan di laptop ini; `cu128` di `asus-3070ti` dan `pc-5060ti`).
- [ ] Verifikasi & isi spesifikasi aktual mesin `asus-3070ti` (termasuk konfirmasi Windows vs CachyOS Linux) serta `pc-5060ti`.
- [ ] Jalankan ekstraksi fitur audio asli 1.802 MP3 di Colab Web / `pc-5060ti` ke `src/data/processed/deam_extracted_features.csv` + `.sha256` sebelum angka eksperimen masuk ke laporan.
- [ ] Aktifkan `pre-commit install` di mesin lokal agar output `.ipynb` otomatis dibersihkan sebelum commit Git.
- [x] Terapkan perbaikan prasyarat kode (matikan fallback sintetis diam-diam di `deam_loader.py` dan `deam_extractor.py`, hapus label hardcoded GPU di `utils_cuda.py`, integrasikan W&B di seluruh CLI).
- [ ] Satukan struktur Git/workspace antara `baseline_gaur` dan `proposed_trajectory` untuk kesiapan Open Data pasca-sidang (maksimal 30 hari setelah lulus).
