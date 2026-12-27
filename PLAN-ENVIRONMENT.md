# ENVIRONMENT.md — Perencanaan Environment & Tech Stack `EXPERIMENT/`

Dokumen ini menjadi acuan konfigurasi environment, pembagian peran alat, profil 3 mesin lokal + Google Colab, paket wajib/direkomendasikan, pemisahan folder, serta rencana implementasi untuk eksperimen Tugas Akhir (`baseline_gaur` vs `proposed_trajectory` pada dataset DEAM).

---

## 1. Pembagian Peran Alat (Wajib)

| Alat | Status | Peran Utama | Catatan Lintas Mesin / OS |
| :--- | :--- | :--- | :--- |
| **VS Code** | Wajib | Editor kode `.py`, notebook `.ipynb`, config YAML/JSON, dan review diff Git | Extension wajib/rekomendasi: Python, Pylance (type checker), Jupyter, Google Colab, Ruff |
| **Extension Google Colab** | Wajib | Menjalankan `colab_runner.ipynb` langsung ke kernel GPU Colab dari VS Code | Utama dipakai di Redmibook 15; perilaku `drive.mount` dan secrets perlu diverifikasi saat tes awal |
| **Warp (Free Tier)** | Wajib | Terminal utama untuk perintah `uv`, `git`, `pytest`, `ruff`, dan interaksi AI CLI | Di Windows gunakan shell **PowerShell 7** sebagai default; jangan aktifkan kredit AI berbayar Warp dulu agar tidak bayar dobel |
| **Gemini Pro** | Wajib | Riset arsitektur, diskusi eksperimen, dan bantuan debugging | Akses lewat Gemini CLI di Warp atau API key AI Studio terpisah; patuhi aturan di `GEMINI.md` dan `AGENTS.md` |
| **Git + GitHub** | Wajib | **Jalur utama** sinkronisasi kode lintas 3 mesin, snapshot versi stabil, branch per eksperimen, dan kesiapan Open Data pasca-sidang | Lebih aman daripada menyinkronkan folder `.git` via Google Drive lintas OS |
| **Google Drive for Desktop** | Wajib | Distribusi dataset (`DEAM.zip`), hasil metrik/plot final, serta jembatan sync opsional Windows ↔ Colab | Gunakan mode mirror/offline di Windows agar Pylance dan VS Code tidak macet; selaraskan dengan `G:\My Drive\Tugas Akhir\`. Di Linux (bila digunakan), gunakan `rclone` atau salinan lokal `DEAM.zip` |
| **Google Colab (GPU)** | Wajib | Cadangan runtime GPU cloud via notebook launcher tipis (`colab_runner.ipynb`) | Logika inti tetap berada di `.py`, bukan di dalam sel notebook |
| **Weights & Biases (W&B)** | Wajib | Pencatatan metrik, grafik antar run, hyperparameter, metadata hardware, dan artifact kecil (manifest split/hasil) | Target existing: `entity="andryanoshevchenkolimbong-itera"`, `project="TA-123140205-KNN-GAUR-DEAM"` |
| **`uv` + Python 3.11** | Wajib | Manajer paket/virtualenv cepat untuk lokal dan instalasi tambahan di Colab | Pakai CPython 3.11 untuk stabilitas `librosa`/`numba`; `.venv` wajib terpisah per mesin dan **tidak** disinkronkan ke Drive atau Git |
| **PyTorch** | Wajib | Fondasi tensor dan operasi komputasi GPU/CPU | Build dipisahkan per profil (`cpu`, `cu128`, dan bawaan Colab); **jangan** menimpa PyTorch CUDA bawaan Colab |

---

## 2. Profil Environment: 3 Mesin Lokal + Google Colab

Satu repositori kode dan satu set konfigurasi eksperimen dipakai bersama di keempat profil berikut. Catatan: spesifikasi OS/driver pada mesin Asus perlu dikonfirmasi saat setup awal karena `EXPERIMENT/Code/baseline_gaur/README.md` sebelumnya mencatat **CachyOS Linux**.

| Profil (`ENV_NAME`) | Perangkat | Backend PyTorch | Peran Utama | Sinkronisasi Kode & Data |
| :--- | :--- | :--- | :--- | :--- |
| **`redmibook-cpu`** | Laptop Redmibook 15 | `cpu` (lokal) | Ngoding di VS Code, lint `ruff`, unit test `pytest`, dan dry-run CPU singkat | GitHub untuk kode; Google Drive (`G:\`) atau path lokal untuk dataset/hasil |
| **`asus-3070ti`** | Laptop Asus RTX 3070 Ti | `cuda` (`cu128`) | Eksekusi eksperimen lokal saat mobile, uji batch sedang, dan verifikasi CUDA | GitHub untuk kode; jika memakai CachyOS Linux, pakai `rclone` atau salinan lokal `DEAM.zip` (Google Drive for Desktop tidak tersedia resmi di Linux) |
| **`pc-5060ti`** | PC RTX 5060 Ti | `cuda` (`cu128` atau lebih baru) | **Mesin komputasi utama** untuk batch besar, ekstraksi paralel 1.802 MP3 DEAM, dan tabel perbandingan final Bab 4 | GitHub untuk kode; Google Drive (`G:\`) atau SSD lokal untuk dataset & arsip hasil |
| **`colab`** | Google Colab (via VS Code) | PyTorch CUDA bawaan Colab | Cadangan GPU cloud saat bekerja dari Redmibook 15 | Kode via GitHub (`git pull`) atau mount Drive; ekstrak `DEAM.zip` ke `/content/local_data/` |

> **Catatan Kompatibilitas CUDA:** Wheel PyTorch `cu128` (CUDA 12.8) atau lebih baru umumnya mendukung RTX 3070 Ti sekaligus arsitektur Blackwell pada RTX 5060 Ti selama driver NVIDIA di kedua mesin sudah diperbarui. Hindari memasang build PyTorch CUDA di bawah `cu128` pada PC RTX 5060 Ti.

### Yang Tersimpan di Kode vs Per-Mesin / Per-Sesi

Berpindah antar mesin dapat dilakukan dengan perintah eksekusi yang seragam, namun setup lingkungan fisik tetap dilakukan 1× per mesin/OS (dan 1× per sesi di Colab):

| Tersimpan di Repo (Langsung Ikut Git) | Tetap Per-Mesin / Per-Sesi (Tidak Masuk Git) |
| :--- | :--- |
| Config eksperimen (`configs/*.yaml`: `k_neighbors`, `playlist_length`, `w_audio`, `w_traj`, `w_bjc`, `smoothing_window`, `random_state`) | Secret (`WANDB_API_KEY`) di `.env` lokal atau Colab Secrets |
| Deteksi device otomatis (`cuda` jika tersedia, fallback ke `cpu`) | Virtualenv `.venv/` (binary Windows, Linux CUDA, dan Colab tidak saling kompatibel) |
| Definisi dependency terpisah di `pyproject.toml` (`cpu` vs `cu128` vs paket tambahan Colab) | Alat sistem & driver (`uv`, `ffmpeg`, Git, PowerShell 7, Google Drive for Desktop, driver NVIDIA/CUDA) |
| Aturan kualitas & format (`ruff`, `pytest`, `.gitattributes` LF, `.vscode/settings.json`, `pre-commit`) | Lokasi fisik dataset (`DEAM_ROOT`) dan bootstrap sesi Colab (`DEAM.zip` → `/content/local_data/`) |

### Template `.env.example` & Metadata W&B Otomatis

Setiap mesin menyimpan file `.env` lokal (di-ignore Git) berdasarkan `.env.example`:

```dotenv
ENV_NAME=pc-5060ti                       # redmibook-cpu | asus-3070ti | pc-5060ti | colab
DEAM_ROOT=G:\My Drive\Tugas Akhir\04_DATASET_DAN_FITUR\DEAM
WANDB_API_KEY=your_wandb_api_key_here
```

Pada setiap run, kode eksperimen secara otomatis mencatat metadata berikut ke `config` W&B agar hasil lintas mesin mudah dibedakan dan dibandingkan:
- `env_name` (dibaca dari `ENV_NAME`, fallback otomatis ke hostname/Colab detection)
- `device_type` (`cuda` / `cpu`) dan `gpu_name` dari `torch.cuda.get_device_name(0)` (bukan string hardcoded)
- `torch_version`, `cuda_version`, `os_platform`, dan `git_commit_sha`

---

## 3. Tech Stack & Paket Python (Wajib & Direkomendasikan)

### A. Paket Inti Eksisting (`baseline_gaur`) & Pemisahan PyTorch
Sudah tercantum di `EXPERIMENT/Code/baseline_gaur/pyproject.toml`:
- `numpy>=1.24.0`, `pandas>=2.0.0`, `scipy>=1.10.0`, `scikit-learn>=1.2.0`
- `matplotlib>=3.7.0`, `tqdm>=4.65.0`
- `librosa>=0.10.0`, `soundfile>=0.12.0`
- `torch>=2.1.0`, `torchaudio>=2.1.0` — **dipisahkan** menjadi grup/extra di `pyproject.toml`:
  - Grup/extra **`cpu`** (`redmibook-cpu`): indeks wheel PyTorch CPU.
  - Grup/extra **`cuda`** (`asus-3070ti`, `pc-5060ti`): indeks wheel PyTorch `cu128` (https://download.pytorch.org/whl/cu128).
  - **`colab`**: tidak memasang ulang `torch`/`torchaudio`; gunakan build bawaan runtime Colab.

### B. Tambahan Wajib & Direkomendasikan untuk `EXPERIMENT/`

| Lapisan | Paket / Tool | Status | Fungsi Spesifik di Proyek TA |
| :--- | :--- | :--- | :--- |
| **Experiment Tracking** | `wandb` | Wajib | Logging run, metrik Smoothness/Evenness/CBJC/Mean BJC, metadata hardware/commit, config, dan manifest |
| **Konfigurasi & Secret** | `PyYAML`, `pydantic-settings`, `python-dotenv` | Wajib | Config eksperimen terketik (sweep `w_audio`, `w_traj`, `w_bjc`, `K`, `smoothing_window`), resolusi `ENV_NAME` dan `DEAM_ROOT` lintas OS, serta pemuatan `WANDB_API_KEY` |
| **Audio Decode (Sistem)** | `ffmpeg` | Wajib | Stabilitas decoding MP3 (1.802 klip DEAM) di Windows, Linux, dan Colab untuk `librosa.load()` |
| **Kualitas Kode & Testing** | `ruff`, `pytest`, `nbstripout`, `pre-commit` | Wajib | Linting/formatting cepat, eksekusi tes `unittest` + tes baru `proposed_trajectory/`, dan membersihkan output notebook sebelum commit Git |
| **Cache Fitur & Paralel** | `pyarrow`, `joblib` | Direkomendasikan | Ekstraksi paralel 1.802 audio MP3 dan penyimpanan fitur + trajectory 2 Hz ke format `.parquet` yang cepat dan ringkas |
| **Evaluasi Statistik** | `pingouin` *(+ `scipy.stats`)* | Direkomendasikan | Uji signifikansi statistik (*Baseline* vs *Ablation OFF* vs *Proposed ON*): Wilcoxon/paired t-test, *effect size*, koreksi *multiple testing* untuk Bab 4 |
| **Visualisasi UNESCO** | `seaborn` *(+ `matplotlib` 300 dpi)* | Direkomendasikan | Boxplot BJC per rute kuadran dan heatmap sensitivitas bobot berukuran proporsional kertas UNESCO (`15,5 × 23 cm`, min. 300 dpi) |
| **Logging & Walkthrough** | `rich` *(+ stdlib `logging`)* | Direkomendasikan | Output terminal Warp/Colab yang rapi dan mudah dicocokkan dengan `run_id` W&B untuk kesiapan *Code Walkthrough* (10% bobot sidang) |

### C. Sengaja Tidak Digunakan
- **MLflow / TensorBoard / ClearML** — cukup satu tracker (`W&B`).
- **DVC** — dataset DEAM (~1,3 GB) bersifat statis; cukup dikunci dengan checksum SHA-256 dan simpan manifest split kecil via `W&B Artifacts`.
- **Zed** — digantikan sepenuhnya oleh VS Code + extension Google Colab.
- **Warp AI berbayar** — cukup gunakan Gemini Pro tanpa tumpang tindih biaya.
- **Build PyTorch CUDA `< cu128` untuk PC lokal** — tidak cocok untuk RTX 5060 Ti (arsitektur Blackwell); seragamkan `asus-3070ti` dan `pc-5060ti` di `cu128`.

---

## 4. Arsitektur Folder, Sinkronisasi & Aturan Lintas OS

```text
SSD Lokal per Mesin (TIDAK di-sync ke Drive / Git):
- Windows: C:\dev\venvs\ta-experiment\      # Virtualenv uv (via UV_PROJECT_ENVIRONMENT)
- Linux:   ~/.venvs/ta-experiment/           # Virtualenv uv (bila Asus memakai CachyOS Linux)
- Repo lokal (disarankan untuk multi-mesin): folder lokal di luar G:\My Drive\ agar .git aman

Google Drive (Dataset terpusat & arsip artefak final):
G:\My Drive\Tugas Akhir\                     # ID: 13i2Ww16FTgukID1djcfh5oTRfBqN7kb8
├── 03_EKSPERIMEN_DAN_METRIK\                # Plot, tabel metrik benchmark, snapshot codebase
└── 04_DATASET_DAN_FITUR\DEAM\               # Corpus DEAM terpusat (hindari duplikasi MP3)

SSD Sementara Google Colab (cepat saat eksekusi):
/content/local_data\                         # Hasil ekstrak DEAM.zip per sesi
```

*(Catatan: Jika kode aktif pada Redmibook 15 tetap berada di `D:\Kuliah\Semester 7\Tugas Akhir\Proposal Tugas Akhir\EXPERIMENT\Code\`, sinkronisasi antar mesin memakai **GitHub**, sementara arsip hasil ke Drive memakai `scripts/backup_sync_gdrive.ps1`. Jika folder kode juga ingin disinkronkan langsung ke Colab tanpa `git pull`, jangan taruh folder `.git` di dalam folder Drive yang disinkronkan lintas OS.)*

### Aturan Main Wajib
1. **Pisahkan `.venv` dari Drive dan Git:** Setel `UV_PROJECT_ENVIRONMENT` ke path SSD lokal masing-masing mesin sebelum `uv sync` agar binary OS tidak terunggah atau saling menimpa.
2. **Jangan campur `.git` lintas OS di Google Drive:** Gunakan **GitHub** sebagai jalur utama perpindahan kode antara Redmibook 15, Asus RTX 3070 Ti, dan PC RTX 5060 Ti. Google Drive fokus menyimpan `DEAM.zip` dan artefak eksperimen final.
3. **Pisahkan PyTorch `cpu`, `cu128`, dan Colab:** Terapkan extra/grup terpisah di `pyproject.toml`. Di Colab, cukup pasang paket ringan tambahan dengan `uv pip install --system` tanpa menerapkan `uv.lock` dari mesin lokal.
4. **Format baris LF & Path aman:**
   - Tambahkan `.gitattributes` dengan aturan `eol=lf` untuk file kode/config.
   - Setel `"files.eol": "\n"` di `.vscode/settings.json` proyek eksperimen.
   - Wajib gunakan `pathlib.Path` di Python (hindari string path Windows/Linux hardcoded).
5. **Eksekusi lewat proses baru di notebook:** Jalankan `!python -m ...` di `colab_runner.ipynb` alih-alih `import` langsung agar perubahan kode terbaca segar. Cetak timestamp modifikasi file atau `git rev-parse --short HEAD` di sel awal untuk memastikan versi kode sesuai.
6. **Dataset dalam arsip ZIP saat di Colab (dan lokal SSD jika perlu):** Ekstrak `DEAM.zip` ke `/content/local_data/` saat sesi Colab mulai agar tidak membaca 1.802 MP3 kecil langsung dari `/content/drive/MyDrive/...`. Di mesin lokal, arahkan `DEAM_ROOT` melalui `.env` ke folder SSD lokal atau Drive offline.
7. **Keamanan secret & `.gitignore`:**
   - Simpan `WANDB_API_KEY` di `.env` lokal atau secrets Colab (di luar Git dan folder publik).
   - Masukkan `.env`, `.venv/`, `wandb/`, `Dataset/*.zip`, `Dataset/**/*.mp3`, dan `Dataset/**/MEMD_audio/` ke `.gitignore`.
8. **Fallback bila `drive.mount` bermasalah di VS Code:** Gunakan `git pull` di `colab_runner.ipynb` untuk mengambil kode dan buka Colab di browser khusus saat autentikasi sesi awal.
9. **Konsistensi reproduksibilitas Bab 4:** Perbedaan generasi GPU dan versi CUDA umumnya dapat menimbulkan selisih numerik kecil di belakang koma meskipun seed dikunci. Jalankan **seluruh set tabel perbandingan final untuk Bab 4 pada satu mesin rujukan yang sama** (disarankan **`pc-5060ti`**).

---

## 5. Alur Kerja & Perpindahan Antar Environment

1. **Edit & Uji Cepat (`redmibook-cpu` atau mesin mana pun):** Ubah modul di `src/` melalui VS Code. Jalankan `uv run ruff check .`, `uv run pytest`, dan dry-run CPU singkat di Warp.
2. **Commit & Push ke GitHub:** Commit perubahan (termasuk config YAML) dari Warp atau VS Code; `pre-commit` memastikan kode terformat rapi dan output notebook sudah bersih.
3. **Jalankan di Target Komputasi (`pc-5060ti` / `asus-3070ti` / `colab`):** Pull branch terbaru, lalu jalankan perintah CLI dan file YAML yang identik (atau `Run All` di `colab_runner.ipynb` dari VS Code).
4. **Evaluasi & Arsip:** Pantau grafik serta metadata `env_name`/`gpu_name`/`git_commit_sha` di W&B, salin plot/CSV final ke `G:\My Drive\Tugas Akhir\03_EKSPERIMEN_DAN_METRIK\` (selaras dengan `scripts/backup_sync_gdrive.ps1`), lalu tinjau hasil bersama Gemini Pro di Warp.

| Environment | Cara Run Harian (Setelah Setup Awal 1×) | Keterangan |
| :--- | :--- | :--- |
| **`redmibook-cpu`** | `uv run python -m ... --config configs/default.yaml` | Otomatis fallback ke `cpu`; cocok untuk uji logika dan `pytest` |
| **`asus-3070ti`** | Perintah CLI yang sama | Otomatis memakai `cuda:0` (`cu128`); `DEAM_ROOT` dari `.env` lokal |
| **`pc-5060ti`** | Perintah CLI yang sama | Otomatis memakai `cuda:0` (`cu128`); mesin utama tabel final Bab 4 |
| **`colab`** (via VS Code) | Buka `colab_runner.ipynb` → pilih kernel Colab → **Run All** | Pull repo/sync Drive, ekstrak `DEAM.zip`, pasang paket tambahan, jalankan perintah CLI yang sama |

---

## 6. Rencana Implementasi Bertahap & Perbaikan Prasyarat

### Tahap Implementasi (Perkiraan Kasar)

| Tahap | Estimasi | Langkah Inti | Patokan Selesai |
| :--- | :--- | :--- | :--- |
| **Tahap 1** | ~30–45 menit per mesin | Pastikan VS Code, Warp, Git, `uv`, `ffmpeg` terpasang (plus PowerShell 7 & Google Drive for Desktop pada mesin Windows); konfirmasi OS Asus (Windows vs CachyOS Linux) dan perbarui driver NVIDIA pada `asus-3070ti` serta `pc-5060ti` | `uv --version`, `git --version`, `ffmpeg -version` jalan di Warp; `nvidia-smi` tampil normal di Asus & PC |
| **Tahap 2** | ~25–40 menit | Pasang extension Python, Pylance, Jupyter, Google Colab, dan Ruff di VS Code (fokus utama `redmibook-cpu` untuk Colab); uji koneksi kernel Colab, `nvidia-smi`, dan akses kode/dataset | Kernel Colab aktif di VS Code dan membaca perubahan kode terbaru |
| **Tahap 3** | ~20–30 menit | Siapkan jalur akses Gemini Pro di Warp (Gemini CLI atau API key AI Studio) dan selaraskan catatan profil 3 mesin + `UV_PROJECT_ENVIRONMENT` | Gemini memahami struktur `EXPERIMENT/`, profil `ENV_NAME`, dan aturan sync GitHub vs Drive |
| **Tahap 4** | ~45–60 menit | Rapikan struktur `uv` workspace `EXPERIMENT/Code/`, pisahkan extra `cpu`/`cuda` (`cu128`), buat `.env.example`, `.gitattributes` (LF), `.vscode/settings.json`, `.gitignore`, config `PyYAML`/`pydantic-settings`, serta `pre-commit` + `ruff` + `nbstripout` | `uv run ruff check .` dan `uv run pytest` lulus di `redmibook-cpu`, `asus-3070ti`, dan `pc-5060ti` |
| **Tahap 5** | ~45–60 menit | Buat `colab_runner.ipynb` tipis, hubungkan `WANDB_API_KEY` secara aman, lalu jalankan uji coba run pendek dari `redmibook-cpu` (Colab), `asus-3070ti`, dan `pc-5060ti` | Ketiga environment GPU/cloud mengirim metrik, `env_name`, `gpu_name`, dan `git_commit_sha` ke proyek W&B `TA-123140205-KNN-GAUR-DEAM` |

### Daftar Perbaikan Kode Prasyarat di `EXPERIMENT/`
1. **Matikan fallback sintetis diam-diam:** Di `EXPERIMENT/Code/baseline_gaur/src/deam_loader.py`, ubah perilaku default agar menolak data sintetis tanpa flag eksplisit (`allow_synthetic=False`) dan tambahkan validasi skema. Folder `EXPERIMENT/Code/baseline_gaur/data/` saat ini belum ada, sehingga risiko fitur simulasi masuk ke hasil riset harus dicegah (selaras dengan aturan anti-fabrikasi `AGENTS.md`).
2. **Satukan workspace `uv` & pisahkan extra PyTorch:** Satukan `baseline_gaur` dan `proposed_trajectory` dalam satu struktur modular tanpa `sys.path.insert` manual, dengan extra/grup terpisah untuk `cpu`, `cuda` (`cu128`), dan paket tambahan `colab`.
3. **Bersihkan label & artefak environment lama:**
   - Ganti prefix log hardcoded `[RTX 3070 Ti VRAM]` di `EXPERIMENT/Code/baseline_gaur/src/utils_cuda.py` menjadi nama GPU dinamis dari `torch.cuda.get_device_name(0)` dan tambahkan helper metadata W&B (`env_name`, `gpu_name`, `torch_version`, `cuda_version`, `git_commit_sha`).
   - Hapus/perbarui penyebutan `CachyOS Linux` dan `RTX 3070 Ti` di `baseline_gaur/README.md` serta `experiments/configs/params_deam.json` agar agnostik lintas mesin.
   - Ganti template simulasi CIFAR-100 di `wandb-set-up.py` dan tambahkan `wandb/` ke `.gitignore`.
4. **Lengkapi `.env.example` & unit test `proposed_trajectory/`:** Tambahkan template `.env.example`, pertahankan test `unittest` di `baseline_gaur/tests/test_baseline.py`, dan tambahkan pengujian `pytest` untuk ekstraksi trajectory 2 Hz, alignment, serta metrik BJC/CBJC.
5. **Selaraskan dengan struktur Drive & skrip backup:** Gunakan `04_DATASET_DAN_FITUR\DEAM\` dan `03_EKSPERIMEN_DAN_METRIK\` di `G:\My Drive\Tugas Akhir\` serta jaga kompatibilitas dengan `scripts/backup_sync_gdrive.ps1`.

---

## 7. Komponen Opsional

> **⚠️ CATATAN PENTING: JANGAN DIIMPLEMENTASIKAN SAMPAI DISURUH. SELURUH ITEM DI BAWAH INI HANYA DAFTAR KANDIDAT OPSIONAL DAN TIDAK BOLEH DIPASANG, DIKONFIGURASI, ATAU DITERAPKAN KE `EXPERIMENT/` TANPA INSTRUKSI EKSPLISIT DARI PENGGUNA.**

- **`optuna` / `W&B Sweeps`** — pencarian otomatis kombinasi bobot `(w_audio, w_traj, w_bjc)` dan nilai `K`.
- **`transformers` / `openl3` / `laion-clap`** — ekstraksi *pretrained audio embeddings* di GPU Colab/lokal sebagai pembanding 15 fitur akustik Librosa.
- **`PyTorch Lightning` / `Hugging Face Accelerate`** — pengurangan boilerplate bila nanti menambah model neural dengan training loop multi-epoch.
- **`Hydra` / `Tyro`** — manajemen config CLI lanjutan bila kebutuhan eksperimen berkembang jauh melampaui `PyYAML` + `pydantic-settings`.
- **`datasets` / `peft`** — ekosistem LLM/NLP bila ada eksperimen lanjutan di luar pipeline trajectory saat ini.
- **`SciencePlots`** — preset gaya plot matplotlib akademik.
- **`GitLens`** — extension VS Code opsional untuk histori Git per baris.
- **`Jupytext`** — sinkronisasi dua arah `.ipynb` dan `.py` (tidak wajib selama logika utama berada di `.py`).
- **`Hugging Face Hub`** — penyimpanan cadangan dataset/checkpoint bila kuota Drive penuh atau `drive.mount` bermasalah.
