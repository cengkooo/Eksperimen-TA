# Notebooks (`src/notebooks/`)

Panduan operasional dan kontrak kerja untuk menjalankan eksperimen melalui notebook launcher (terutama `colab_runner.ipynb` di **Google Colab GPU** lewat VS Code). Acuan umum lintas mesin ada di [ENVIRONMENT.md](../../ENVIRONMENT.md) dan [PLAN-ENVIRONMENT.md](../../PLAN-ENVIRONMENT.md).

---

## 1. Prinsip Utama (*Thin Launcher*)

- Seluruh logika algoritma, preprocessing, dan evaluasi tetap berada di `src/models/` dan skrip CLI di `code/`.
- Notebook hanya mengurus **pengecekan hardware runtime**, sinkronisasi kode/data, pembacaan secret, instalasi paket ringan tambahan, dan pemanggilan CLI lewat `!python ...`.
- Jangan menyimpan folder `.git` di dalam Google Drive mount lintas OS.
- Jangan meninggalkan output sel panjang atau token pada file `.ipynb` sebelum commit Git (gunakan `nbstripout`).

---

## 2. Kontrak Hardware & Runtime (Wajib Dicek Pertama)

Setiap sesi runtime baru (Colab atau cloud GPU lain) **wajib** menjalankan pemeriksaan hardware di sel awal sebelum menyentuh data atau eksperimen:

| Komponen | Perintah cek | Standar minimal |
| :--- | :--- | :--- |
| **GPU & VRAM** | `!nvidia-smi` dan `torch.cuda.is_available()` | GPU aktif (misalnya T4 / L4 / A100) untuk batch besar |
| **CPU** | `!nproc` | Catat jumlah core untuk penyesuaian worker paralel |
| **RAM** | `!free -h` | Catat total & sisa memori sistem |
| **Disk sementara (`/content`)** | `!df -h /content` | Minimal **5 GB** ruang bebas (ekstrak `DEAM.zip` + cache fitur) |
| **Versi Software** | Python, `torch`, CUDA (`torch.version.cuda`) | Catat persis untuk metadata W&B & reproduksibilitas |

### Aturan Keras Runtime
1. **Jangan menimpa PyTorch/CUDA bawaan Colab** dan jangan menerapkan `uv.lock` dari mesin lokal.
2. **Hentikan batch berat bila GPU mati:** jika `torch.cuda.is_available()` bernilai `False`, cetak peringatan jelas dan ganti runtime ke GPU terlebih dahulu.
3. **Konsistensi tabel final Bab IV:** runtime Colab cocok untuk cadangan GPU dari `redmibook-cpu` dan uji coba cepat; seluruh tabel perbandingan final Bab IV tetap disarankan dijalankan pada satu mesin rujukan yang sama (`pc-5060ti`).

### Template Pencatatan Spesifikasi Colab (untuk disalin ke `../../ENVIRONMENT.md`)

Saat pertama kali berhasil terhubung ke GPU Colab, salin keluaran Sel 1 ke tabel ini lalu pindahkan ke [ENVIRONMENT.md](../../ENVIRONMENT.md):

| Komponen | Nilai terverifikasi (Colab) |
| :--- | :--- |
| **Tanggal verifikasi** | `YYYY-MM-DD` |
| **GPU & VRAM** | *(isi dari `nvidia-smi`)* |
| **CPU / RAM / Disk bebas** | *(isi dari `nproc`, `free -h`, `df -h /content`)* |
| **Python / PyTorch / CUDA** | *(isi dari Sel 1)* |
| **Status `drive.mount` di VS Code** | `OK` / `Fallback browser` |

---

## 3. Urutan Sel Standar (`colab_runner.ipynb`)

Susun setiap notebook launcher mengikuti urutan tetap berikut:

### Sel 0: Header Run
Catat tanggal, `ENV_NAME=colab`, tujuan run, dan file config yang dipakai (dari [../configs/](../configs/)).

### Sel 1: Hardware & Environment Probe
```python
import os, platform, sys, torch

!nvidia-smi
!nproc
!free -h
!df -h /content

print("Python :", sys.version.split()[0])
print("OS     :", platform.platform())
print("PyTorch:", torch.__version__)
print("CUDA   :", torch.version.cuda, "| available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU    :", torch.cuda.get_device_name(0))
```

### Sel 2: Sinkronisasi Kode via GitHub
Selalu tarik kode terbaru dari repo publik resmi (`https://github.com/cengkooo/Eksperimen-TA.git`) dan cetak hash commit aktif. Jangan menggunakan `%cd "{REPO_DIR}"` di dalam IPython; gunakan `os.chdir(REPO_DIR)` dan helper `run_cmd()` berbasis `subprocess` agar exit code error langsung menghentikan `Run All`.

### Sel 3: Instalasi Paket Ringan Tambahan (Tanpa Mengubah PyTorch)
```bash
apt-get -qq update && apt-get -qq install -y ffmpeg
python -m pip install -q --upgrade "gdown>=5.2" librosa soundfile numba pingouin wandb pyyaml pydantic-settings python-dotenv pyarrow joblib seaborn rich tqdm pytest
```

### Sel 4: Persiapan Dataset DEAM ke SSD Sementara (`/content/local_data/DEAM`)
> **Status faktual Google Drive (29 Des 2026):** `G:\My Drive\Tugas Akhir\04_DATASET_DAN_FITUR\DEAM.zip` sudah tersedia (`1,97 GB`, File ID `1iRwIFBwCChfRGdBA2fjfxoRGqJXC6l03`, **tanpa prefix folder `DEAM/`**). Folder `04_DATASET_DAN_FITUR\DEAM\` juga ada, tetapi ekstraksi dari satu arsip `DEAM.zip` ke `/content/local_data/DEAM/` jauh lebih cepat daripada membaca 1.802 MP3 dari Drive mount.

- Jika fallback ke `gdown`, gunakan sintaks `gdown >= 5.0` **tanpa flag `--id`**:
  ```bash
  gdown 1iRwIFBwCChfRGdBA2fjfxoRGqJXC6l03 -O /content/local_data/DEAM.zip
  ```
- Ekstrak ke `/content/local_data/DEAM`, setel `os.environ["DEAM_ROOT"] = "/content/local_data/DEAM"`, lalu pastikan terdapat **1.802 berkas MP3** dan 4 berkas CSV anotasi statis/dinamis.

### Sel 5: Secret, Konektivitas, & Artifact W&B
- Simpan `WANDB_API_KEY` di **Colab Secrets** (jangan pernah menuliskan API key langsung di dalam sel).
- Target proyek: `entity="andryanoshevchenkolimbong-itera"`, `project="TA-123140205-KNN-GAUR-DEAM"`.
- Seluruh skrip (`analyze_intra_song.py`, `deam_extractor.py`, `run_baseline.py`, `run_quadrant_batch.py`, `run_trivial_baselines.py`) kini mendukung `--wandb-mode auto|online|offline|disabled`, `--wandb-group`, dan `--upload-artifacts` (termasuk `deam_extracted_features.csv` + `.sha256`).
- Pada `colab_runner.ipynb`, `WANDB_MODE="auto"` memakai `online` bila `WANDB_API_KEY` valid, selain itu fallback ke `offline` tanpa berhenti di prompt `getpass`.

### Sel 6: Eksekusi via Subprocess Segar & Arsip Hasil
- Jalankan skrip menggunakan **`!python ...`** (bukan `import` langsung di kernel) agar perubahan kode setelah `git pull` selalu terbaca tanpa restart kernel.
- Simpan seluruh keluaran penting (CSV, JSON, PNG 300 dpi) ke W&B **dan** salin ke Google Drive (`03_EKSPERIMEN_DAN_METRIK/`) sebelum sesi ditutup, karena `/content/` bersifat sementara.

```bash
!python code/smoke_test.py
```

---

## 4. Aturan Kebersihan Git, VS Code & Lintas OS

1. Jalankan `nbstripout src/notebooks/*.ipynb` (atau aktifkan `pre-commit install` dari `.pre-commit-config.yaml`) sebelum commit agar output sel dan metadata kernel tidak mengotori repo.
2. **Batasan ekstensi VS Code `google.colab-0.9.7`:** `userdata.get()` tidak didukung di VS Code dan `drive.mount()` / websocket proxy (`*.colab.dev`) rawan `ECONNRESET`. Untuk `Run All` penuh (terutama ekstraksi 1.802 MP3), jalankan langsung di **Google Colab Web** (`colab.research.google.com`).
3. **Sinkronisasi kode via Google Drive vs GitHub:** Jangan menaruh folder `.git` di Google Drive lintas Windows dan Linux. Bila tetap ingin mengedit di VS Code dan menjalankan di Colab Web tanpa selalu `git push`, hanya salin folder kode (`code/`, `src/models/`, `src/configs/`) tanpa `.git` ke Drive, lalu salin ke `/content/work` saat sesi Colab mulai. Untuk reproduksibilitas Bab IV, jalur utama tetap **GitHub (`git push` / `git pull`)**.
4. Selalu gunakan `pathlib.Path` di kode Python dan line ending LF agar aman antara Windows (`redmibook-cpu`, `pc-5060ti`) dan Linux (Colab / CachyOS).

---

## 5. Checklist Sebelum Menekan `Run All` di Colab

- [ ] Perubahan kode terbaru sudah di-`git push` ke `Eksperimen-TA` (repo publik).
- [ ] Runtime **Google Colab Web** sudah diset ke **T4 GPU High-RAM** (atau **CPU High-RAM**).
- [ ] `DEAM.zip` (`1iRwIFBwCChfRGdBA2fjfxoRGqJXC6l03`) tersedia di `MyDrive/Tugas Akhir/04_DATASET_DAN_FITUR/DEAM.zip`.
- [ ] `WANDB_API_KEY` sudah tersimpan di **Colab Secrets** dengan toggle *Notebook access* aktif.
- [ ] Jalur simpan permanen hasil run (`W&B` + `wandb.Artifact` dan backup Drive) aktif.

---

## 6. Daftar Notebook

| Berkas | Status | Fungsi |
| :--- | :--- | :--- |
| `colab_runner.ipynb` | Aktif (10 sel idempotent) | Launcher tipis fail-fast untuk ekstraksi paralel DEAM, baseline Gaur, batch 810, trivial baselines, W&B + Artifacts, dan arsip Drive |

---

## 7. Prompt Ringkas Siap-Copy untuk Agen AI

Salin blok ini saat membuka sesi AI baru untuk membuat atau menjalankan notebook eksperimen:

> Baca `src/notebooks/README.md` dan `ENVIRONMENT.md` terlebih dahulu. Mulai dari memeriksa hardware runtime (`nvidia-smi`, CPU, RAM, disk `/content`, versi Python/PyTorch/CUDA), jangan menimpa PyTorch CUDA bawaan Colab, jalankan kode melalui `!python ...` (bukan `import` langsung di kernel), jangan hardcode API key/secret, verifikasi ketersediaan 1.802 MP3 dan anotasi DEAM di `DEAM_ROOT`, serta jangan gunakan data sintetis diam-diam untuk hasil eksperimen.
