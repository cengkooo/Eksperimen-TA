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
Selalu tarik kode terbaru dari repo resmi (`https://github.com/cengkooo/Eksperimen-TA.git`) dan cetak hash commit aktif:

```bash
%cd /content
if [ ! -d "Eksperimen-TA" ]; then
    git clone https://github.com/cengkooo/Eksperimen-TA.git
fi
%cd /content/Eksperimen-TA
!git pull --ff-only
!git rev-parse --short HEAD
```

### Sel 3: Instalasi Paket Ringan Tambahan (Tanpa Mengubah PyTorch)
```bash
!apt-get -qq update && apt-get -qq install -y ffmpeg
!pip install -q librosa soundfile wandb pyyaml pydantic-settings python-dotenv pyarrow joblib pingouin seaborn rich
```

### Sel 4: Persiapan Dataset DEAM ke SSD Sementara (`/content/local_data/`)
> **Status faktual Google Drive saat ini (27 Des 2026):** folder `G:\My Drive\Tugas Akhir\04_DATASET_DAN_FITUR\DEAM\` **belum berisi `DEAM.zip`** (baru berisi folder ter-ekstrak `DEAM_Annotations/` dan `DEAM_audio/`). Unggah `src/data/raw/DEAM.zip` (`1.322,3 MB`) satu kali ke Drive agar ekstraksi di Colab cepat.

- **Opsi cepat (direkomendasikan):** setelah `DEAM.zip` ada di Drive, mount Drive lalu ekstrak ke `/content/local_data/DEAM`:
  ```bash
  !mkdir -p /content/local_data
  !unzip -q -n "/content/drive/MyDrive/Tugas Akhir/04_DATASET_DAN_FITUR/DEAM.zip" -d /content/local_data/
  ```
- **Fallback bila hanya folder Drive yang tersedia:** salin folder `DEAM_Annotations/` dan `DEAM_audio/` ke `/content/local_data/DEAM` (hindari membaca 1.802 MP3 langsung dari `/content/drive/MyDrive/...` karena lambat dan rawan timeout).
- Setel `os.environ["DEAM_ROOT"] = "/content/local_data/DEAM"` dan pastikan terdapat **1.802 berkas MP3** serta 4 berkas CSV di `DEAM_Annotations/annotations/annotations averaged per song/`.

### Sel 5: Secret & Metadata W&B
- Simpan `WANDB_API_KEY` di **Colab Secrets** (jangan pernah menuliskan API key langsung di dalam sel).
- Target proyek: `entity="andryanoshevchenkolimbong-itera"`, `project="TA-123140205-KNN-GAUR-DEAM"`.
- Metadata wajib yang dicatat pada tiap run: `env_name="colab"`, `device_type`, `gpu_name`, `torch_version`, `cuda_version`, `os_platform`, dan `git_commit_sha`.

```python
import os
try:
    from google.colab import userdata
    os.environ["WANDB_API_KEY"] = userdata.get("WANDB_API_KEY")
except Exception:
    print("WANDB_API_KEY belum tersedia di Colab Secrets; gunakan mode offline/login manual bila perlu.")
os.environ["ENV_NAME"] = "colab"
```

### Sel 6: Eksekusi via Subprocess Segar & Arsip Hasil
- Jalankan skrip menggunakan **`!python ...`** (bukan `import` langsung di kernel) agar perubahan kode setelah `git pull` selalu terbaca tanpa restart kernel.
- Simpan seluruh keluaran penting (CSV, JSON, PNG 300 dpi) ke W&B **dan** salin ke Google Drive (`03_EKSPERIMEN_DAN_METRIK/`) sebelum sesi ditutup, karena `/content/` bersifat sementara.

```bash
!python code/smoke_test.py
```

---

## 4. Aturan Kebersihan Git, VS Code & Lintas OS

1. Jalankan `nbstripout src/notebooks/*.ipynb` (atau aktifkan hook `pre-commit`) sebelum commit agar output sel tidak mengotori repo.
2. Jika `drive.mount` bermasalah lewat extension **Google Colab** di VS Code, buka notebook satu kali melalui browser Colab untuk autentikasi sesi awal, lalu kembali ke VS Code.
3. Selalu gunakan `pathlib.Path` di kode Python dan line ending LF agar aman antara Windows (`redmibook-cpu`, `pc-5060ti`) dan Linux (Colab / CachyOS).

---

## 5. Checklist Sebelum Menekan `Run All` di Colab

- [ ] Perubahan kode terbaru sudah di-`git push` ke `Eksperimen-TA`.
- [ ] Kernel VS Code sudah mengarah ke **GPU Colab** (bukan CPU lokal).
- [ ] `DEAM.zip` sudah tersedia di Drive (atau fallback salin folder sudah disiapkan).
- [ ] `WANDB_API_KEY` sudah tersimpan di Colab Secrets.
- [ ] Jalur simpan permanen hasil run (W&B dan/atau Drive) sudah aktif.

---

## 6. Daftar Notebook

| Berkas | Status | Fungsi |
| :--- | :--- | :--- |
| `colab_runner.ipynb` | Belum dibuat | Launcher tipis eksekusi eksperimen di Google Colab GPU dari VS Code |

---

## 7. Prompt Ringkas Siap-Copy untuk Agen AI

Salin blok ini saat membuka sesi AI baru untuk membuat atau menjalankan notebook eksperimen:

> Baca `src/notebooks/README.md` dan `ENVIRONMENT.md` terlebih dahulu. Mulai dari memeriksa hardware runtime (`nvidia-smi`, CPU, RAM, disk `/content`, versi Python/PyTorch/CUDA), jangan menimpa PyTorch CUDA bawaan Colab, jalankan kode melalui `!python ...` (bukan `import` langsung di kernel), jangan hardcode API key/secret, verifikasi ketersediaan 1.802 MP3 dan anotasi DEAM di `DEAM_ROOT`, serta jangan gunakan data sintetis diam-diam untuk hasil eksperimen.
