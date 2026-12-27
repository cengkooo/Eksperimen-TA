# EXPERIMENT: Mood-Arc Playlist Generation (TA IF ITERA)

Repositori eksperimen Tugas Akhir Program Studi Teknik Informatika ITERA:
**Mood-Arc Playlist Generation Berbasis Dynamic Mood Trajectory Menggunakan K-Nearest Neighbors dan Trajectory Alignment** (`baseline_gaur` vs `proposed_trajectory` pada dataset DEAM 1.802 klip audio, anotasi dinamis 2 Hz).

- **Peneliti:** Andryano Shevchenko Limbong (NIM 123140205)
- **Dosen Pembimbing:** Hafiz Budi Firmansyah, S.Kom., M.Sc., Ph.D.
- **Naskah LaTeX & Referensi:** berada di folder terpisah (`../proposal-penelitian-andryano-123140205/` dan `../referensi/`).
- **Log Bimbingan & Notulensi (pengganti `reviews/`):** dikelola terpusat di Obsidian Vault [`../Catatan-Memori/Catatan-Memori-Logs/03-Bimbingan/`](../Catatan-Memori/Catatan-Memori-Logs/03-Bimbingan/).

## Struktur Direktori

```text
EXPERIMENT/
├── README.md                 # Panduan utama folder eksperimen ini
├── AGENTS.md                 # Guardrails singkat khusus agen di EXPERIMENT/
├── CHANGELOG.md              # Riwayat perubahan struktur & kode eksperimen
├── LOGBOOK.md                # Catatan harian eksperimen
├── ENVIRONMENT.md            # Spesifikasi environment & tech stack aktual
├── PLAN-ENVIRONMENT.md       # Perencanaan lintas 3 mesin + Colab
│
├── code/                     # Entry point eksekusi (baseline, batch, smoke test, analisis)
├── src/                      # Modul inti (configs/, data/, models/, notebooks/, scripts/, tests/)
├── results/                  # Hasil terpisah: figures/, tables/, playlists/, EXPERIMENT_LOG.md
└── docs/                     # Dokumentasi teknis & archive/ catatan lama
```

## Memulai Cepat (`redmibook-cpu`)

```powershell
# Aktivasi virtualenv TA (di luar repo & Google Drive)
C:\dev\venvs\ta-experiment\Scripts\Activate.ps1

# Cek lint & uji unit (saat siap)
ruff check code src
pytest src/tests/test_baseline.py
```

Lihat detail lengkap hardware, versi 27 paket inti, dan profil lintas mesin di [ENVIRONMENT.md](ENVIRONMENT.md).

## Tautan Penting

- **Log eksperimen & negative results:** [results/EXPERIMENT_LOG.md](results/EXPERIMENT_LOG.md)
- **Panduan pengujian & validasi:** [docs/PANDUAN_VALIDASI_DAN_TESTING.md](docs/PANDUAN_VALIDASI_DAN_TESTING.md)
- **Penjelasan kode & gap riset:** [docs/PENJELASAN_KODE_DAN_GAP.md](docs/PENJELASAN_KODE_DAN_GAP.md)
- **Notulensi bimbingan Pak Hafiz:** [Obsidian `03-Bimbingan/`](../Catatan-Memori/Catatan-Memori-Logs/03-Bimbingan/)
- **Arsip Git lama `baseline_gaur`:** `../arsip/baseline_gaur_git_backup_20261227/`
