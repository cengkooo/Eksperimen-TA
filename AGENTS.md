# AGENTS.md (Khusus `EXPERIMENT/`)

Aturan singkat bagi agen AI yang bekerja di folder `EXPERIMENT/`. Guardrails akademik lengkap tetap mengacu pada [`../AGENTS.md`](../AGENTS.md).

1. **Integritas data:** dilarang menghasilkan data sintetis diam-diam untuk laporan atau fabrikasi hasil eksperimen. Selalu bedakan data uji alur vs fitur audio DEAM asli.
2. **Environment aktif:** gunakan Python `3.11.15` di `C:\dev\venvs\ta-experiment\Scripts\python.exe` (via `UV_PROJECT_ENVIRONMENT`), bukan Python sistem `3.15`.
3. **Batas perubahan:** jangan mengubah struktur `src/data/raw/DEAM/` (1.802 MP3) dan jangan menyalin file audio besar ke Git atau Drive duplikat.
4. **Keamanan secret:** jangan pernah commit atau mencetak `WANDB_API_KEY` asli. Simpan hanya di `.env` lokal atau Colab Secrets.
5. **Kesiapan *Code Walkthrough* (10% bobot sidang):** tulis kode modular, rapi, terdokumentasi jelas, dan catat setiap percobaan (termasuk yang gagal) di `results/EXPERIMENT_LOG.md`.
6. **Sinkronisasi eksternal:** jika memindahkan output di `results/`, perbarui juga `../scripts/backup_sync_gdrive.ps1` dan `../Slides/scripts/sync_experiment_assets.ps1`.
