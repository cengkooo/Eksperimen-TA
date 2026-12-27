# 🌐 Panduan Arsitektur Google Drive & Sinkronisasi Repositori Baseline (fix_gdrive.md)

> Dokumen ini adalah salinan sinkron dari **`Catatan-Memori/Catatan-Memori-Logs/09-todolist/fix_gdrive.md`** yang disesuaikan untuk konteks repositori kode eksperimen baseline Gaur & Donnelly (`Baseline-KNN-Gaur`).

---

## 📌 Peta Penempatan Artefak Eksperimen di Google Drive

Seluruh artefak hasil eksekusi eksperimen pada repositori ini dipetakan ke dalam struktur Google Drive **`Tugas Akhir - 123140205 Andryano Kadarisman`** (*ID: `13i2Ww16FTgukID1djcfh5oTRfBqN7kb8`*):

```text
📁 Tugas Akhir - 123140205 Andryano Kadarisman/
│
├── 📂 00_PORTAL_DOSEN_PEMBIMBING/              ⭐ [Portal Khusus Pembimbing - View Only]
│   └── 🖼️ Plot_Traversal_DEAM_Terbaru.png       <-- Disalin dari experiments/results/baseline_deam_traversal_plot.png
│
├── 📂 03_EKSPERIMEN_DAN_METRIK/                🧪 [Hasil Riset & Evaluasi Empiris]
│   ├── 📂 01_Visualisasi_Plot/
│   │   └── 🖼️ Plot_Baseline_DEAM_Traversal_YYYYMMDD.png
│   ├── 📂 02_Tabel_Metrik_Benchmark/
│   │   ├── 📊 Metrics_Comparison_DEAM_YYYYMMDD.csv
│   │   └── 📊 Batch_Quadrant_DEAM_YYYYMMDD.csv
│   └── 📂 03_Snapshot_Codebase/
│       └── 📦 SourceCode_Baseline_Gaur_Snapshot_YYYYMMDD.zip
│
└── 📂 04_DATASET_DAN_FITUR/                    📦 [Dataset DEAM & Fitur Audio]
    ├── 📂 01_DEAM_Corpus/                      <-- Audio MP3 1.802 klip & anotasi statis/dinamis
    └── 📂 02_Fitur_Akustik_Ekstraksi/          <-- deam_extracted_features.csv (15 fitur Librosa)
```

---

## 🏷️ Aturan Tata Nama Berkas Eksperimen (SOP Naming Convention)

1. **Plot Visualisasi:** `Plot_[Modul]_[Deskripsi]_[YYYYMMDD].png`  
   *Contoh:* `Plot_Baseline_DEAM_Quadrant_Traversal_20261119.png`
2. **Tabel Metrik Kuantitatif:** `Metrics_[Modul]_[Metrik]_[YYYYMMDD].csv`  
   *Contoh:* `Metrics_Baseline_DEAM_Smoothness_Evenness_20261119.csv`
3. **Log Traversal Batch:** `Batch_Quadrant_[Dataset]_[YYYYMMDD].csv`  
   *Contoh:* `Batch_Quadrant_DEAM_20261119.csv`

---

## ⚡ Skrip Otomasi Staging & Backup

Jalankan perintah ini dari root Tugas Akhir untuk mengarsipkan artefak eksperimen dan menyiapkan folder staging Google Drive:
```powershell
powershell -File "scripts/backup_sync_gdrive.ps1" -OpenFolder
```

Panduan lengkap mengenai integrasi naskah LaTeX, slide Typst, dan vault Obsidian dapat dibaca pada:  
`Catatan-Memori/Catatan-Memori-Logs/09-todolist/fix_gdrive.md`.
