# Project B11: Kondisi Parameter Proses Produksi

Deteksi anomali pada proses pemesinan (milling). Model belajar dari siklus produksi normal, lalu menandai siklus yang menyimpang dan berpotensi menjadi kegagalan mesin.

- **Project ID:** B11
- **Kelompok:** 12
- **Kelas:** [IF B Pagi]
- **Anggota:** 231112624 – Josua Christian Dachi 


## Hasil utama

| Model | PR-AUC data uji |
|---|---|
| Baseline Z-score maks | 0,312 |
| Model akhir UTS (M5) | 0,442 |
| **Model final: LOF + One-Class SVM** | **0,585** (CI 95% 0,485–0,689) |
| Acuan supervised berlabel | 0,893 |

Model mendeteksi 36 dari 68 kegagalan di data uji dengan 30 alarm palsu. Kegagalan daya (PWF) dan beban berlebih (OSF) terdeteksi baik. Kegagalan panas (HDF), pahat aus (TWF), dan acak (RNF) masih sering lolos.

![Kurva PR dan confusion matrix](results/figures/m6_evaluasi_uji.png)

## Struktur repository

| Folder | Isi |
|---|---|
| `docs/` | Gambaran proyek, rumusan masalah, deskripsi dataset, referensi |
| `data/` | Data mentah dan data hasil preprocessing |
| `notebooks/` | Sembilan notebook, dijalankan berurutan 01–09 |
| `src/` | Kode inti yang dipakai semua notebook |
| `experiments/` | Hasil tiap eksperimen: baseline, kandidat, fitur, tuning, perbandingan |
| `results/` | Gambar, tabel, evaluasi akhir, analisis kesalahan |
| `models/` | Model final dan konfigurasinya |
| `reports/` | Laporan tiap milestone dan laporan akhir |
| `reproducibility/` | Lingkungan, seed, konfigurasi, cara menjalankan |

## Menjalankan ulang

```bash
pip install -r requirements.txt
jupyter execute --inplace notebooks/*.ipynb
```

Petunjuk lengkap, termasuk untuk Windows dan VS Code, ada di [`reproducibility/run_instructions.md`](reproducibility/run_instructions.md).

## Menilai data baru

```bash
python src/predict.py data/raw/ai4i2020.csv --keluaran hasil_prediksi.csv
```

Berkas di atas hanya contoh format. Sebagian besar barisnya dipakai melatih model, jadi hasilnya bukan ukuran kinerja.

## Dataset

AI4I 2020 Predictive Maintenance Dataset, UCI Machine Learning Repository, CC BY 4.0. https://doi.org/10.24432/C5HS5C
