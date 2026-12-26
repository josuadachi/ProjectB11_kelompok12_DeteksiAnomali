# Kondisi Parameter Proses Produksi (Deteksi Anomali)

Final Project, Milestone 1–7. Model belajar dari siklus produksi normal, lalu menandai siklus yang menyimpang dan berpotensi menjadi kegagalan mesin.

- **Project ID:** B11
- **Kelompok:** 12
- **Anggota:** 231112624 – Josua Christian Dachi

## Hasil utama

| Model | PR-AUC data uji |
|---|---|
| Baseline Z-score maks | 0,312 |
| Model akhir UTS | 0,442 |
| **Model final: LOF + One-Class SVM** | **0,585** (CI 95% 0,485–0,689) |
| Acuan supervised berlabel | 0,893 |

Model mendeteksi 36 dari 68 kegagalan di data uji dengan 30 alarm palsu. Kegagalan daya (PWF) dan beban berlebih (OSF) terdeteksi baik. Kegagalan panas (HDF), pahat aus (TWF), dan acak (RNF) masih sering lolos.

## Menjalankan ulang

Gunakan Python 3.12.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter execute --inplace Final_Project_Deteksi_Anomali_AI4I2020.ipynb
```

Notebook juga dapat dibuka di VS Code atau Jupyter, lalu pilih *Run All*. Waktu jalan sekitar 15 menit sampai lebih dari satu jam, tergantung komputer.

## Menilai data baru

```bash
python predict.py ai4i2020.csv --keluaran hasil_prediksi.csv
```

Data `ai4i2020.csv` di atas hanya contoh format. Sebagian besar barisnya dipakai melatih model, jadi hasilnya bukan ukuran kinerja.

## Isi repository

| Berkas | Isi |
|---|---|
| `Final_Project_Deteksi_Anomali_AI4I2020.ipynb` | Seluruh eksperimen M1–M7 beserta hasilnya |
| `anomali_core.py` | Fitur, pipeline, dan ensemble (ditulis oleh notebook) |
| `predict.py` | Penilaian data baru |
| `models/model_final.joblib` | Model terlatih dan ambang alarm |
| `outputs/` | Tabel, konfigurasi, semua trial tuning, dan gambar |
| `laporan/` | Laporan akhir, laporan M6, laporan M7, dan slide presentasi |

## Reproducibility

Seed utama 42, versi paket dikunci di `requirements.txt`, dan sidik jari dataset dicatat di `outputs/m7_lingkungan.json`. Notebook memeriksa sendiri bahwa pelatihan ulang memberi skor yang identik.

## Dataset

AI4I 2020 Predictive Maintenance Dataset, UCI Machine Learning Repository, CC BY 4.0. https://doi.org/10.24432/C5HS5C
