# Cara Menjalankan

Gunakan Python 3.12.

## 1. Pasang paket

Windows:
```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

macOS/Linux:
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 2. Jalankan notebook berurutan

Di VS Code, buka `notebooks/01_data_understanding.ipynb`, pilih kernel `.venv`, lalu **Run All**. Ulangi sampai notebook 09. Urutan ini wajib karena setiap notebook memakai hasil notebook sebelumnya.

Lewat terminal, dari folder utama repository:
```
jupyter execute --inplace notebooks/01_data_understanding.ipynb
```

Notebook 05, 06, dan 07 paling lama. Di laptop, notebook 06 bisa memakan waktu sekitar setengah jam.

## 3. Cocokkan hasil

Bandingkan `results/evaluation/m6_evaluasi_uji.csv` dengan Tabel 8.1 pada laporan akhir. Versi paket yang terpakai tercatat di `reproducibility/m7_lingkungan.json`.

Selisih kecil dapat muncul bila versi paket berbeda.
