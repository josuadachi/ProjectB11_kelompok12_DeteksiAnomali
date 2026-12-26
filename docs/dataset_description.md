# Deskripsi Dataset

**Sumber:** [Kaggle – AI4I 2020](https://www.kaggle.com/datasets/stephanmatzka/predictive-maintenance-dataset-ai4i-2020), data asli dari [UCI (id 601)](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset), lisensi CC BY 4.0. Data **sintetis** (10.000 baris).

| Kolom | Arti | Peran |
|---|---|---|
| `uid`, `product_id` | pengenal | dibuang |
| `type` | varian kualitas produk L / M / H | fitur (ordinal) |
| `air_temp` [K] | suhu udara | fitur |
| `proc_temp` [K] | suhu proses (suhu udara + 10 K + derau) | fitur |
| `rpm` | kecepatan putar | fitur |
| `torque` [Nm] | torsi | fitur |
| `tool_wear` [menit] | keausan pahat | fitur |
| `machine_failure` | 1 jika minimal satu mode gagal aktif | label evaluasi |
| `twf, hdf, pwf, osf, rnf` | lima mode kegagalan | hanya analisis, bukan fitur |

**Aturan mode kegagalan menurut dokumentasi:** TWF (keausan acak 200–240 menit), HDF (selisih suhu < 8,6 K dan rpm < 1380), PWF (daya di luar 3500–9000 W), OSF (keausan × torsi > 11.000/12.000/13.000 minNm untuk L/M/H), RNF (peluang acak 0,1%).

## Kualitas data
- 10.000 baris, 14 kolom, tanpa nilai hilang dan tanpa baris duplikat.
- 339 baris gagal (3,39%).
- 27 baris berlabel tidak konsisten: 9 gagal tanpa mode aktif, 18 memiliki mode aktif tetapi tidak ditandai gagal. Baris ini dipertahankan.
