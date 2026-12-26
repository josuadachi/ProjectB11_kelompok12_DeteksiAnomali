# Problem Formulation (M1)

## 1.1 Konteks
Pada proses pemesinan (milling), suhu, kecepatan putar, torsi, dan keausan pahat berubah terus selama produksi. Kegagalan mesin (pahat aus/patah, panas tidak terbuang, beban daya di luar batas) menimbulkan *downtime* tak terjadwal dan produk cacat. Di pabrik nyata, kejadian gagal itu **langka dan berlabel mahal**, sehingga memantau proses dengan klasifikasi berlabel saja kurang realistis. Deteksi anomali menawarkan alternatif: mempelajari seperti apa kondisi proses yang *normal*, lalu menandai yang menyimpang.

## 1.2 Rumusan masalah
> Bagaimana mendeteksi kondisi proses produksi yang anomali (yang berujung *machine failure*) dari parameter proses (suhu udara, suhu proses, kecepatan putar, torsi, keausan pahat, dan tipe produk), dengan sesedikit mungkin bergantung pada label kegagalan, dan metode deteksi anomali mana yang paling andal pada data yang sangat tidak seimbang?

## 1.3 Tujuan
1. Membangun *pipeline* deteksi anomali yang menghasilkan skor anomali per siklus proses.
2. Membandingkan baseline sederhana dengan beberapa model (statistik, berbasis jarak/kepadatan, berbasis pohon, dan berbasis rekonstruksi).
3. Mengukur pengaruh **fitur turunan** (berbasis pengetahuan domain) dan **skenario pelatihan** (tanpa label vs. hanya data normal).
4. Mengidentifikasi **jenis kegagalan** mana yang dapat/tidak dapat dideteksi dari parameter proses.

## 1.4 Pertanyaan penelitian dan hipotesis
| | Pertanyaan | Hipotesis awal |
|---|---|---|
| RQ1 | Apakah fitur turunan (selisih suhu, daya, keausan×torsi) meningkatkan deteksi? | **H1:** Ya, karena aturan kegagalan di dokumentasi dataset dinyatakan dalam besaran-besaran itu. |
| RQ2 | Apakah melatih hanya pada data normal lebih baik daripada melatih pada semua data tanpa label? | **H2:** Ya, sedikit lebih baik, karena data latih tidak "terkontaminasi" anomali. |
| RQ3 | Jenis kegagalan mana yang sulit dideteksi? | **H3:** TWF (sebagian terjadi acak) dan RNF (acak murni) sulit, sebab tidak memiliki pola pada parameter proses. PWF/HDF/OSF lebih mudah. |

## 1.5 Definisi dan batasan
- **Unit analisis:** satu baris = satu siklus proses; baris diperlakukan independen.
- **Anomali** := `machine_failure = 1`. Label ini **hanya dipakai untuk evaluasi** (dan untuk memilih subset data normal pada skenario semi-supervised), tidak pernah sebagai fitur.
- Kolom `TWF, HDF, PWF, OSF, RNF` adalah komponen penyusun label sehingga **dikeluarkan dari fitur** (kebocoran label). `uid` dan `product_id` juga dikeluarkan (pengenal).

## 1.6 Biaya kesalahan dan ukuran keberhasilan
- *False negative* (kegagalan lolos) → downtime dan kerusakan, biasanya paling mahal.
- *False positive* (alarm palsu) → inspeksi yang tidak perlu.
- Karena kelas gagal hanya sekitar 3–4% data, **akurasi tidak bermakna**. Metrik utama: **PR-AUC (Average Precision)**; pendamping: ROC-AUC, serta precision/recall/F1 pada ambang yang ditetapkan tanpa melihat data uji.
