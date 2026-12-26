"""Menilai siklus proses baru dengan model final.

Contoh: python src/predict.py data/raw/ai4i2020.csv --keluaran hasil_prediksi.csv
Kolom yang dibutuhkan: Type, Air temperature [K], Process temperature [K],
Rotational speed [rpm], Torque [Nm], Tool wear [min].
"""
import argparse
import sys
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # agar kelas di src/ dikenali saat memuat model

KOLOM = {"Air temperature [K]": "air_temp", "Process temperature [K]": "proc_temp",
         "Rotational speed [rpm]": "rpm", "Torque [Nm]": "torque", "Tool wear [min]": "tool_wear"}

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv")
    ap.add_argument("--keluaran", default="hasil_prediksi.csv")
    a = ap.parse_args()
    paket = joblib.load(ROOT / "models" / "final_model" / "model_final.joblib")
    df = pd.read_csv(a.csv)
    kurang = [c for c in ["Type", *KOLOM] if c not in df.columns]
    if kurang:
        raise SystemExit(f"Kolom tidak ditemukan: {kurang}")
    X = df.rename(columns=KOLOM)
    X["type_ord"] = X["Type"].map({"L": 0, "M": 1, "H": 2})
    X = X[paket["kolom_masukan"]]
    if X.isna().any().any():
        raise SystemExit("Ada nilai kosong atau tipe produk selain L/M/H. Perbaiki dulu datanya.")
    df["skor_anomali"] = -paket["model"].score_samples(X)
    df["alarm"] = (df["skor_anomali"] > paket["ambang"]).astype(int)
    df.to_csv(a.keluaran, index=False)
    print(f"{len(df)} siklus dinilai, {df.alarm.sum()} alarm. Tersimpan di {a.keluaran}")
