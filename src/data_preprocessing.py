"""Memuat data mentah, membersihkan nama kolom, dan membagi data."""
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

from src.feature_engineering import RAW_COLS, add_features

ROOT = Path(__file__).resolve().parents[1]
RAW_CSV = ROOT / "data" / "raw" / "ai4i2020.csv"
SEED = 42
SEEDS = [42, 43, 44, 45, 46]
MODES = ["twf", "hdf", "pwf", "osf", "rnf"]
NUM = ["air_temp", "proc_temp", "rpm", "torque", "tool_wear"]


def norm_col(c):
    c = re.sub(r"\s*\[.*?\]", "", c).strip().lower()
    return re.sub(r"\s+", "_", c)


def load_raw(path=RAW_CSV):
    df = pd.read_csv(path)
    df.columns = [norm_col(c) for c in df.columns]
    df = df.rename(columns={"udi": "uid", "air_temperature": "air_temp",
                            "process_temperature": "proc_temp", "rotational_speed": "rpm"})
    expected = {"uid", "product_id", "type", *NUM, "machine_failure", *MODES}
    assert expected <= set(df.columns), f"Kolom tidak ditemukan: {expected - set(df.columns)}"
    return df


def preprocess(df):
    """Encoding tipe produk dan fitur turunan. Label tidak dipakai."""
    d = df.copy().reset_index(drop=True)
    d["type_ord"] = d["type"].map({"L": 0, "M": 1, "H": 2})
    F = add_features(d)
    for c in ["temp_diff", "power_w", "wear_torque"]:
        d[c] = F[c]
    return d


def build_splits(y, seed):
    """60% fit, 20% validasi, 20% uji (stratified)."""
    idx = np.arange(len(y))
    tr_all, te = train_test_split(idx, test_size=0.20, stratify=y, random_state=seed)
    fit, val = train_test_split(tr_all, test_size=0.25, stratify=y[tr_all], random_state=seed)
    return dict(tr_all=tr_all, fit=fit, val=val, te=te)


df = load_raw()
d = preprocess(df)
y = d["machine_failure"].values.astype(int)
SPLITS = {s: build_splits(y, s) for s in SEEDS}

# M6-M7: DEV untuk Cross-Validation, TEST untuk evaluasi akhir (sama dengan data uji seed 42)
XR = d[RAW_COLS]
DEV, TEST = SPLITS[SEED]["tr_all"], SPLITS[SEED]["te"]
PRIOR = y[DEV].mean()


def semi_folds(seed, k=5):
    """Stratified K-fold pada DEV. Lipatan latih hanya berisi baris normal; lipatan validasi tetap utuh."""
    out = []
    for a, b in StratifiedKFold(k, shuffle=True, random_state=seed).split(DEV, y[DEV]):
        a, b = DEV[a], DEV[b]
        out.append((a[y[a] == 0], b))
    return out
