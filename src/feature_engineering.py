"""Fitur turunan dan daftar set fitur."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

RAW_COLS = ["type_ord", "air_temp", "proc_temp", "rpm", "torque", "tool_wear"]

# Set fitur M1-M5
FEATS = {"RAW": RAW_COLS, "ENG": RAW_COLS + ["temp_diff", "power_w", "wear_torque"]}
# Set fitur tambahan yang diuji pada M6
CORE = ["type_ord", "rpm", "torque", "tool_wear", "temp_diff", "power_w", "wear_torque"]
FEATS_M6 = {**FEATS, "CORE": CORE, "CORE tanpa type": [c for c in CORE if c != "type_ord"]}


def add_features(X):
    """Fitur turunan dihitung dari sensor mentah, tanpa memakai label."""
    X = X[RAW_COLS].astype(float).copy()
    X["temp_diff"] = X.proc_temp - X.air_temp
    X["power_w"] = X.torque * X.rpm * 2 * np.pi / 60
    X["wear_torque"] = X.tool_wear * X.torque
    return X


class FeatureBuilder(BaseEstimator, TransformerMixin):
    """Sensor mentah -> fitur turunan -> kolom terpilih."""
    def __init__(self, columns):
        self.columns = columns

    def fit(self, X, y=None):
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        return add_features(X)[list(self.columns)].to_numpy()


def cohen_d(d, y, columns):
    """Ukuran efek: seberapa jauh rata-rata kelas gagal dari kelas normal."""
    eff = []
    for c in columns:
        a, b = d.loc[y == 1, c], d.loc[y == 0, c]
        sp = np.sqrt(((len(a) - 1) * a.var() + (len(b) - 1) * b.var()) / (len(a) + len(b) - 2))
        eff.append(dict(fitur=c, mean_normal=b.mean(), mean_gagal=a.mean(), cohen_d=(a.mean() - b.mean()) / sp))
    return pd.DataFrame(eff).set_index("fitur").round(3)
