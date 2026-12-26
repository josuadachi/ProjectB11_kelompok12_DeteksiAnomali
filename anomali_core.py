"""Komponen inti deteksi anomali AI4I 2020 (dipakai notebook dan predict.py)."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

RAW_COLS = ["type_ord", "air_temp", "proc_temp", "rpm", "torque", "tool_wear"]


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


class ZMax(BaseEstimator):
    """Baseline: |z| terbesar di antara semua fitur."""
    def fit(self, X, y=None):
        self.fitted_ = True
        return self

    def score_samples(self, X):
        return -np.abs(X).max(axis=1)


def make_model(name, columns, seed=42, **params):
    est = {
        "Z-score maks": lambda: ZMax(),
        "LOF": lambda: LocalOutlierFactor(novelty=True, **params),
        "One-Class SVM": lambda: OneClassSVM(kernel="rbf", **params),
        "Isolation Forest": lambda: IsolationForest(random_state=seed, n_jobs=1, **params),
    }[name]()
    return Pipeline([("fitur", FeatureBuilder(columns)), ("scaler", StandardScaler()), ("model", est)])


class ScaledEnsemble(BaseEstimator):
    """Rata-rata skor beberapa model. Skor diskalakan dengan median dan persentil 99 skor data latih,
    sehingga satu siklus baru dapat dinilai sendirian."""
    def __init__(self, members):
        self.members = members

    def fit(self, X, y=None):
        self.ref_ = []
        for m in self.members:
            s = -m.fit(X).score_samples(X)
            q50, q99 = np.quantile(s, [0.5, 0.99])
            self.ref_.append((q50, q99 - q50))
        return self

    def score_samples(self, X):
        return -np.mean([(-m.score_samples(X) - a) / b for m, (a, b) in zip(self.members, self.ref_)], axis=0)


def anomaly_score(model, X):
    """Makin besar = makin anomali."""
    return -model.score_samples(X)
