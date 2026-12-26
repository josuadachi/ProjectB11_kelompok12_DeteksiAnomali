"""Semua model deteksi anomali. Skor makin besar = makin anomali."""
import numpy as np
from sklearn.base import BaseEstimator
from sklearn.covariance import EmpiricalCovariance
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

from src.feature_engineering import FeatureBuilder

# ---------- Model M3-M5 ----------
DEFAULTS = {
    "Mahalanobis": {},
    "PCA reconstruction": {"n_components": 0.95},
    "Isolation Forest": {"n_estimators": 300, "max_samples": "auto", "max_features": 1.0},
    "LOF": {"n_neighbors": 35},
    "One-Class SVM": {"nu": 0.05, "gamma": "scale"},
    "Autoencoder (MLP)": {"hidden": (16, 3, 16), "alpha": 1e-4},
}
BASELINES = ["Acak (baseline)", "Z-score maks (baseline)"]
CANDIDATES = list(DEFAULTS)

def fit_score(name, Xfit, Xval, Xte, seed, **kw):
    """Mengembalikan (skor_validasi, skor_uji)."""
    p = {**DEFAULTS.get(name, {}), **kw}
    if name == "Acak (baseline)":
        rng = np.random.default_rng(seed)
        return rng.random(len(Xval)), rng.random(len(Xte))
    if name == "Z-score maks (baseline)":
        f = lambda X: np.abs(X).max(axis=1)
        return f(Xval), f(Xte)
    if name == "Mahalanobis":
        m = EmpiricalCovariance().fit(Xfit)
        return m.mahalanobis(Xval), m.mahalanobis(Xte)
    if name == "PCA reconstruction":
        m = PCA(n_components=p["n_components"], random_state=seed).fit(Xfit)
        f = lambda X: ((X - m.inverse_transform(m.transform(X))) ** 2).sum(axis=1)
        return f(Xval), f(Xte)
    if name == "Isolation Forest":
        m = IsolationForest(n_estimators=p["n_estimators"], max_samples=p["max_samples"],
                            max_features=p["max_features"], random_state=seed, n_jobs=-1).fit(Xfit)
        return -m.score_samples(Xval), -m.score_samples(Xte)
    if name == "LOF":
        m = LocalOutlierFactor(n_neighbors=p["n_neighbors"], novelty=True, n_jobs=-1).fit(Xfit)
        return -m.score_samples(Xval), -m.score_samples(Xte)
    if name == "One-Class SVM":
        m = OneClassSVM(kernel="rbf", gamma=p["gamma"], nu=p["nu"]).fit(Xfit)
        return -m.score_samples(Xval), -m.score_samples(Xte)
    if name == "Autoencoder (MLP)":
        m = MLPRegressor(hidden_layer_sizes=p["hidden"], alpha=p["alpha"], max_iter=300,
                         early_stopping=True, random_state=seed).fit(Xfit, Xfit)
        f = lambda X: ((X - m.predict(X)) ** 2).mean(axis=1)
        return f(Xval), f(Xte)
    raise ValueError(name)


# ---------- Model M6-M7 (Pipeline) ----------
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


def make_final(tuned, columns, seed=42):
    """Model final: gabungan LOF dan One-Class SVM."""
    return ScaledEnsemble([make_model(n, columns, seed, **tuned[n]) for n in ["LOF", "One-Class SVM"]])
