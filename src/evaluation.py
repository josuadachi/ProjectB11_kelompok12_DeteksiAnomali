"""Mesin evaluasi: pembagian, skor, dan metrik."""
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import (average_precision_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.preprocessing import StandardScaler

from src.data_preprocessing import SEED, SPLITS, TEST, XR, d, y
from src.feature_engineering import FEATS
from src.models import anomaly_score, fit_score

def get_data(feats, scenario, seed, frac=1.0):
    """Standardisasi di-fit hanya pada data fit. semi -> hanya baris normal."""
    s = SPLITS[seed]
    fit_idx = s["fit"] if scenario == "unsup" else s["fit"][y[s["fit"]] == 0]
    if frac < 1.0:
        rng = np.random.default_rng(seed)
        fit_idx = rng.choice(fit_idx, size=max(int(len(fit_idx) * frac), 20), replace=False)
    A = d[feats].values.astype(float)
    sc = StandardScaler().fit(A[fit_idx])
    return sc.transform(A[fit_idx]), sc.transform(A[s["val"]]), sc.transform(A[s["te"]])

def evaluate(s_val, s_te, seed, prior_mult=1.0):
    """Ambang dari validasi: persentil (1-p) skor validasi; p = prior gagal pada data latih."""
    s = SPLITS[seed]
    yv, yt = y[s["val"]], y[s["te"]]
    p = min(y[s["tr_all"]].mean() * prior_mult, 0.5)
    thr = np.quantile(s_val, 1 - p)
    pred = (s_te > thr).astype(int)
    return dict(val_pr_auc=average_precision_score(yv, s_val), val_roc_auc=roc_auc_score(yv, s_val),
                roc_auc=roc_auc_score(yt, s_te), pr_auc=average_precision_score(yt, s_te),
                precision=precision_score(yt, pred, zero_division=0),
                recall=recall_score(yt, pred, zero_division=0),
                f1=f1_score(yt, pred, zero_division=0), n_alarm=int(pred.sum()))

METRICS = ["roc_auc", "pr_auc", "precision", "recall", "f1"]


def run_grid(models, fkeys, scens, seeds, params=None):
    params = params or {}
    rows = []
    for seed in seeds:
        for fk in fkeys:
            for sc in scens:
                Xf, Xv, Xt = get_data(FEATS[fk], sc, seed)
                for m in models:
                    s_val, s_te = fit_score(m, Xf, Xv, Xt, seed, **params.get(m, {}))
                    rows.append(dict(seed=seed, fitur=fk, skenario=sc, model=m, **evaluate(s_val, s_te, seed)))
    return pd.DataFrame(rows)


def rank_norm(s_val, s_te):
    """Normalisasi peringkat tanpa label: skor validasi+uji diberi peringkat gabungan (transduktif, tanpa label)."""
    allv = rankdata(np.concatenate([s_val, s_te])) / (len(s_val) + len(s_te))
    return allv[:len(s_val)], allv[len(s_val):]


def cv_scores(factory, folds):
    """PR-AUC per lipatan. factory() membuat model baru sehingga tidak ada kebocoran antar-lipatan."""
    return np.array([average_precision_score(y[b], anomaly_score(factory().fit(XR.iloc[a]), XR.iloc[b]))
                     for a, b in folds])


def oof_scores(factory, folds):
    """Skor out-of-fold pada DEV; baris di luar DEV bernilai NaN."""
    s = np.full(len(d), np.nan)
    for a, b in folds:
        s[b] = anomaly_score(factory().fit(XR.iloc[a]), XR.iloc[b])
    return s


def boot_idx(yt, B=2000, seed=SEED):
    """Indeks bootstrap berstrata untuk selang kepercayaan."""
    rng = np.random.default_rng(seed)
    pos, neg = np.where(yt == 1)[0], np.where(yt == 0)[0]
    return [np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))] for _ in range(B)]


def test_row(nm, s, thr, BI):
    yt = y[TEST]
    pred = (s > thr).astype(int)
    lo, hi = np.quantile([average_precision_score(yt[i], s[i]) for i in BI], [.025, .975])
    return dict(Model=nm, PR_AUC=average_precision_score(yt, s), CI95=f"{lo:.3f}–{hi:.3f}", ROC_AUC=roc_auc_score(yt, s),
                Precision=precision_score(yt, pred, zero_division=0), Recall=recall_score(yt, pred), F1=f1_score(yt, pred),
                Alarm=int(pred.sum()))
