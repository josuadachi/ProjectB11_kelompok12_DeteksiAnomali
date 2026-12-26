"""Perbandingan set fitur dengan Cross-Validation."""
import pandas as pd

from src.data_preprocessing import SEED
from src.evaluation import cv_scores
from src.models import make_model


def compare_feature_sets(feature_sets, start_params, folds, seed=SEED):
    """PR-AUC CV tiap set fitur untuk tiap model, diurutkan menurut rata-rata."""
    rows = []
    for fk, cols in feature_sets.items():
        for m, p in start_params.items():
            s = cv_scores(lambda: make_model(m, cols, seed, **p), folds)
            rows.append(dict(fitur=fk, model=m, pr_auc=s.mean()))
    tab = pd.DataFrame(rows).pivot(index="fitur", columns="model", values="pr_auc")
    tab["rata-rata"] = tab.mean(axis=1)
    return tab.sort_values("rata-rata", ascending=False).round(3)
