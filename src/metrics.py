"""Validation metrics a bank's model validation team would check."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve, brier_score_loss


def ks_stat(y, p):
    """Kolmogorov-Smirnov: the largest gap between the cumulative share of
    defaulters and of good borrowers, across all cut-offs. Higher = better separation."""
    fpr, tpr, _ = roc_curve(y, p)
    return float(np.max(tpr - fpr))


def summary(y, p):
    auc = roc_auc_score(y, p)
    return {"AUC": auc, "Gini": 2 * auc - 1, "KS": ks_stat(y, p),
            "Brier": brier_score_loss(y, p)}


def calibration_table(y, p, n_bins=10):
    """Group borrowers into deciles of predicted risk and compare predicted
    vs actual default rates in each group."""
    df = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p)})
    df["decile"] = pd.qcut(df["p"].rank(method="first"), n_bins, labels=range(1, n_bins + 1))
    t = df.groupby("decile", observed=True).agg(n=("y", "size"), predicted=("p", "mean"),
                                                actual=("y", "mean"))
    return t


def psi(expected, actual, n_bins=10):
    """Population Stability Index between a reference sample (expected, e.g. train)
    and a new sample (actual, e.g. test or next month's applicants).
    < 0.10 stable · 0.10–0.25 worth watching · > 0.25 significant shift."""
    expected, actual = np.asarray(expected), np.asarray(actual)
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, n_bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(expected, edges)[0] / len(expected)
    a = np.histogram(actual, edges)[0] / len(actual)
    e, a = np.clip(e, 1e-6, None), np.clip(a, 1e-6, None)
    return float(np.sum((a - e) * np.log(a / e)))
