"""Accuracy metrics suited to a rare outcome (~7.5% DNA rate).

Plain accuracy is useless here: predicting "everyone attends" scores 92.5%.
We report ranking quality (ROC AUC, PR AUC), probability quality (Brier,
calibration) and, most importantly for clinics, what happens when you act on
the top X% highest-risk appointments (precision, recall, lift).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score


def at_threshold(y, p, thr) -> dict:
    y, p = np.asarray(y), np.asarray(p)
    flag = p >= thr
    tp = int((flag & (y == 1)).sum())
    fp = int((flag & (y == 0)).sum())
    fn = int((~flag & (y == 1)).sum())
    tn = int((~flag & (y == 0)).sum())
    return {
        "threshold": float(np.mean(thr)), "flag_rate": flag.mean(),
        "precision": tp / (tp + fp) if tp + fp else np.nan,
        "recall": tp / (tp + fn) if tp + fn else np.nan,
        "fpr": fp / (fp + tn) if fp + tn else np.nan,
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }


def summary(y, p, thr) -> dict:
    y, p = np.asarray(y), np.asarray(p)
    base = y.mean()
    t = at_threshold(y, p, thr)
    return {
        "n": len(y), "dna_rate": base,
        "roc_auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p),
        "brier": brier_score_loss(y, p), "log_loss": log_loss(y, np.clip(p, 1e-6, 1 - 1e-6)),
        "mean_predicted": p.mean(),
        **{f"top_{k}": v for k, v in t.items() if k in ("flag_rate", "precision", "recall", "fpr")},
        "lift": t["precision"] / base if base else np.nan,
    }


def calibration_table(y, p, bins: int = 10) -> pd.DataFrame:
    d = pd.DataFrame({"y": y, "p": p})
    d["bin"] = pd.qcut(d["p"].rank(method="first"), bins, labels=False)
    t = d.groupby("bin").agg(n=("y", "size"), predicted=("p", "mean"), observed=("y", "mean")).reset_index()
    t["bin"] = t["bin"] + 1
    return t


def expected_calibration_error(y, p, bins: int = 10) -> float:
    t = calibration_table(y, p, bins)
    return float((t["n"] * (t["predicted"] - t["observed"]).abs()).sum() / t["n"].sum())


def capacity_curve(y, p, steps=np.arange(0.05, 0.51, 0.05)) -> pd.DataFrame:
    """If the clinic can act on the top k% of appointments, what share of DNAs does it reach?"""
    y, p = np.asarray(y), np.asarray(p)
    order = np.argsort(-p)
    ys = y[order]
    rows = []
    for k in steps:
        n = int(round(k * len(y)))
        caught = ys[:n].sum()
        rows.append({"share_flagged": k, "dnas_reached": caught / y.sum(), "precision": caught / n,
                     "random_would_reach": k})
    return pd.DataFrame(rows)
