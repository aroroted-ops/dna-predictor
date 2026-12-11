"""Fairness audit.

For each group (age band, deprivation quintile, sex, ethnic group) we report,
on the held-out test set, at the operating threshold:

    flag_rate     share of the group's appointments flagged
    dna_rate      the group's actual DNA rate
    recall (TPR)  share of the group's real DNAs that were flagged ("equal opportunity")
    fpr           share of the group's attenders wrongly flagged
    precision     share of flagged appointments that were real DNAs
    calib_ratio   mean predicted risk / actual DNA rate (1.0 = well calibrated)
    auc           ranking quality within the group

How to read it
--------------
Flag rates WILL differ between groups whose real DNA rates differ. That is
expected and not, on its own, unfair. The tests that matter are:

  1. Calibration within each group: a "20% risk" should mean 20% for everyone.
     The rule here is that calib_ratio must be between 0.8 and 1.25.
  2. Equal opportunity: each group's DNAs should be found at a similar rate.
     The rule here is that recall relative to ALL patients must be between
     0.8 and 1.25, the "four-fifths" convention.
  3. Burden on attenders: the false positive rate shows how often people who
     would have come are flagged. For supportive actions (an extra reminder or
     a call) this costs little. For overbooking it would not, which is why the
     model card restricts its use.

A recall gap is only marked REVIEW when the whole 95% confidence interval of
the ratio lies outside the band. If only the point estimate is outside, it is
marked WATCH, because small groups give noisy estimates.

Groups with fewer than `min_n` appointments, or fewer than `min_pos` DNAs, are
reported but not given a pass or review status.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

AUDIT_DIMENSIONS = {
    "age_band": "Age band",
    "deprivation_quintile": "Deprivation quintile",
    "sex_group": "Sex",
    "ethnic_group": "Ethnic group",
}
LOW, HIGH = 0.8, 1.25


def wilson(k, n, z=1.96):
    """95% Wilson interval for a proportion k/n."""
    if n == 0:
        return np.nan, np.nan
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def group_metrics(df: pd.DataFrame, p: np.ndarray, thr: float, dim: str, min_n=300, min_pos=30):
    d = pd.DataFrame({"g": df[dim].to_numpy(), "y": df["target_dna"].to_numpy(), "p": p})
    d["flag"] = d["p"] >= thr
    rows = []
    for g, x in d.groupby("g"):
        pos, neg = x["y"] == 1, x["y"] == 0
        rows.append({
            "dimension": dim, "group": g, "n": len(x), "dnas": int(pos.sum()),
            "dna_rate": x["y"].mean(), "mean_risk": x["p"].mean(), "flag_rate": x["flag"].mean(),
            "recall": x.loc[pos, "flag"].mean() if pos.any() else np.nan,
            "recall_lo": wilson(int(x.loc[pos, "flag"].sum()), int(pos.sum()))[0],
            "recall_hi": wilson(int(x.loc[pos, "flag"].sum()), int(pos.sum()))[1],
            "fpr": x.loc[neg, "flag"].mean() if neg.any() else np.nan,
            "precision": x.loc[x["flag"], "y"].mean() if x["flag"].any() else np.nan,
            "auc": roc_auc_score(x["y"], x["p"]) if 0 < pos.sum() < len(x) else np.nan,
        })
    t = pd.DataFrame(rows)
    t["calib_ratio"] = t["mean_risk"] / t["dna_rate"]
    t["reportable"] = (t["n"] >= min_n) & (t["dnas"] >= min_pos) & (t["group"] != "Unknown")
    # reference = everyone (overall recall / FPR), so no single group is treated as the norm
    pos, neg = d["y"] == 1, d["y"] == 0
    t["reference_group"] = "All patients"
    overall = d.loc[pos, "flag"].mean()
    t["recall_ratio"] = t["recall"] / overall
    t["recall_ratio_lo"], t["recall_ratio_hi"] = t["recall_lo"] / overall, t["recall_hi"] / overall
    t["fpr_ratio"] = t["fpr"] / d.loc[neg, "flag"].mean()

    def status(x):
        if not x["reportable"]:
            return "too small"
        issues = []
        if not LOW <= x["calib_ratio"] <= HIGH:
            issues.append("calibration")
        if x["recall_ratio_hi"] < LOW or x["recall_ratio_lo"] > HIGH:
            issues.append("recall gap")
        if issues:
            return "REVIEW: " + ", ".join(issues)
        if not LOW <= x["recall_ratio"] <= HIGH:
            return "WATCH: recall gap not statistically clear"
        return "PASS"

    t["status"] = t.apply(status, axis=1)
    return t


def audit(df: pd.DataFrame, p: np.ndarray, thr: float) -> pd.DataFrame:
    return pd.concat([group_metrics(df, p, thr, dim) for dim in AUDIT_DIMENSIONS], ignore_index=True)


# --------------------------------------------------------------------------- mitigation (optional)
def _cells(df: pd.DataFrame, dims: list[str]) -> pd.Series:
    return df[dims].astype(str).agg("|".join, axis=1)


def equal_opportunity_thresholds(valid: pd.DataFrame, p_valid: np.ndarray, flag_share: float = 0.10,
                                 dims=("age_band", "deprivation_quintile"), min_dnas: int = 30) -> dict:
    """Per-group thresholds so every group's DNAs are reached at the same rate, at the same total capacity.

    Groups are intersections of `dims` (age band × deprivation quintile). A cell with fewer than
    `min_dnas` DNAs in validation falls back to its first dimension alone, then to one global
    threshold. The common recall target is chosen by bisection so that the total share flagged
    on validation equals `flag_share`.

    This is a governance choice, not a default: it treats groups differently on purpose so that the
    benefit (a supportive call) is shared in proportion to each group's missed appointments.
    """
    dims = list(dims)
    y = valid["target_dna"].to_numpy()
    cell, first = _cells(valid, dims).to_numpy(), valid[dims[0]].astype(str).to_numpy()

    def thresholds(r):
        out = {"__global__": np.quantile(p_valid[y == 1], 1 - r)}
        for key, col in (("first", first), ("cell", cell)):
            for g in np.unique(col):
                m = (col == g) & (y == 1)
                if m.sum() >= min_dnas:
                    out[f"{key}:{g}"] = float(np.quantile(p_valid[m], 1 - r))
        return out

    lo, hi = 0.01, 0.99
    for _ in range(40):
        r = (lo + hi) / 2
        share = (p_valid >= apply_thresholds(valid, thresholds(r), dims)).mean()
        lo, hi = (r, hi) if share < flag_share else (lo, r)
    return {"dims": dims, "target_recall": r, "thresholds": thresholds(r)}


def apply_thresholds(df: pd.DataFrame, th: dict, dims=None) -> np.ndarray:
    """Row-wise threshold from equal_opportunity_thresholds() output (or its 'thresholds' dict)."""
    if "thresholds" in th:
        dims, th = th["dims"], th["thresholds"]
    cell, first = _cells(df, list(dims)).to_numpy(), df[dims[0]].astype(str).to_numpy()
    out = np.full(len(df), th["__global__"], dtype=float)
    for i, (c, f) in enumerate(zip(cell, first)):
        out[i] = th.get(f"cell:{c}", th.get(f"first:{f}", th["__global__"]))
    return out
