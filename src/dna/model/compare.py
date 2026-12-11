"""Compare the current model with retrained candidates on one held-out test set.

    python run_model.py compare --extra-db sqlite:///data/packs/02.db --extra-db sqlite:///data/packs/04.db

Every candidate is scored on the same rows: each source's latest 15% of appointments (never used
for training, early stopping or thresholds). Incident days are excluded from training and test.
"""
from __future__ import annotations

import joblib
import numpy as np
import pandas as pd

from dna.model import data as dd
from dna.model import fairness as fa
from dna.model import metrics as mt
from dna.model import train as tr
from dna.scoring import score_features


def evaluate(name: str, test: pd.DataFrame, p: np.ndarray, thr) -> dict:
    """thr may be one number or a per-row array (equal-opportunity mode)."""
    y = test["target_dna"].to_numpy()
    s = mt.summary(y, p, thr)
    cap = mt.capacity_curve(y, p, [0.10])["dnas_reached"].iloc[0]
    f = fa.audit(test, p, thr)
    rep = f[f["reportable"]]
    row = {"model": name, "roc_auc": s["roc_auc"], "pr_auc": s["pr_auc"], "brier": s["brier"],
           "calib_gap_pts": (p.mean() - y.mean()) * 100, "ece_pts": mt.expected_calibration_error(y, p) * 100,
           "dnas_reached_top10": cap, "flagged_at_threshold": s["top_flag_rate"],
           "dnas_reached_at_threshold": s["top_recall"], "precision_at_threshold": s["top_precision"],
           "groups": len(rep), "groups_calibrated": int(rep["calib_ratio"].between(fa.LOW, fa.HIGH).sum()),
           "groups_review": int(rep["status"].str.startswith("REVIEW").sum()),
           "recall_ratio_min": rep["recall_ratio"].min(), "recall_ratio_max": rep["recall_ratio"].max()}
    for src, g in test.groupby("source"):
        m = test["source"] == src
        yy, pp = y[m.to_numpy()], p[m.to_numpy()]
        tag = "main" if src == "main" else src.split("/")[-1].replace(".db", "")
        row[f"auc_{tag}"] = mt.roc_auc_score(yy, pp) if 0 < yy.sum() < len(yy) else np.nan
        row[f"gap_{tag}"] = (pp.mean() - yy.mean()) * 100
        fs = fa.audit(test[m], pp, thr[m.to_numpy()] if np.ndim(thr) else thr)
        fs = fs[fs["reportable"]]
        row[f"fair_{tag}"] = (f"{int(fs['calib_ratio'].between(fa.LOW, fa.HIGH).sum())}/{len(fs)} calibrated, "
                              f"{int(fs['status'].str.startswith('REVIEW').sum())} review")
    return row, f


def compare(db_url: str, extra_dbs: list[str], current_model_dir, log=print) -> tuple[pd.DataFrame, dict]:
    df = dd.load(db_url, extra_dbs)
    df = df[df["exclude_from_training"].fillna(0).astype(int) == 0]
    train, valid, test = (df[df["dataset_split"] == s].copy() for s in ("train", "valid", "test"))
    log(f"  pooled: train {len(train):,} | valid {len(valid):,} | test {len(test):,} "
        f"({', '.join(f'{k.split(chr(47))[-1]} {v:,}' for k, v in test['source'].value_counts().items())})")
    rows, fairs = [], {}

    b = joblib.load(current_model_dir / "model.joblib")
    r, f = evaluate(f"Current model ({b['version']}, original data only)", test,
                    score_features(b, test)["risk_score"].to_numpy(), b["threshold_high"])
    rows.append(r)
    fairs[r["model"]] = f

    base_num, cat = dd.feature_list(["sex", "clinic_dna_rate_90d"])
    new_num, _ = dd.feature_list(["sex"])
    main_only = train["source"] == "main"
    cands = [
        ("A. Retrained on original + new data, same features", base_num, False, None),
        ("B. A + clinic DNA rate feature", new_num, False, None),
        ("C. B + monotone history constraints", new_num, True, None),
        ("D. Original data only + clinic feature + monotone (no new data)", new_num, True, main_only),
    ]
    for name, num, mono, mask in cands:
        trn = train[mask] if mask is not None else train
        val = valid[valid["source"] == "main"] if mask is not None else valid
        m, cats, best, _ = tr.train_lightgbm(trn, val, num, cat, log=lambda *_: None, monotone=mono)
        pv = tr.predict_lgb(m, val, num, cat, cats)
        thr = tr.capacity_threshold(pv, 0.10)
        p = tr.predict_lgb(m, test, num, cat, cats)
        r, f = evaluate(name, test, p, thr)
        r["params"] = {k: best[k] for k in ("num_leaves", "min_child_samples")} | {"trees": best["best_iteration"]}
        rows.append(r)
        fairs[name] = f
        log(f"  {name}: AUC {r['roc_auc']:.4f}, calibration gap {r['calib_gap_pts']:+.2f} pts, "
            f"groups calibrated {r['groups_calibrated']}/{r['groups']}, review {r['groups_review']}")
        if mono and mask is None:  # chosen candidate: also try equal-opportunity allocation
            eo = fa.equal_opportunity_thresholds(val, pv, 0.10)
            r, f = evaluate("E. C + equal-opportunity call allocation (age × deprivation)", test, p,
                            fa.apply_thresholds(test, eo))
            rows.append(r)
            fairs[r["model"]] = f
            log(f"  {r['model']}: DNAs reached {r['dnas_reached_at_threshold']:.1%} at {r['flagged_at_threshold']:.1%} "
                f"flagged, review {r['groups_review']}, recall ratios {r['recall_ratio_min']:.2f}–{r['recall_ratio_max']:.2f}")
    return pd.DataFrame(rows), fairs
