"""Monthly drift check: is the model still fit for the data it is now scoring?

    python run_model.py drift --target-db sqlite:///data/validation/02_distribution_drift.db

It compares the new data with the training data (the reference profile saved in the model bundle)
and checks the model's performance on the new data, where outcomes are known:

    PSI per feature     population stability index. Under 0.10 stable, 0.10–0.25 watch, over 0.25 shifted
    unseen categories   specialty/site/medium codes the model never saw
    calibration gap     mean predicted risk minus actual DNA rate, in percentage points
    ROC AUC             compared with the model's own test AUC
    fairness            the Phase 3 audit recomputed on the new population

Verdict: RETRAIN if calibration is off by more than 5 points, AUC has dropped by more than 0.03,
more than 5% of rows have an unseen category, or a top-5 feature has PSI > 0.25. WATCH if any
feature has PSI > 0.10. Otherwise OK.
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from dna.db import Warehouse
from dna.model import data as dd
from dna.model import fairness as fa
from dna.model import metrics as mt

EPS = 1e-4


def make_profile(df: pd.DataFrame, num: list[str], cat: list[str]) -> dict:
    prof = {"numeric": {}, "categorical": {}, "n": len(df), "dna_rate": float(df["target_dna"].mean()),
            "reminder_share": float(df["reminder_delivered"].mean()) if "reminder_delivered" in df else None}
    for c in num:
        v = pd.to_numeric(df[c], errors="coerce")
        edges = np.unique(np.nanquantile(v, np.linspace(0.1, 0.9, 9))).tolist()
        prof["numeric"][c] = {"edges": edges, "props": _num_props(v, edges)}
    for c in cat:
        prof["categorical"][c] = df[c].astype(str).value_counts(normalize=True).to_dict()
    return prof


def _num_props(v: pd.Series, edges: list) -> list:
    bins = np.digitize(v.fillna(-1e18), edges)  # missing values fall in the first bin
    return (np.bincount(bins, minlength=len(edges) + 1) / max(len(v), 1)).tolist()


def psi(ref: np.ndarray, new: np.ndarray) -> float:
    ref, new = np.clip(np.asarray(ref, float), EPS, None), np.clip(np.asarray(new, float), EPS, None)
    return float(np.sum((new - ref) * np.log(new / ref)))


def drift_check(target_db: str, model_dir: str | Path, reference_db: str = "sqlite:///data/dna_warehouse.db",
                report_dir: str | Path | None = "reports/drift") -> dict:
    model_dir = Path(model_dir)
    b = joblib.load(model_dir / "model.joblib")
    meta = json.loads((model_dir / "metadata.json").read_text())
    num, cat = b["numeric"], b["categorical"]

    prof = b.get("reference_profile")
    if prof is None:  # older bundles: rebuild the profile from the training warehouse
        ref = dd.prepare(Warehouse(reference_db).read("mart", "dna_features"))
        prof = make_profile(ref[ref["dataset_split"] == "train"], num, cat)

    new = Warehouse(target_db).read("mart", "dna_features")
    if "exclude_from_training" in new:
        new = new[pd.to_numeric(new["exclude_from_training"]).fillna(0) == 0]
    new = dd.prepare(new)

    out_psi = {}
    for c, p in prof["numeric"].items():
        if c in new:
            out_psi[c] = psi(p["props"], _num_props(pd.to_numeric(new[c], errors="coerce"), p["edges"]))
    unseen = {}
    for c, p in prof["categorical"].items():
        if c not in new:
            continue
        vc = new[c].astype(str).value_counts(normalize=True)
        keys = sorted(set(p) | set(vc.index))
        out_psi[c] = psi([p.get(k, 0) for k in keys], [vc.get(k, 0) for k in keys])
        known = set(b["categories"].get(c, p.keys()))
        u = sorted(set(vc.index) - known)
        if u:
            unseen[c] = u
    unseen_share = float(np.mean(np.column_stack([~new[c].astype(str).isin(set(b["categories"][c]))
                                                  for c in cat]).any(axis=1))) if cat else 0.0

    from dna.scoring import score_features
    sc = score_features(b, new)
    y, p = new["target_dna"].to_numpy(), sc["risk_score"].to_numpy()
    auc = roc_auc_score(y, p) if 0 < y.sum() < len(y) else float("nan")
    ref_auc = meta["test_metrics"]["roc_auc"]
    gap = (p.mean() - y.mean()) * 100
    fair = fa.audit(new, p, b["threshold_high"])
    rep = fair[fair["reportable"]]

    imp_top = []
    imp_file = next(iter(sorted(Path("reports/model").glob(f"{model_dir.name}/shap_importance.csv"))), None)
    if imp_file:
        imp_top = pd.read_csv(imp_file)["feature"].head(5).tolist()
    top = imp_top or ["prior_dna_rate", "deprivation_decile", "age_at_appointment", "lead_time_days",
                      "treatment_function_code"]
    reasons = []
    if abs(gap) > 5:
        reasons.append(f"calibration off by {gap:+.1f} points")
    if ref_auc - auc > 0.03:
        reasons.append(f"ROC AUC fell from {ref_auc:.3f} to {auc:.3f}")
    if unseen_share > 0.05:
        reasons.append(f"{unseen_share:.0%} of appointments have a category the model never saw")
    shifted = [c for c in top if out_psi.get(c, 0) > 0.25]
    if shifted:
        reasons.append("key features shifted: " + ", ".join(shifted))
    verdict = "RETRAIN" if reasons else ("WATCH" if any(v > 0.10 for v in out_psi.values()) else "OK")

    res = {
        "checked_at": datetime.now().isoformat(timespec="seconds"), "model_version": b["version"],
        "target_db": target_db, "rows": int(len(new)), "verdict": verdict, "reasons": reasons,
        "dna_rate_ref": prof["dna_rate"], "dna_rate_new": float(y.mean()), "mean_predicted": float(p.mean()),
        "calibration_gap_points": float(gap), "ece_points": mt.expected_calibration_error(y, p) * 100,
        "roc_auc_ref": ref_auc, "roc_auc_new": float(auc),
        "psi": {k: round(v, 4) for k, v in sorted(out_psi.items(), key=lambda kv: -kv[1])},
        "unseen_categories": unseen, "unseen_share": unseen_share,
        "reminder_share_ref": prof.get("reminder_share"), "reminder_share_new": float(new["reminder_delivered"].mean()),
        "fairness_recomputed": True, "fairness_groups": int(len(rep)),
        "fairness_calibration_fails": int((~rep["calib_ratio"].between(fa.LOW, fa.HIGH)).sum()),
        "fairness_reviews": int(rep["status"].str.startswith("REVIEW").sum()),
    }
    if report_dir:
        _write(res, fair, Path(report_dir))
    return res


def _write(r: dict, fair: pd.DataFrame, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    stem = f"drift_{Path(r['target_db'].split('///')[-1]).stem}_{r['checked_at'][:10]}"
    (out / f"{stem}.json").write_text(json.dumps(r, indent=2, default=str))
    band = lambda v: "shifted" if v > 0.25 else ("watch" if v > 0.10 else "stable")  # noqa: E731
    lines = [f"# Drift check: {r['verdict']}\n",
             f"Model `{r['model_version']}` on `{r['target_db']}` ({r['rows']:,} appointments with outcomes).\n",
             ("**Why:** " + "; ".join(r["reasons"]) + "\n") if r["reasons"] else "",
             "| Measure | Training | New data |", "|---|---:|---:|",
             f"| DNA rate | {r['dna_rate_ref']:.1%} | {r['dna_rate_new']:.1%} |",
             f"| Mean predicted risk | – | {r['mean_predicted']:.1%} |",
             f"| Calibration gap | – | {r['calibration_gap_points']:+.1f} points |",
             f"| ROC AUC | {r['roc_auc_ref']:.3f} | {r['roc_auc_new']:.3f} |",
             f"| Reminder delivered | {r['reminder_share_ref']:.0%} | {r['reminder_share_new']:.0%} |",
             f"| Rows with an unseen category | 0% | {r['unseen_share']:.0%} |", "",
             "**Unseen categories:** " + ("; ".join(f"{k}: {', '.join(v)}" for k, v in r["unseen_categories"].items()) or "none"),
             "", "| Feature | PSI | |", "|---|---:|---|"]
    lines += [f"| {k} | {v:.3f} | {band(v)} |" for k, v in r["psi"].items()]
    lines += ["", f"Fairness recomputed on the new population: {r['fairness_groups']} groups, "
                  f"{r['fairness_calibration_fails']} outside the calibration band, {r['fairness_reviews']} with a clear recall gap."]
    (out / f"{stem}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    fair.to_csv(out / f"{stem}_fairness.csv", index=False)
