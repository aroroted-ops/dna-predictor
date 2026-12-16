"""Phase 3 orchestration: train → evaluate → fairness → SHAP → score → save → report."""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from dna.db import Warehouse
from dna.model import data as dd
from dna.model import explain as ex
from dna.model import fairness as fa
from dna.model import metrics as mt
from dna.model import report as rp
from dna.model import train as tr


@dataclass
class ModelConfig:
    db_url: str = "sqlite:///data/dna_warehouse.db"
    model_dir: str = "models"
    report_dir: str = "reports/model"
    flag_share: float = 0.10      # clinic capacity: phone the top 10% highest-risk appointments
    medium_share: float = 0.15    # next 15% get an extra reminder
    exclude: list = field(default_factory=lambda: list(dd.DEFAULT_EXCLUDE))
    cost_per_dna_gbp: float = 160.0        # placeholder; replace with the trust's reference cost
    intervention_effect: float = 0.25      # ASSUMPTION: share of flagged DNAs prevented by a call
    grid: dict | None = None               # override the LightGBM grid (tests use a tiny one)
    run_ablation: bool = True
    monotone: bool = True           # risk never falls as past DNAs / clinic DNA rate rise
    equal_opportunity: bool = False  # per-group call thresholds (age x deprivation): a governance choice
    truth_path: str = "data/truth/appointments_truth.csv"  # synthetic data only
    extra_dbs: list = field(default_factory=list)  # more warehouses to train on (e.g. a new site's data)


ACTIONS_LATE = {
    "High": "Phone: advise arriving 15 min early; give travel and parking info",
    "Medium": "Send a reminder with travel and parking info; ask to arrive 15 min early",
}
ACTIONS = {
    "High": "Phone the patient to confirm; offer to rebook or switch to telephone/video",
    "Medium": "Send an extra reminder (text, or letter if no mobile)",
    "Low": "Standard reminder",
}


def _ablation(train, valid, test, best_params, base_exclude, log):
    """Retrain with the best parameters on different feature sets to show what each costs."""
    variants = {
        "Production (as configured)": base_exclude,
        "Plus sex": [c for c in base_exclude if c != "sex"],
        "No age, deprivation or sex": list(set(base_exclude) | {"age_at_appointment", "deprivation_decile", "sex"}),
    }
    rows = []
    for name, exc in variants.items():
        num, cat = dd.feature_list(exc)
        m, cats, _, _ = tr.train_lightgbm(train, valid, num, cat, monotone=True,
                                          grid={k: [v] for k, v in best_params.items()
                                                if k in ("num_leaves", "min_child_samples", "learning_rate")},
                                          log=lambda *_: None)
        pv, pt = tr.predict_lgb(m, valid, num, cat, cats), tr.predict_lgb(m, test, num, cat, cats)
        thr = tr.capacity_threshold(pv, 0.10)
        s = mt.summary(test["target_dna"], pt, thr)
        f = fa.audit(test, pt, thr)
        rep = f[f["reportable"]]
        rows.append({"variant": name, "roc_auc": s["roc_auc"], "pr_auc": s["pr_auc"],
                     "top_recall": s["top_recall"], "reviews": int(rep["status"].str.startswith("REVIEW").sum()),
                     "min_recall_ratio": rep["recall_ratio"].min(), "max_recall_ratio": rep["recall_ratio"].max(),
                     "worst_calib": rep["calib_ratio"].sub(1).abs().max() + 1})
        log(f"    {name:30s} AUC {s['roc_auc']:.4f}  reviews {rows[-1]['reviews']}")
    return pd.DataFrame(rows)


def run(cfg: ModelConfig, log=print) -> dict:
    t0 = time.time()
    version = "dna-lgbm-" + datetime.now().strftime("%Y%m%d-%H%M%S")
    log(f"model {version}")
    df = dd.load(cfg.db_url, cfg.extra_dbs)
    if "exclude_from_training" in df:  # incident days (snow, outages...) are not patient behaviour
        n_ex = int(df["exclude_from_training"].fillna(0).astype(int).sum())
        if n_ex:
            log(f"  excluding {n_ex:,} appointments on incident days")
        df = df[df["exclude_from_training"].fillna(0).astype(int) == 0]
    train, valid, test = (df[df["dataset_split"] == s].copy() for s in ("train", "valid", "test"))
    log(f"  rows: train {len(train):,} | valid {len(valid):,} | test {len(test):,} | DNA rate {df.target_dna.mean():.2%}")
    num, cat = dd.feature_list(cfg.exclude)
    # a feed the trust does not send (for example check-in times) leaves a feature blank everywhere:
    # leave it out rather than give the trees a column with nothing in it
    empty = [c for c in num if c in train and pd.to_numeric(train[c], errors="coerce").notna().sum() == 0]
    if empty:
        log(f"  left out (no data in training): {', '.join(empty)}")
        num = [c for c in num if c not in empty]
    y_te = test["target_dna"].to_numpy()

    # ---------------- 6. baseline, then LightGBM ----------------
    log("  baseline: logistic regression")
    base = tr.train_baseline(train, num, cat)
    pb_va = base.predict_proba(valid[num + cat])[:, 1]
    pb_te = base.predict_proba(test[num + cat])[:, 1]
    thr_b = tr.capacity_threshold(pb_va, cfg.flag_share)

    log("  LightGBM grid search (early stopping on valid)")
    model, cats, best, grid_results = tr.train_lightgbm(train, valid, num, cat, cfg.grid, log=log,
                                                        monotone=cfg.monotone)
    p_va = tr.predict_lgb(model, valid, num, cat, cats)
    p_te = tr.predict_lgb(model, test, num, cat, cats)
    # call capacity belongs to the site being scored: when other warehouses are pooled for training,
    # set the cut-offs on the main warehouse's own validation rows
    own = (valid["source"] == "main").to_numpy() if "source" in valid and cfg.extra_dbs else np.ones(len(valid), bool)
    thr = tr.capacity_threshold(p_va[own], cfg.flag_share)
    thr_med = tr.capacity_threshold(p_va[own], cfg.flag_share + cfg.medium_share)

    # ---------------- 7a. accuracy ----------------
    s_b, s_l = mt.summary(y_te, pb_te, thr_b), mt.summary(y_te, p_te, thr)
    s_b["ece"], s_l["ece"] = mt.expected_calibration_error(y_te, pb_te), mt.expected_calibration_error(y_te, p_te)
    metrics_tab = pd.DataFrame([{"model": "Logistic regression (baseline)", **s_b}, {"model": "LightGBM", **s_l}])
    calib = mt.calibration_table(y_te, p_te)
    curves = {"LightGBM": mt.capacity_curve(y_te, p_te), "Baseline": mt.capacity_curve(y_te, pb_te)}
    log(f"  test: baseline AUC {s_b['roc_auc']:.4f} | LightGBM AUC {s_l['roc_auc']:.4f}, PR-AUC {s_l['pr_auc']:.4f}, "
        f"top-{cfg.flag_share:.0%} recall {s_l['top_recall']:.1%}, precision {s_l['top_precision']:.1%}")

    # synthetic only: how close are we to the best achievable? (true probabilities from the generator)
    oracle = None
    truth = Path(cfg.truth_path)
    if truth.exists():
        from sklearn.metrics import roc_auc_score
        tp = test[["appointment_id", "target_dna"]].merge(pd.read_csv(truth), on="appointment_id")
        if len(tp) == len(test):
            oracle = roc_auc_score(tp["target_dna"], tp["true_p_dna"])
            log(f"  synthetic ceiling: ROC AUC using the generator's true probabilities = {oracle:.4f}")

    # ---------------- 7b. fairness ----------------
    log("  fairness audit (test set)")
    eo = fa.equal_opportunity_thresholds(valid[own], p_va[own], cfg.flag_share) if cfg.equal_opportunity else None
    if eo:
        log(f"  equal-opportunity allocation on: common recall target {eo['target_recall']:.1%}")
    fair = fa.audit(test, p_te, fa.apply_thresholds(test, eo) if eo else thr)
    n_review = int(fair.loc[fair["reportable"], "status"].str.startswith("REVIEW").sum())
    ablation = _ablation(train, valid, test, best, cfg.exclude, log) if cfg.run_ablation else pd.DataFrame()

    # ---------------- 8. SHAP + scoring every appointment ----------------
    log("  SHAP explanations")
    shap_all = ex.shap_values(model, df, num, cat, cats)
    p_all = 1 / (1 + np.exp(-shap_all.sum(axis=1)))  # SHAP values add up exactly to the model's log-odds
    reasons = ex.top_reasons(df, shap_all.drop(columns="_base"))
    imp = ex.global_importance(shap_all.loc[test.index])

    band = np.where(p_all >= thr, "High", np.where(p_all >= thr_med, "Medium", "Low"))
    from dna.scoring import history_floor
    band = np.where(history_floor(df), "High", band)   # same rule as live scoring
    preds = pd.DataFrame({
        "appointment_id": df["appointment_id"], "model_version": version,
        "scored_at": pd.Timestamp.now().floor("s"), "dataset_split": df["dataset_split"],
        "risk_score": np.round(p_all, 5), "risk_band": band, "flagged": (band == "High").astype(int),
        "suggested_action": np.where(df.get("prior_turned_away", pd.Series(0, index=df.index)).fillna(0).gt(0)
                                     & (band != "Low"), pd.Series(band, index=df.index).map(ACTIONS_LATE),
                                     pd.Series(band, index=df.index).map(ACTIONS)),
        "actual_dna": df["target_dna"],
    }).join(reasons.drop(columns="appointment_id"))

    # ---------------- value estimate (assumption-driven, refined in Phase 5) ----------------
    days = (test["appointment_datetime"].max() - test["appointment_datetime"].min()).days + 1
    caught = int(((p_te >= thr) & (y_te == 1)).sum())
    prevented = caught * cfg.intervention_effect
    value = {"test_days": days, "dnas_in_test": int(y_te.sum()), "flagged_dnas": caught,
             "prevented_assumed": prevented, "calls_needed": int((p_te >= thr).sum()),
             "saving_test_gbp": prevented * cfg.cost_per_dna_gbp,
             "saving_per_year_gbp": prevented * cfg.cost_per_dna_gbp * 365 / days}

    # ---------------- save ----------------
    out = Path(cfg.model_dir) / version
    out.mkdir(parents=True, exist_ok=True)
    model.booster_.save_model(out / "lightgbm_model.txt", num_iteration=model.best_iteration_)
    from dna.model.drift import make_profile
    bundle = {"feature_ranges": {c: (float(pd.to_numeric(train[c]).min()), float(pd.to_numeric(train[c]).max()))
                                 for c in num},
              "reference_profile": make_profile(train, num, cat),
              "version": version, "model": model, "categories": cats, "numeric": num, "categorical": cat,
              "threshold_high": thr, "threshold_medium": thr_med, "actions": ACTIONS, "eo_thresholds": eo}
    joblib.dump(bundle, out / "model.joblib")
    joblib.dump(base, out / "baseline_logreg.joblib")
    meta = {"version": version, "features": num + cat, "excluded": cfg.exclude, "best_params": best,
            "threshold_high": thr, "threshold_medium": thr_med, "flag_share": cfg.flag_share,
            "monotone": cfg.monotone, "equal_opportunity": bool(eo), "extra_dbs": cfg.extra_dbs,
            "test_metrics": {k: float(v) for k, v in s_l.items()},
            "baseline_test_metrics": {k: float(v) for k, v in s_b.items()}, "value_estimate": value}
    (out / "metadata.json").write_text(json.dumps(meta, indent=2, default=str))

    wh = Warehouse(cfg.db_url)
    wh.init_schema()
    wh.truncate("mart", "dna_predictions")  # mart holds the current model's scores; history is in audit.model_runs
    wh.execute(f"DELETE FROM {wh.fq('mart', 'fairness_metrics')} WHERE model_version = :v", v=version)  # table name from fq() allow-list; values are bound parameters  # nosec B608
    # each warehouse holds its own scores: pooled sources can reuse appointment IDs
    wh.write(preds[df["source"].eq("main").to_numpy()] if "source" in df else preds, "mart", "dna_predictions")
    wh.write(fair.rename(columns={"group": "group_name"}).assign(model_version=version), "mart", "fairness_metrics")
    wh.write(pd.DataFrame([{
        "model_version": version, "trained_at": pd.Timestamp.now().floor("s"), "algorithm": "LightGBM",
        "features": ",".join(num + cat), "params": json.dumps(best, default=str), "threshold": thr,
        "flag_share": cfg.flag_share, "test_roc_auc": s_l["roc_auc"], "test_pr_auc": s_l["pr_auc"],
        "test_brier": s_l["brier"], "test_recall": s_l["top_recall"], "test_precision": s_l["top_precision"],
        "baseline_roc_auc": s_b["roc_auc"], "fairness_review_count": n_review, "artifact_path": str(out)}]),
        "audit", "model_runs")

    # ---------------- report ----------------
    rdir = Path(cfg.report_dir) / version
    rdir.mkdir(parents=True, exist_ok=True)
    rp.capacity_chart(curves, rdir / "capacity_curve.png")
    rp.calibration_chart(calib, rdir / "calibration.png")
    rp.importance_chart(imp, rdir / "shap_importance.png")
    rp.dependence_chart(test, shap_all.loc[test.index], rdir / "shap_drivers.png")
    rp.fairness_chart(fair, rdir / "fairness.png")
    test["_p"] = p_te
    high = preds.loc[test.index][preds.loc[test.index, "risk_band"] == "High"].sort_values("risk_score",
                                                                                          ascending=False)
    examples = high.iloc[np.unique(np.linspace(0, max(len(high) - 1, 0), 6).astype(int))[:6]] if len(high) else high
    (rdir / "model_report.md").write_text(_report_md(version, cfg, best, grid_results, metrics_tab, calib, fair,
                                                     ablation, imp, value, examples, test, len(train), len(valid), oracle),
                                          encoding="utf-8")
    pd.DataFrame(grid_results).to_csv(rdir / "grid_search.csv", index=False)
    imp.to_csv(rdir / "shap_importance.csv", index=False)
    fair.to_csv(rdir / "fairness_metrics.csv", index=False)
    log(f"  fairness: {n_review} group(s) need review | report: {rdir / 'model_report.md'}")
    log(f"  done in {time.time() - t0:.0f}s")
    return {"version": version, "test": s_l, "baseline": s_b, "fairness": fair, "ablation": ablation,
            "value": value, "report": str(rdir / "model_report.md"), "model_dir": str(out)}


def _report_md(version, cfg, best, grid, mtab, calib, fair, abl, imp, value, ex_rows, test, n_tr, n_va,
               oracle=None) -> str:
    cap = mt.capacity_curve(test["target_dna"].to_numpy(), test["_p"].to_numpy(), [cfg.flag_share])
    cap_at = float(cap["dnas_reached"].iloc[0])
    lgb_row, base_row = mtab.iloc[1], mtab.iloc[0]
    rep = fair[fair["reportable"]]
    reviews = rep[rep["status"].str.startswith("REVIEW")]
    s = [f"# DNA risk model report: `{version}`\n",
         "All results are on **synthetic data**. They show the method works end to end. They are not evidence "
         "of performance at a real trust; the model must be retrained and re-audited on the partner trust's data.\n",
         "## Summary\n",
         f"- **LightGBM test ROC AUC {lgb_row.roc_auc:.3f}** (baseline logistic regression {base_row.roc_auc:.3f}). "
         f"PR AUC {lgb_row.pr_auc:.3f} against a {lgb_row.dna_rate:.1%} base rate."
         + (f" **Context:** even a perfect model that knew each synthetic patient's hidden tendency to miss "
            f"appointments would only reach {oracle:.3f}. Missing appointments is partly random, so the realistic "
            f"target here is to rank well, not to predict each one." if oracle else "")
         + (" The baseline is almost as good because the synthetic data was generated from an additive "
            "(logistic-style) process, which suits logistic regression. On real data, interactions between factors may give "
            "LightGBM a clearer lead. Both are kept, and the choice is re-made on the trust's data."
            if lgb_row.roc_auc - base_row.roc_auc < 0.01 else ""),
         f"- Calling the **top {cfg.flag_share:.0%}** highest-risk appointments reaches **{cap_at:.0%} of missed "
         f"appointments**, against {cfg.flag_share:.0%} if they were chosen at random. In live use the threshold is "
         f"fixed in advance (set on validation data). On the test period it flagged {lgb_row.top_flag_rate:.1%} of "
         f"appointments, reaching {lgb_row.top_recall:.0%} of DNAs with {lgb_row.top_precision:.0%} precision "
         f"({lgb_row.lift:.1f}× the base rate). The flag rate drifts when the DNA rate changes, so the threshold "
         f"should be reset monthly.",
         f"- Calibration: mean absolute gap between predicted and actual risk is {lgb_row.ece * 100:.2f} "
         f"percentage points. A 20% risk score means about 20%.",
         f"- Fairness: {len(rep)} groups audited. **Calibration passes for {int(rep.calib_ratio.between(fa.LOW, fa.HIGH).sum())} of {len(rep)}.** "
         f"{len(reviews)} have a statistically clear recall gap (REVIEW) and "
         f"{int(rep.status.str.startswith('WATCH').sum())} have a possible gap that is not statistically clear (WATCH). Details below.",
         f"- Illustrative value: if a phone call prevents {cfg.intervention_effect:.0%} of flagged DNAs "
         f"(**an assumption**) at £{cfg.cost_per_dna_gbp:.0f} each, that is about **£{value['saving_per_year_gbp']:,.0f} a year** "
         f"for this synthetic trust's volume, from about {value['calls_needed'] * 365 / value['test_days']:,.0f} "
         f"calls a year. Phase 5 replaces these assumptions.\n",
         "## Data and method\n",
         f"- Time-based split: train {n_tr:,}, validation {n_va:,}, test {len(test):,} appointments (test = latest "
         f"{test.appointment_datetime.min():%d %b %Y}–{test.appointment_datetime.max():%d %b %Y}).",
         "- Features are known 7 days before the appointment (no leakage; see Phase 2).",
         f"- Excluded from the model: `ethnic_category` (audit only), `reminder_delivered` (happens after the "
         f"prediction), and `{', '.join(cfg.exclude)}` (protected characteristic, negligible gain; see the ablation).",
         f"- LightGBM chosen by validation log loss from a {len(grid)}-candidate grid: `{json.dumps({k: best[k] for k in ('num_leaves', 'min_child_samples', 'learning_rate')})}`, "
         f"{best['best_iteration']} trees.",
         f"- Operating point: the validation-set threshold that flags {cfg.flag_share:.0%} (High) and the next "
         f"{cfg.medium_share:.0%} (Medium). This matches clinic capacity rather than a 0.5 cut-off, which would flag almost no one.\n",
         "## 6–7. Accuracy (test set)\n",
         rp.table(mtab, {"model": "Model", "roc_auc": "ROC AUC", "pr_auc": "PR AUC", "brier": "Brier",
                         "ece": "Calib. error", "top_flag_rate": "Flagged", "top_recall": "DNAs reached",
                         "top_precision": "Precision", "lift": "Lift"}).replace("| nan", "| –"),
         "![Capacity curve](capacity_curve.png)\n",
         "![Calibration](calibration.png)\n",
         "## 7. Fairness audit (test set, at the operating threshold)\n",
         "**How to read this.** Groups with higher real DNA rates will be flagged more often. On its own that is "
         "expected and not unfair. The two tests applied to each group are:",
         "1. **Calibration**: predicted ÷ actual DNA rate must be within 0.8–1.25. This checks that a score means the same thing for everyone.",
         "2. **Equal opportunity**: the share of the group's DNAs that get flagged, compared with all patients, must be within 0.8–1.25 (the four-fifths convention).\n",
         "![Fairness](fairness.png)\n",
         rp.table(rep, {"dimension": "Dimension", "group": "Group", "n": "Appts", "dna_rate": "DNA rate",
                        "flag_rate": "Flagged", "recall": "DNAs found", "fpr": "Attenders flagged",
                        "precision": "Precision", "calib_ratio": "Calib.", "recall_ratio": "Recall ratio",
                        "status": "Status"}).replace("| age_band |", "| Age |").replace(
                            "| deprivation_quintile |", "| Deprivation |").replace("| sex_group |", "| Sex |").replace(
                            "| ethnic_group |", "| Ethnic group |"),
         ]
    if len(reviews):
        calib_bad = reviews[reviews["status"].str.contains("calibration")]
        s.append("**Findings needing review.**\n")
        # overall recall is the same for every row (recall / recall_ratio); take it from a row where the
        # ratio is not zero, so a group with no DNAs flagged cannot cause a division by zero
        nz = fair[fair["recall_ratio"] > 0]
        overall_recall = float((nz["recall"] / nz["recall_ratio"]).iloc[0]) if len(nz) else 0.0
        for _, r in reviews.iterrows():
            s.append(f"- *{fa.AUDIT_DIMENSIONS.get(r['dimension'], r['dimension'])}: {r['group']}*: {r['status'][8:]}. "
                     f"{r['recall']:.0%} of this group's DNAs are flagged, against {overall_recall:.0%} overall "
                     f"(ratio {r.recall_ratio:.2f}, 95% CI {r.recall_ratio_lo:.2f}–{r.recall_ratio_hi:.2f}). "
                     f"Real DNA rate {r.dna_rate:.1%}, calibration {r.calib_ratio:.2f}.")
        watch = rep[rep["status"].str.startswith("WATCH")]
        if len(watch):
            s.append("\n*Watch list* (the point estimate is outside the band, but the 95% confidence interval still reaches into it): "
                     + "; ".join(f"{fa.AUDIT_DIMENSIONS.get(r['dimension'])}: {r['group']} (ratio {r.recall_ratio:.2f}, "
                                 f"CI {r.recall_ratio_lo:.2f}–{r.recall_ratio_hi:.2f}, {r.dnas} DNAs)"
                                 for _, r in watch.iterrows()) + ".")
        s.append("")
        if len(calib_bad):
            s.append("**Calibration is outside the band for at least one group. Investigate before any use.**\n")
        else:
            s.append("**Interpretation.** Calibration passes for every group, so the scores are not biased "
                     "for or against anyone: a 20% score means about 20% whatever the patient's age or area. The recall gaps "
                     "come from applying one capacity threshold to groups whose real DNA rates differ. Groups that miss "
                     "more appointments (younger adults, the most deprived areas) get more of the calls, and groups that "
                     "miss fewer (65–79, least deprived) get fewer. Because the action is supportive (a call or an "
                     "extra reminder), this directs help to the groups that need it most. That is defensible "
                     "(proportionate universalism), but it is a choice the partner trust should make on purpose.\n")
        s.append("**Mitigation options** (a governance decision for the partner trust, not a modelling default):\n"
                 "1. Keep the score for supportive actions only, so being flagged is a benefit and never a penalty. "
                 "This is the current design.\n"
                 "2. If equal opportunity is required, give each group its own share of the call capacity so each "
                 "group's DNAs are reached at a similar rate. This trades a few percentage points of overall DNAs reached for parity.\n"
                 "3. Monitor these ratios monthly on live data (`mart.fairness_metrics` feeds the dashboard).\n")
    if len(abl):
        prod, noage = abl.iloc[0], abl.iloc[-1]
        spread = lambda r: r.max_recall_ratio - r.min_recall_ratio  # noqa: E731
        s += ["### Ablation: what does each sensitive feature buy?\n",
              rp.table(abl, {"variant": "Feature set", "roc_auc": "ROC AUC", "pr_auc": "PR AUC",
                             "top_recall": "DNAs reached (top 10%)", "reviews": "Groups to review",
                             "min_recall_ratio": "Lowest recall ratio", "max_recall_ratio": "Highest recall ratio"}),
              f"Adding sex changes ROC AUC by {abl.iloc[1].roc_auc - prod.roc_auc:+.3f}, so it stays out. "
              f"Removing age and deprivation changes ROC AUC by {noage.roc_auc - prod.roc_auc:+.3f} and DNAs reached "
              f"by {(noage.top_recall - prod.top_recall) * 100:+.1f} points. It "
              + ("narrows" if spread(noage) < spread(prod) else "does not narrow")
              + f" the recall spread ({spread(prod):.2f} → {spread(noage):.2f}) but does not close it, "
              "because history features carry much of the same signal. This is a genuine trade-off. The production "
              "model keeps age and deprivation for accuracy and relies on supportive-only use plus monitoring. A trust "
              "that values parity more can run `python run_model.py train --exclude sex age_at_appointment "
              "deprivation_decile`.\n"]
    s += ["## 8. Explanations (SHAP)\n",
          "SHAP values come from LightGBM's exact TreeSHAP. For each appointment they add up to the model's "
          "log-odds score, so every reason shown is a true share of that score, not an approximation.\n",
          "![Global importance](shap_importance.png)\n",
          "![Key drivers](shap_drivers.png)\n",
          "**Staff-facing reasons.** Related features are pooled (for example, past DNAs, past DNA rate and "
          "time since last visit become one *history* reason), and the top 3 positive reasons are written in "
          "plain English. Age and deprivation contributions are pooled into a neutral *patient and area "
          "profile* reason. Staff see actionable factors, not demographic labels; the full SHAP values remain "
          "available for audit.\n",
          "Examples from the test set (High band):\n",
          "| Risk | Reasons | Suggested action |\n|---|---|---|"]
    for _, r in ex_rows.iterrows():
        s.append(f"| {r.risk_score:.0%} | {r.reason_text} | {r.suggested_action} |")
    s += ["\n## Intended use and limits\n",
          "- **Use:** prioritise supportive contact (calls, extra reminders, offering phone/video or a better time) "
          "for appointments at high risk of being missed.",
          "- **Do not use** to deny, delay or deprioritise care. Do not overbook individual high-risk patients' "
          "slots. If overbooking is considered, base it on a clinic's total expected DNAs, and only with clinical "
          "agreement.",
          "- The score is a probability, not a judgement about the patient.",
          "- Re-validate on the partner trust's data before go-live. Monitor accuracy and the fairness ratios monthly, and retrain "
          "if ROC AUC falls by more than 0.03 or any group leaves the 0.8–1.25 band.\n"]
    return "\n".join(s)


def LOW_OK(r) -> bool:
    return fa.LOW <= r["calib_ratio"] <= fa.HIGH
