"""Value case: what the DNA predictor is worth to a trust, from held-out predictions.

Method (all from the model's test period, which it never trained on):

    High band   phoned:  averted DNAs = actual DNAs in High band x reach_rate x call_effect
    Medium band texted:  averted DNAs = actual DNAs in Medium band (with a mobile) x extra_reminder_effect
    slots recovered      = averted x (attend_share + (1 - attend_share) x slot_refill_rate)
    value (GBP)          = slots recovered x cost_per_dna   (productive capacity, not cash; see note)
    clinic hours         = slots recovered x average slot length of those DNAs
    costs                = staff call time + texts above the free allowance + licence (+ one-off implementation)

Everything is annualised from the test period. The model's own contribution is shown separately:
the same number of calls made to randomly chosen patients would reach far fewer DNAs.

Note for funders: a prevented DNA frees clinic capacity (more patients seen from the waiting list).
It is only a cash saving if the trust reduces paid capacity, which it usually won't.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from dna.db import Warehouse

ROOT = Path(__file__).resolve().parents[3]
SCENARIOS = ["conservative", "central", "optimistic"]
TYPICAL_TRUST_DNAS = 52_700  # average DNAs per NHS trust per year, 2023 (Esendex FOI of 144 trusts)


def load_assumptions(path: Path = ROOT / "config" / "value_assumptions.csv") -> pd.DataFrame:
    return pd.read_csv(path).set_index("key")


def held_out(db_url: str) -> pd.DataFrame:
    """Held-out (test) predictions joined to the features needed for the value model."""
    wh = Warehouse(db_url)
    p = wh.query("SELECT p.appointment_id, p.risk_score, p.risk_band, p.actual_dna, p.dataset_split, "  # table name from fq() allow-list; values are bound parameters  # nosec B608
                 "f.appointment_datetime, f.slot_minutes, f.has_mobile, f.clinic_code, f.treatment_function_code "
                 f"FROM {wh.fq('mart', 'dna_predictions')} p JOIN {wh.fq('mart', 'dna_features')} f "
                 "ON f.appointment_id = p.appointment_id WHERE p.dataset_split = 'test'")
    p["appointment_datetime"] = pd.to_datetime(p["appointment_datetime"])
    for c in ("risk_score", "actual_dna", "slot_minutes", "has_mobile"):
        p[c] = pd.to_numeric(p[c])
    return p


def break_even_risk(a: dict) -> float:
    """Risk above which a phone call (on top of the extra text the patient already gets) is worth its cost."""
    cost_call = a["call_attempts"] * a["call_minutes"] / 60 * a["staff_cost_per_hour"]
    recover = a["attend_share"] + (1 - a["attend_share"]) * a["slot_refill_rate"]
    extra = a["reach_rate"] * a["call_effect"] * (1 - a["extra_reminder_effect"])
    return cost_call / (extra * recover * a["cost_per_dna_gbp"])


def compute(t: pd.DataFrame, a: dict, scale_to_dnas: float | None = None, policy: str = "value") -> dict:
    """One scenario. `a` maps assumption key -> value. Returns annual figures.

    policy="value" (recommended): every High and Medium patient with a mobile gets the extra text; High-band
        patients are also phoned when their risk is above the break-even risk for a call on top of the text.
    policy="capacity" (the Phase 4 screen's default): phone the High band, text the Medium band.
    """
    days = (t["appointment_datetime"].max() - t["appointment_datetime"].min()).days + 1
    yr = 365 / days
    mobile = t["has_mobile"].fillna(1) == 1
    if policy == "value":
        call_mask = (t["risk_band"] == "High") & (t["risk_score"] >= break_even_risk(a))
        text_mask = t["risk_band"].isin(["High", "Medium"]) & mobile
        call_extra = a["reach_rate"] * a["call_effect"] * (1 - a["extra_reminder_effect"])  # beyond the text
    else:
        call_mask = t["risk_band"] == "High"
        text_mask = (t["risk_band"] == "Medium") & mobile
        call_extra = a["reach_rate"] * a["call_effect"]
    hi, med_mobile = t[call_mask], t[text_mask]
    dnas_total = t["actual_dna"].sum() * yr
    k = (scale_to_dnas / dnas_total) if scale_to_dnas else 1.0  # volume scaling to another trust size

    dnas_high = hi["actual_dna"].sum() * yr * k
    dnas_med = med_mobile["actual_dna"].sum() * yr * k
    averted_call = dnas_high * call_extra
    averted_sms = dnas_med * a["extra_reminder_effect"]
    averted = averted_call + averted_sms
    recover = a["attend_share"] + (1 - a["attend_share"]) * a["slot_refill_rate"]
    slots = averted * recover
    slot_min = t.loc[t["actual_dna"] == 1, "slot_minutes"].mean()
    benefit = slots * a["cost_per_dna_gbp"]

    calls = len(hi) * yr * k
    call_cost = calls * a["call_attempts"] * a["call_minutes"] / 60 * a["staff_cost_per_hour"]
    texts = len(med_mobile) * yr * k
    sms_cost = max(0.0, texts - a["sms_free_allowance"]) * a["sms_cost_gbp"]
    running = call_cost + sms_cost + a["licence_gbp_per_year"]
    net = benefit - running

    # what the model adds: same calls to random patients reach (calls x base DNA rate) DNAs
    base_rate = t["actual_dna"].mean()
    random_dnas_reached = calls * base_rate
    lift = dnas_high / random_dnas_reached if random_dnas_reached else np.nan
    random_benefit = random_dnas_reached * call_extra * recover * a["cost_per_dna_gbp"]

    r = a["discount_rate"]
    cash = [-a["implementation_gbp"]] + [net] * 3
    npv = sum(c / (1 + r) ** i for i, c in enumerate(cash))
    return {
        "appointments_per_year": len(t) * yr * k, "dnas_per_year": dnas_total * k,
        "high_band_appointments": calls, "dnas_in_high_band": dnas_high, "medium_texts": texts,
        "share_of_dnas_in_high_band": dnas_high / (dnas_total * k),
        "dnas_averted": averted, "dnas_averted_by_calls": averted_call, "dnas_averted_by_texts": averted_sms,
        "dna_rate_before": base_rate, "dna_rate_after": base_rate * (1 - averted / (dnas_total * k)),
        "slots_recovered": slots, "clinic_hours_recovered": slots * slot_min / 60,
        "benefit_gbp": benefit, "call_staff_cost_gbp": call_cost, "sms_cost_gbp": sms_cost,
        "licence_gbp": a["licence_gbp_per_year"], "running_cost_gbp": running,
        "implementation_gbp": a["implementation_gbp"], "net_benefit_per_year_gbp": net,
        "year1_net_gbp": net - a["implementation_gbp"],
        "roi_steady_state": net / running if running else np.nan,
        "roi_year1": (benefit - running - a["implementation_gbp"]) / (running + a["implementation_gbp"]),
        "benefit_cost_ratio": benefit / running if running else np.nan,
        "payback_months": (a["implementation_gbp"] / (net / 12)) if net > 0 else np.nan,
        "npv_3yr_gbp": npv, "staff_hours_on_calls": calls * a["call_attempts"] * a["call_minutes"] / 60,
        "model_lift_vs_random": lift, "random_targeting_benefit_gbp": random_benefit,
        "benefit_from_targeting_gbp": benefit - averted_sms * recover * a["cost_per_dna_gbp"] - random_benefit,
        # highest annual licence at which the trust still breaks even (before implementation)
        "max_affordable_licence_gbp": benefit - call_cost - sms_cost,
        "break_even_risk": break_even_risk(a), "policy": policy,
    }


def run(db_url: str = "sqlite:///data/dna_warehouse.db", out_dir: str | Path = "reports/value") -> dict:
    t = held_out(db_url)
    A = load_assumptions()
    scen = {s: A[s].astype(float).to_dict() for s in SCENARIOS}
    res = {s: compute(t, scen[s], policy="capacity") for s in SCENARIOS}
    typical = {s: compute(t, scen[s], TYPICAL_TRUST_DNAS, policy="capacity") for s in SCENARIOS}
    value_policy = {s: compute(t, scen[s], policy="value") for s in SCENARIOS}
    value_policy_typical = {s: compute(t, scen[s], TYPICAL_TRUST_DNAS, policy="value") for s in SCENARIOS}

    # one-at-a-time sensitivity on 3-year NPV (central, typical trust, recommended value policy)
    sens = []
    for k in A.index:
        lo, hi = float(A.loc[k, "conservative"]), float(A.loc[k, "optimistic"])
        if lo == hi:
            continue
        v_lo = compute(t, {**scen["central"], k: lo}, TYPICAL_TRUST_DNAS, policy="value")["npv_3yr_gbp"]
        v_hi = compute(t, {**scen["central"], k: hi}, TYPICAL_TRUST_DNAS, policy="value")["npv_3yr_gbp"]
        sens.append({"assumption": A.loc[k, "label"], "key": k, "conservative_value": lo, "optimistic_value": hi,
                     "npv_if_conservative": v_lo, "npv_if_optimistic": v_hi,
                     "npv_central": value_policy_typical["central"]["npv_3yr_gbp"], "swing": abs(v_hi - v_lo)})
    sens = pd.DataFrame(sens).sort_values("swing", ascending=False)

    # 3-year cash flow per scenario, synthetic and typical trust
    flows = []
    for label, R in (("synthetic trust", value_policy), ("typical trust", value_policy_typical)):
        for s in SCENARIOS:
            cum = 0.0
            for y in range(0, 4):
                c = -R[s]["implementation_gbp"] if y == 0 else R[s]["net_benefit_per_year_gbp"]
                cum += c
                flows.append({"trust": label, "scenario": s, "year": y, "cash_flow_gbp": c, "cumulative_gbp": cum})

    # predicted vs actual by week (held out)
    wk = t.assign(week=t["appointment_datetime"].dt.to_period("W").dt.start_time).groupby("week").agg(
        appointments=("appointment_id", "size"), predicted_dnas=("risk_score", "sum"), actual_dnas=("actual_dna", "sum"))
    band = t.groupby("risk_band").agg(appointments=("appointment_id", "size"), predicted_rate=("risk_score", "mean"),
                                      actual_rate=("actual_dna", "mean"), dnas=("actual_dna", "sum"))

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tbl = pd.DataFrame(res).T
    tbl.to_csv(out / "roi_scenarios_synthetic_trust.csv")
    pd.DataFrame(typical).T.to_csv(out / "roi_scenarios_typical_trust.csv")
    pd.DataFrame(value_policy).T.to_csv(out / "roi_scenarios_value_policy_synthetic.csv")
    pd.DataFrame(value_policy_typical).T.to_csv(out / "roi_scenarios_value_policy_typical.csv")
    sens.to_csv(out / "roi_sensitivity.csv", index=False)
    pd.DataFrame(flows).to_csv(out / "roi_cashflow.csv", index=False)
    wk.to_csv(out / "predicted_vs_actual_weekly.csv")
    band.to_csv(out / "predicted_vs_actual_by_band.csv")
    summary = {"test_period": [str(t["appointment_datetime"].min().date()), str(t["appointment_datetime"].max().date())],
               "test_appointments": int(len(t)), "synthetic": res, "typical_trust": typical,
               "value_policy_synthetic": value_policy, "value_policy_typical": value_policy_typical,
               "typical_trust_dnas": TYPICAL_TRUST_DNAS}
    (out / "roi_summary.json").write_text(json.dumps(summary, indent=2, default=float))
    return {"t": t, "res": res, "typical": typical, "value": value_policy, "value_typical": value_policy_typical,
            "sens": sens, "flows": pd.DataFrame(flows), "weekly": wk,
            "band": band, "assumptions": A}
