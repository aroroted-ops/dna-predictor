"""Phase 5 tests: value model, Power BI export and the generated TMDL/DAX. Run with:  python -m pytest -q"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dna.dashboard import tmdl  # noqa: E402
from dna.value import roi  # noqa: E402


def toy(n=2000, seed=1):
    rng = np.random.default_rng(seed)
    p = rng.beta(1.2, 14, n)
    band = np.where(p >= np.quantile(p, 0.9), "High", np.where(p >= np.quantile(p, 0.75), "Medium", "Low"))
    return pd.DataFrame({"appointment_id": [f"A{i}" for i in range(n)], "risk_score": p, "risk_band": band,
                         "actual_dna": (rng.random(n) < p).astype(int), "slot_minutes": 20,
                         "has_mobile": (rng.random(n) < 0.85).astype(int),
                         "appointment_datetime": pd.Timestamp("2026-01-01") + pd.to_timedelta(rng.integers(0, 100, n), "D")})


A = roi.load_assumptions()
CENTRAL = A["central"].astype(float).to_dict()


def test_assumptions_have_sources_and_sane_direction():
    assert A["source"].notna().all()
    for k in ("call_effect", "reach_rate", "extra_reminder_effect", "slot_refill_rate", "cost_per_dna_gbp"):
        assert A.loc[k, "conservative"] <= A.loc[k, "central"] <= A.loc[k, "optimistic"], k
    for k in ("call_minutes", "call_attempts", "staff_cost_per_hour", "licence_gbp_per_year", "implementation_gbp"):
        assert A.loc[k, "conservative"] >= A.loc[k, "central"] >= A.loc[k, "optimistic"], k


def test_value_policy_calls_only_above_break_even():
    t = toy()
    r = roi.compute(t, CENTRAL, policy="value")
    be = roi.break_even_risk(CENTRAL)
    hi = t[t.risk_band == "High"]
    days = (t.appointment_datetime.max() - t.appointment_datetime.min()).days + 1
    assert r["high_band_appointments"] == pytest.approx((hi.risk_score >= be).sum() * 365 / days)
    # at the break-even risk, one call's expected benefit equals its cost
    cost = CENTRAL["call_attempts"] * CENTRAL["call_minutes"] / 60 * CENTRAL["staff_cost_per_hour"]
    rec = CENTRAL["attend_share"] + (1 - CENTRAL["attend_share"]) * CENTRAL["slot_refill_rate"]
    extra = CENTRAL["reach_rate"] * CENTRAL["call_effect"] * (1 - CENTRAL["extra_reminder_effect"])
    assert be * extra * rec * CENTRAL["cost_per_dna_gbp"] == pytest.approx(cost)


def test_scaling_is_linear_in_volume_but_not_in_fixed_costs():
    t = toy()
    a = roi.compute(t, CENTRAL, scale_to_dnas=10_000)
    b = roi.compute(t, CENTRAL, scale_to_dnas=20_000)
    assert b["dnas_averted"] == pytest.approx(2 * a["dnas_averted"])
    assert b["benefit_gbp"] == pytest.approx(2 * a["benefit_gbp"])
    assert b["licence_gbp"] == a["licence_gbp"]


def test_npv_and_payback_consistent():
    r = roi.compute(toy(), CENTRAL, scale_to_dnas=50_000)
    n, imp = r["net_benefit_per_year_gbp"], r["implementation_gbp"]
    assert r["npv_3yr_gbp"] == pytest.approx(-imp + sum(n / 1.035 ** i for i in (1, 2, 3)))
    if n > 0:
        assert r["payback_months"] == pytest.approx(imp / (n / 12))


def test_better_targeting_beats_random():
    t = toy()
    r = roi.compute(t, CENTRAL, policy="capacity")
    assert r["model_lift_vs_random"] > 1.5


def test_every_dax_reference_resolves():
    names = {m[1] for m in tmdl.MEASURES} | {p[0] + " Value" for p in tmdl.PARAMS}
    refs = set()
    for _, _, expr, _ in tmdl.MEASURES:
        # [Measure] references are those not preceded by a table name or quote
        refs |= set(re.findall(r"(?<![\w'\]])\[([^\]]+)\]", expr))
    missing = refs - names
    assert not missing, f"DAX references with no measure: {missing}"


def test_tmdl_script_structure(tmp_path):
    d = tmp_path / "data"
    d.mkdir()
    pd.DataFrame({"appointment_id": ["A1"], "appointment_date": ["2026-01-01"], "clinic_code": ["C1"],
                  "risk_score": [0.1], "risk_band": ["High"], "actual_dna": [1], "slot_minutes": [15],
                  "has_mobile": [1], "held_out": [1]}).to_csv(d / "fact_appointment.csv", index=False)
    pd.DataFrame({"calendar_date": ["2026-01-01"], "week_start": ["2025-12-29"]}).to_csv(d / "dim_date.csv", index=False)
    pd.DataFrame({"clinic_code": ["C1"], "treatment_function_code": [100]}).to_csv(d / "dim_clinic.csv", index=False)
    tmdl.write(d, tmp_path, "C:\\X\\")
    s = (tmp_path / "model.tmdl").read_text()
    assert s.startswith("createOrReplace\n")
    assert "\tpartition fact_appointment = m" in s and "File.Contents(DataFolder & \"fact_appointment.csv\")" in s
    assert "\t\tdataCategory: Time" in s and "\t\t\tisKey" in s
    assert re.search(r"column treatment_function_code\n\t\t\tdataType: string", s)  # codes stay text
    assert s.count("\trelationship ") == 2  # only relationships whose tables exist
    for line in s.splitlines():  # TMDL is indented with tabs only
        assert not line.startswith(" "), line
