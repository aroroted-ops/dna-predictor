"""Export the warehouse as a star schema of CSV files for Power BI.

    python run_dashboard.py export          # -> powerbi/data/*.csv

No patient identifiers leave the warehouse: the fact table has appointment IDs, demographic
*bands* (age band, deprivation quintile, sex group, ethnic group) and outcomes only.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from dna.db import Warehouse
from dna.model import data as dd
from dna.value import roi

ROOT = Path(__file__).resolve().parents[3]


def _dates(s):
    return pd.to_datetime(s).dt.strftime("%Y-%m-%d")


def fact_appointment(wh: Warehouse) -> pd.DataFrame:
    f = dd.prepare(wh.read("mart", "dna_features"))
    p = wh.read("mart", "dna_predictions")
    t = f.merge(p[["appointment_id", "model_version", "risk_score", "risk_band", "flagged"]], on="appointment_id",
                how="inner")
    return pd.DataFrame({
        "appointment_id": t["appointment_id"], "appointment_date": _dates(t["appointment_datetime"]),
        "hour_of_day": t["hour_of_day"].astype(int), "clinic_code": t["clinic_code"],
        "dataset_split": t["dataset_split"], "held_out": (t["dataset_split"] == "test").astype(int),
        "risk_score": t["risk_score"].astype(float).round(5), "risk_band": t["risk_band"],
        "actual_dna": t["target_dna"].astype(int), "attended": 1 - t["target_dna"].astype(int),
        "age_band": t["age_band"], "deprivation_quintile": t["deprivation_quintile"], "sex_group": t["sex_group"],
        "ethnic_group": t["ethnic_group"], "slot_minutes": t["slot_minutes"].fillna(15).astype(int),
        "lead_time_days": t["lead_time_days"].astype(int), "is_first_attendance": t["is_first_attendance"].astype(int),
        "consultation_medium": t["consultation_medium"], "has_mobile": t["has_mobile"].fillna(1).astype(int),
        "reminder_delivered": pd.to_numeric(t["reminder_delivered"]).astype(int),
        "prior_dnas": t["prior_dnas"].astype(int),
        "excluded_incident_day": pd.to_numeric(t.get("exclude_from_training", 0)).fillna(0).astype(int),
        "distance_band": distance_band(t.get("distance_km")),
        "site_code": t["site_code"],
        "model_version": t["model_version"],
    })


DISTANCE_BANDS = [(0, 5, "0-5 km"), (5, 10, "5-10 km"), (10, 20, "10-20 km"), (20, 40, "20-40 km"),
                  (40, 10_000, "40 km or more")]
SMALL_NUMBER = 8   # counts of 1-7 are suppressed in the area table (common NHS small-number practice)


def distance_band(km) -> pd.Series:
    km = pd.to_numeric(km, errors="coerce")
    return pd.cut(km, [b[0] for b in DISTANCE_BANDS] + [DISTANCE_BANDS[-1][1]], right=False,
                  labels=[b[2] for b in DISTANCE_BANDS]).astype(object).fillna("Unknown")


def fact_area(wh: Warehouse, min_appointments: int = 10) -> pd.DataFrame:
    """Missed appointments by postcode district and hospital site, for the map page.

    Pseudonymous and aggregated: no row below `min_appointments`; DNA counts of 1-7 are blanked, with
    `suppressed` = 1, so no small group of patients can be picked out. District centroid = mean of the
    postcode centroids of patients living there.
    """
    f = wh.read("mart", "dna_features")
    if f.empty or f["postcode_district"].isna().all():
        return pd.DataFrame(columns=["postcode_district", "site_code", "appointments", "dnas", "dna_rate",
                                     "median_distance_km", "median_travel_minutes", "latitude", "longitude",
                                     "suppressed"])
    for c in ("target_dna", "distance_km", "travel_minutes"):
        f[c] = pd.to_numeric(f[c], errors="coerce")
    g = f.dropna(subset=["postcode_district"]).groupby(["postcode_district", "site_code"]).agg(
        appointments=("appointment_id", "size"), dnas=("target_dna", "sum"),
        median_distance_km=("distance_km", "median"), median_travel_minutes=("travel_minutes", "median")).reset_index()
    p = wh.read("clean", "patients")
    for c in ("latitude", "longitude"):
        p[c] = pd.to_numeric(p[c], errors="coerce")
    cent = p.dropna(subset=["postcode_district", "latitude"]).groupby("postcode_district")[["latitude", "longitude"]].mean()
    g = g.merge(cent.round(4), left_on="postcode_district", right_index=True, how="left")
    g = g[g["appointments"] >= min_appointments].copy()
    g["dna_rate"] = (g["dnas"] / g["appointments"]).round(4)
    small = g["dnas"].between(1, SMALL_NUMBER - 1)
    g["suppressed"] = small.astype(int)
    g.loc[small, ["dnas", "dna_rate"]] = np.nan
    g["median_distance_km"] = g["median_distance_km"].round(1)
    return g[["postcode_district", "site_code", "appointments", "dnas", "dna_rate", "median_distance_km",
              "median_travel_minutes", "latitude", "longitude", "suppressed"]]


def dim_date(start, end) -> pd.DataFrame:
    d = pd.date_range(start, end, freq="D")
    fy = np.where(d.month >= 4, d.year, d.year - 1)
    return pd.DataFrame({
        "calendar_date": d.strftime("%Y-%m-%d"), "year": d.year, "month_number": d.month, "month": d.strftime("%b %Y"),
        "month_start": d.to_period("M").start_time.strftime("%Y-%m-%d"),
        "week_start": (d - pd.to_timedelta(d.day_of_week, unit="D")).strftime("%Y-%m-%d"),
        "weekday": d.strftime("%a"), "weekday_number": d.day_of_week + 1, "is_weekend": (d.day_of_week >= 5).astype(int),
        "financial_year": [f"{y}/{str(y + 1)[2:]}" for y in fy],
    })


def simulated_pilot(up: pd.DataFrame, a: dict, seed: int = 7) -> tuple[pd.DataFrame, pd.DataFrame]:
    """A plausible week of staff activity on the upcoming list, for demonstrating the operations page.
    Every row is marked simulated = 1. Replace with app.actions / app.reminder_log from a real pilot."""
    rng = np.random.default_rng(seed)
    hi = up[up["risk_band"] == "High"]
    reached = rng.random(len(hi)) < a["reach_rate"]
    outcome = np.where(~reached, "call_no_answer",
                       rng.choice(["call_confirmed", "call_changed_medium", "call_rebooked", "call_cancelled"],
                                  len(hi), p=[0.70, 0.12, 0.10, 0.08]))
    acts = pd.DataFrame({"appointment_id": hi["appointment_id"].to_numpy(), "action_type": outcome,
                         "performed_at": hi["as_of"].to_numpy(), "simulated": 1})
    slot = acts[acts["action_type"].isin(["call_rebooked", "call_cancelled"])]
    offered = slot[rng.random(len(slot)) < a["slot_refill_rate"]].assign(action_type="slot_offered")
    acts = pd.concat([acts, offered], ignore_index=True)
    med = up[up["risk_band"].isin(["Medium", "High"])]
    rem = pd.DataFrame({"appointment_id": med["appointment_id"].to_numpy(), "template_key": "extra_reminder",
                        "status": rng.choice(["delivered", "temporary-failure", "permanent-failure"], len(med),
                                             p=[0.95, 0.03, 0.02]),
                        "requested_at": med["as_of"].to_numpy(), "simulated": 1})
    return acts, rem


def export(db_url: str = "sqlite:///data/dna_warehouse.db", out_dir: str | Path = "powerbi/data",
           simulate_actions: bool = True) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    wh = Warehouse(db_url)
    files = {}

    fa = fact_appointment(wh)
    files["fact_appointment"] = fa

    cl = wh.read("clean", "clinics")
    files["dim_clinic"] = cl[["clinic_code", "clinic_name", "treatment_function_code", "specialty_name", "site_code",
                              "site_name", "slot_minutes"]].rename(columns={"specialty_name": "specialty"})

    sites = wh.read("clean", "sites")
    if len(sites):
        loc = cl[["site_code", "site_latitude", "site_longitude"]].drop_duplicates("site_code")
        files["dim_site"] = sites.merge(loc, on="site_code", how="left").rename(
            columns={"site_latitude": "latitude", "site_longitude": "longitude"})
    area = fact_area(wh)
    if len(area):
        files["fact_area"] = area

    cd = wh.read("mart", "clinic_daily")
    cd["clinic_date"] = _dates(cd["clinic_date"])
    files["fact_clinic_daily"] = cd

    up = wh.read("app", "upcoming_scores")
    if len(up):
        up = up[up["as_of"] == up["as_of"].max()].copy()
        up["appointment_date"] = _dates(up["appointment_datetime"])
        up["as_of"] = _dates(up["as_of"])
        files["fact_upcoming"] = up[["appointment_id", "as_of", "appointment_date", "clinic_code", "risk_score",
                                     "risk_band", "suggested_action", "reason_text", "distance_km", "travel_minutes",
                                     "model_version"]]

    acts, rems = wh.read("app", "actions"), wh.read("app", "reminder_log")
    acts = acts.assign(simulated=0)[["appointment_id", "action_type", "performed_at", "simulated"]]
    rems = rems.assign(simulated=0)[["appointment_id", "template_key", "status", "requested_at", "simulated"]]
    A = roi.load_assumptions()
    if simulate_actions and len(up) and acts.empty:
        sa, sr = simulated_pilot(up, A["central"].astype(float).to_dict())
        acts, rems = pd.concat([acts, sa]), pd.concat([rems, sr])
    files["fact_actions"] = acts
    files["fact_reminders"] = rems

    fm = wh.read("mart", "fairness_metrics")
    if len(fm):
        files["fact_fairness"] = fm[fm["model_version"] == fm["model_version"].max()]
    files["fact_incidents"] = wh.read("mart", "daily_incidents")
    files["model_runs"] = wh.read("audit", "model_runs").drop(columns=["features", "params"], errors="ignore")

    # value case tables
    r = roi.run(db_url, ROOT / "reports" / "value")
    files["roi_assumptions"] = A.reset_index()
    rows = []
    for trust, policy, key in (("This trust", "Recommended", "value"), ("Typical trust", "Recommended", "value_typical"),
                               ("This trust", "Phone High band", "res"), ("Typical trust", "Phone High band", "typical")):
        for scen, metrics in r[key].items():
            for m, v in metrics.items():
                if isinstance(v, (int, float, np.floating)) and not isinstance(v, bool):
                    rows.append({"trust": trust, "policy": policy, "scenario": scen, "metric": m, "value": float(v)})
    files["roi_scenarios"] = pd.DataFrame(rows)
    files["roi_cashflow"] = r["flows"]
    files["roi_sensitivity"] = r["sens"]

    lo = min(fa["appointment_date"].min(), files.get("fact_upcoming", fa)["appointment_date"].min())
    hi_ = max(fa["appointment_date"].max(), files.get("fact_upcoming", fa)["appointment_date"].max())
    files["dim_date"] = dim_date(lo, hi_)

    for name, df in files.items():
        df.to_csv(out / f"{name}.csv", index=False)
    meta = {"exported_from": db_url, "tables": {k: len(v) for k, v in files.items()},
            "held_out_period": [fa.loc[fa.held_out == 1, "appointment_date"].min(),
                                fa.loc[fa.held_out == 1, "appointment_date"].max()],
            "simulated_actions": bool(simulate_actions)}
    (out / "_export_info.json").write_text(json.dumps(meta, indent=2, default=str))
    return {"files": files, "roi": r, "meta": meta}
