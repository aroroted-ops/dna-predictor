"""Clean -> mart: model-ready features and clinic-level reporting.

Leakage rule: every feature must be knowable at the PREDICTION CUTOFF, which is
`prediction_horizon_days` before the appointment date (default 7 days, i.e.
when the reminder/phone-call decision is made). History features only count
appointments that took place before that cutoff.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from dna.geo import appointment_geography

MODEL_FEATURES = [
    "age_at_appointment", "age_band", "sex", "deprivation_decile", "distance_km", "has_mobile",
    "treatment_function_code", "site_code", "slot_minutes", "is_first_attendance", "consultation_medium",
    "lead_time_days", "day_of_week", "hour_of_day", "month", "prior_appointments", "prior_dnas",
    "prior_dna_rate", "prior_patient_cancellations", "days_since_last_appointment",
]
# kept in the mart for evaluation / fairness audit, never used as model inputs
CONTEXT_ONLY = ["clinic_code", "reminder_delivered", "ethnic_category"]

AGE_BANDS = [(-1, 15, "0-15"), (15, 29, "16-29"), (29, 44, "30-44"), (44, 64, "45-64"), (64, 79, "65-79"),
             (79, 200, "80+")]


def _age_years(dob: pd.Series, at: pd.Series) -> pd.Series:
    years = at.dt.year - dob.dt.year
    before_bday = (at.dt.month < dob.dt.month) | ((at.dt.month == dob.dt.month) & (at.dt.day < dob.dt.day))
    return (years - before_bday.astype(int)).astype("Int64")


def history_features(appts: pd.DataFrame, targets: pd.DataFrame, prior_rate: float = 0.075,
                     smoothing: float = 2.0) -> pd.DataFrame:
    """For each target row (appointment_id, patient_id, prediction_cutoff) count the patient's
    appointments strictly before the cutoff."""
    h = appts[["patient_id", "appointment_datetime", "is_dna", "is_attended", "cancelled_by"]].copy()
    h["occurred"] = (h["is_dna"] + h["is_attended"]).clip(upper=1)
    h["pcancel"] = (h["cancelled_by"] == "patient").astype(int)
    h = h.sort_values(["patient_id", "appointment_datetime"], kind="stable")
    g = h.groupby("patient_id", sort=False)
    h["prior_appointments"] = g["occurred"].cumsum()
    h["prior_dnas"] = g["is_dna"].cumsum()
    h["prior_patient_cancellations"] = g["pcancel"].cumsum()
    h["last_seen"] = h["appointment_datetime"].where(h["occurred"] == 1)
    h["last_seen"] = h.groupby("patient_id", sort=False)["last_seen"].ffill()
    # two appointments at the same date/time: both must carry the totals including each other,
    # otherwise which one merge_asof picks (and so the counts) would depend on row order
    tie = h.groupby(["patient_id", "appointment_datetime"], sort=False)
    for c in ["prior_appointments", "prior_dnas", "prior_patient_cancellations", "last_seen"]:
        h[c] = tie[c].transform("max")

    left = targets[["appointment_id", "patient_id", "prediction_cutoff"]].sort_values("prediction_cutoff")
    right = h[["patient_id", "appointment_datetime", "prior_appointments", "prior_dnas",
               "prior_patient_cancellations", "last_seen"]].sort_values("appointment_datetime")
    m = pd.merge_asof(left, right, left_on="prediction_cutoff", right_on="appointment_datetime",
                      by="patient_id", direction="backward", allow_exact_matches=False)
    for c in ["prior_appointments", "prior_dnas", "prior_patient_cancellations"]:
        m[c] = m[c].fillna(0).astype(int)
    # smoothed rate: shrinks towards the population rate when history is thin
    m["prior_dna_rate"] = ((m["prior_dnas"] + smoothing * prior_rate) / (m["prior_appointments"] + smoothing)).round(4)
    m["days_since_last_appointment"] = (m["prediction_cutoff"] - m["last_seen"]).dt.days.astype("Int64")
    return m.drop(columns=["appointment_datetime", "last_seen", "patient_id", "prediction_cutoff"])


def clinic_history(appts: pd.DataFrame, targets: pd.DataFrame, window_days: int = 90, smoothing: float = 20.0,
                   prior_rate: float = 0.075) -> pd.DataFrame:
    """The clinic's own DNA rate over the `window_days` before each target's prediction cutoff.

    Lets the model adapt to a clinic, specialty or site whose DNA level differs from training,
    including clinics it has never seen, without waiting for a retrain. Smoothed towards the
    population rate when the clinic has little history. Leak-free: only appointments that took
    place before the cutoff count.
    """
    h = appts[appts["outcome_group"].isin(["attended", "dna"])]
    d = (h.assign(day=h["appointment_datetime"].dt.normalize())
          .groupby(["clinic_code", "day"]).agg(n=("is_dna", "size"), dna=("is_dna", "sum")).reset_index()
          .sort_values(["clinic_code", "day"]))
    d["cn"] = d.groupby("clinic_code")["n"].cumsum()
    d["cd"] = d.groupby("clinic_code")["dna"].cumsum()
    right = d[["clinic_code", "day", "cn", "cd"]].sort_values("day")
    left = targets[["appointment_id", "clinic_code", "prediction_cutoff"]].copy()
    left["start"] = left["prediction_cutoff"] - pd.Timedelta(days=window_days)
    a = pd.merge_asof(left.sort_values("prediction_cutoff"), right, left_on="prediction_cutoff", right_on="day",
                      by="clinic_code", direction="backward", allow_exact_matches=False)
    b = pd.merge_asof(left.sort_values("start"), right.rename(columns={"cn": "cn0", "cd": "cd0"}), left_on="start",
                      right_on="day", by="clinic_code", direction="backward", allow_exact_matches=False)
    m = a[["appointment_id", "cn", "cd"]].merge(b[["appointment_id", "cn0", "cd0"]], on="appointment_id")
    n = m["cn"].fillna(0) - m["cn0"].fillna(0)
    k = m["cd"].fillna(0) - m["cd0"].fillna(0)
    m["clinic_dna_rate_90d"] = ((k + smoothing * prior_rate) / (n + smoothing)).round(4)
    return m[["appointment_id", "clinic_dna_rate_90d"]]


def assemble_features(t: pd.DataFrame, appts: pd.DataFrame, patients: pd.DataFrame,
                      clinics: pd.DataFrame, travel: pd.DataFrame | None = None) -> pd.DataFrame:
    """Add every model feature to target appointments `t`, which need `prediction_cutoff`.

    Shared by training (Phase 2 mart) and live scoring (Phase 4 API), so the two can never drift apart.
    distance_km is per appointment: from the patient's postcode to the site of the clinic booked, when both
    are in the postcode lookup; otherwise the extract's own distance figure (see dna.geo).
    """
    ccols = ["clinic_code", "treatment_function_code", "site_code", "site_name", "slot_minutes", "site_latitude",
             "site_longitude"]
    t = t.merge(clinics[[c for c in ccols if c in clinics]], on="clinic_code", how="left")
    pcols = ["patient_id", "date_of_birth", "sex", "deprivation_decile", "distance_km", "has_mobile",
             "ethnic_category", "latitude", "longitude", "postcode_district"]
    t = t.merge(patients[[c for c in pcols if c in patients]], on="patient_id", how="left")
    t = appointment_geography(t, travel)
    if "postcode_district" not in t:
        t["postcode_district"] = None

    t["age_at_appointment"] = _age_years(t["date_of_birth"], t["appointment_datetime"])
    age = t["age_at_appointment"].astype("float")
    t["age_band"] = pd.cut(age, [b[0] for b in AGE_BANDS] + [AGE_BANDS[-1][1]],
                           labels=[b[2] for b in AGE_BANDS]).astype(object)
    t["day_of_week"] = t["appointment_datetime"].dt.day_of_week
    t["hour_of_day"] = t["appointment_datetime"].dt.hour
    t["month"] = t["appointment_datetime"].dt.month
    t = t.merge(history_features(appts, t), on="appointment_id", how="left")
    return t.merge(clinic_history(appts, t), on="appointment_id", how="left")


def build_dna_features(appts, patients, clinics, reminders, horizon_days: int = 7,
                       split_quantiles=(0.70, 0.85), exclusions: pd.DataFrame | None = None,
                       travel: pd.DataFrame | None = None) -> pd.DataFrame:
    # model population: appointments with a known attend/DNA outcome
    t = appts[appts["outcome_group"].isin(["attended", "dna"])].copy()
    t["target_dna"] = t["is_dna"].astype(int)
    t["prediction_cutoff"] = t["appointment_datetime"].dt.normalize() - pd.Timedelta(days=horizon_days)
    t = assemble_features(t, appts, patients, clinics, travel)

    delivered = set()
    if len(reminders):  # only reminders delivered before the appointment count
        r = reminders.merge(appts[["appointment_id", "appointment_datetime"]], on="appointment_id")
        delivered = set(r.loc[r["delivery_status"].eq("Delivered") &
                              (pd.to_datetime(r["sent_datetime"]) < r["appointment_datetime"]), "appointment_id"])
    t["reminder_delivered"] = t["appointment_id"].isin(delivered).astype(int)
    if exclusions is not None:
        t = t.merge(exclusions, on="appointment_id", how="left")
    t["exclude_from_training"] = t.get("exclude_from_training", pd.Series(0, index=t.index)).fillna(0).astype(int)
    if "exclusion_reason" not in t:
        t["exclusion_reason"] = None

    # time-based split so the model is always tested on later appointments than it trained on
    q1, q2 = t["appointment_datetime"].quantile(list(split_quantiles))
    t["dataset_split"] = np.select([t["appointment_datetime"] <= q1, t["appointment_datetime"] <= q2],
                                   ["train", "valid"], "test")
    return t


def build_clinic_daily(appts: pd.DataFrame, clinics: pd.DataFrame, cost_per_dna_gbp: float) -> pd.DataFrame:
    # past days only: future days hold booked appointments and already-known cancellations
    last_day = appts.loc[appts["outcome_group"].isin(["attended", "dna"]), "appointment_datetime"].max()
    a = appts[appts["appointment_datetime"] <= last_day].merge(
        clinics[["clinic_code", "treatment_function_code", "site_code", "slot_minutes"]],
                    on="clinic_code", how="left")
    a["clinic_date"] = a["appointment_datetime"].dt.normalize()
    a["cancelled_patient"] = (a["cancelled_by"] == "patient").astype(int)
    a["cancelled_provider"] = (a["cancelled_by"] == "provider").astype(int)
    a["dna_minutes"] = a["is_dna"] * a["slot_minutes"]
    d = a.groupby(["clinic_code", "clinic_date", "treatment_function_code", "site_code"], as_index=False).agg(
        booked=("appointment_id", "count"), attended=("is_attended", "sum"), dna=("is_dna", "sum"),
        cancelled_patient=("cancelled_patient", "sum"), cancelled_provider=("cancelled_provider", "sum"),
        dna_minutes_lost=("dna_minutes", "sum"))
    seen = d["attended"] + d["dna"]
    d["dna_rate"] = (d["dna"] / seen.replace(0, np.nan)).round(4)
    d["dna_cost_gbp"] = (d["dna"] * cost_per_dna_gbp).round(2)
    return d
