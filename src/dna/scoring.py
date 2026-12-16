"""Live scoring of upcoming (booked) appointments.

The scorer loads the latest trained model from Phase 3. It builds features
with exactly the same code used for training (`features.assemble_features`),
then returns, for each appointment, a risk score, a band, a suggested action
and plain-English reasons.

"Today" (the as-of date) is the date of the latest PAS extract. With a daily
trust feed that is the real date. For the synthetic demo it is 1 July 2026.
Override it with the environment variable DNA_TODAY=YYYY-MM-DD.
"""
from __future__ import annotations

import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from dna import features
from dna.db import Warehouse
from dna.model import data as dd
from dna.model import explain

ACTIONS = {
    "High": "Phone to confirm; offer phone/video or a better time",
    "Medium": "Send an extra reminder",
    "Low": "Standard reminder only",
}
# Patients turned away before for arriving late: the risk is lateness, so the contact is about getting
# there on time, not "will you come?"
ACTIONS_LATE = {
    "High": "Phone: advise arriving 15 min early; give travel and parking info",
    "Medium": "Send a reminder with travel and parking info; ask to arrive 15 min early",
    "Low": "Standard reminder only",
}
ACTIONS_NO_MOBILE = {
    "High": ACTIONS["High"],
    "Medium": "No mobile on record: phone or send a letter",
    "Low": ACTIONS["Low"],
}


def out_of_range(bundle: dict, t: pd.DataFrame) -> pd.Series:
    """Features outside what the model saw in training: unseen categories, or numbers beyond the
    training min/max. The score is still produced (trees extrapolate flat), but staff and the drift
    report should know it is outside the model's experience."""
    notes = pd.Series([[] for _ in range(len(t))], index=t.index)
    for c, cats in bundle.get("categories", {}).items():
        m = ~t[c].isin(cats)
        for i in t.index[m.to_numpy()]:
            notes[i].append(f"{c}={t.at[i, c]} (new)")
    for c, (lo, hi) in bundle.get("feature_ranges", {}).items():
        v = pd.to_numeric(t[c], errors="coerce")
        m = (v < lo) | (v > hi)
        for i in t.index[m.fillna(False).to_numpy()]:
            notes[i].append(f"{c}={v[i]:g}")
    return notes.map(lambda x: "; ".join(x) if x else None)


# History floor: a patient who missed at least half of 4 or more past appointments is always High.
# Trees cannot extrapolate past the training data, so a patient far beyond anything seen in training
# (for example 42 missed out of 43) would otherwise score like the most extreme training patient and
# could fall to Medium once the booking details pull the score down. The score itself is unchanged.
FLOOR_MIN_APPOINTMENTS, FLOOR_DNA_SHARE = 4, 0.5


def history_floor(t: pd.DataFrame) -> np.ndarray:
    n = pd.to_numeric(t.get("prior_appointments", 0), errors="coerce").fillna(0)
    d = pd.to_numeric(t.get("prior_dnas", 0), errors="coerce").fillna(0)
    return ((n >= FLOOR_MIN_APPOINTMENTS) & (d >= FLOOR_DNA_SHARE * n)).to_numpy()


def score_features(bundle: dict, t: pd.DataFrame) -> pd.DataFrame:
    """Prepared feature frame -> the same frame plus risk_score, risk_band, reasons and out_of_range."""
    sv = explain.shap_values(bundle["model"], t, bundle["numeric"], bundle["categorical"], bundle["categories"])
    risk = 1 / (1 + np.exp(-sv.sum(axis=1)))
    reasons = explain.top_reasons(t, sv.drop(columns="_base"))
    out = t.join(reasons.drop(columns="appointment_id"))
    out["risk_score"] = risk.to_numpy()
    high = bundle["threshold_high"]
    if bundle.get("eo_thresholds"):  # equal-opportunity mode: each age x deprivation group has its own cut-off
        from dna.model.fairness import apply_thresholds
        high = apply_thresholds(t, bundle["eo_thresholds"])
    out["risk_band"] = np.where(risk >= high, "High", np.where(risk >= bundle["threshold_medium"], "Medium", "Low"))
    floor = history_floor(t)
    out["history_floor"] = (floor & (out["risk_band"] != "High")).astype(int)
    out.loc[floor, "risk_band"] = "High"
    out["out_of_range"] = out_of_range(bundle, t)
    return out


class ModelNotFound(Exception):
    pass


def latest_model_dir(model_dir: str | Path = "models") -> Path:
    dirs = sorted(p for p in Path(model_dir).glob("dna-lgbm-*") if (p / "model.joblib").exists())
    if not dirs:
        raise ModelNotFound(f"No trained model in {model_dir}/. Run `python run_model.py train` first.")
    return dirs[-1]


class Scorer:
    def __init__(self, db_url: str, model_path: str | Path | None = None):
        self.wh = Warehouse(db_url)
        self.wh.init_schema()
        self.model_dir = Path(model_path) if model_path else latest_model_dir()
        self.bundle = joblib.load(self.model_dir / "model.joblib")
        self.version = self.bundle["version"]
        self.reload()

    # ------------------------------------------------------------------ reference data
    def reload(self) -> None:
        """(Re)load clean tables. Call after each ETL run."""
        a = self.wh.read("clean", "appointments")
        for c in ("appointment_datetime", "booking_date", "cancellation_date", "extract_timestamp"):
            a[c] = pd.to_datetime(a[c])
        for c in ("is_dna", "is_attended", "is_cancelled", "is_first_attendance", "lead_time_days"):
            a[c] = pd.to_numeric(a[c]).astype(int)
        self.appts = a
        p = self.wh.read("clean", "patients")
        p["date_of_birth"] = pd.to_datetime(p["date_of_birth"])
        for c in ("deprivation_decile", "has_mobile", "distance_km"):
            p[c] = pd.to_numeric(p[c])
        self.patients = p
        for col in ("latitude", "longitude"):
            if col in p:
                p[col] = pd.to_numeric(p[col])
        c = self.wh.read("clean", "clinics")
        c["slot_minutes"] = pd.to_numeric(c["slot_minutes"])
        for col in ("site_latitude", "site_longitude"):
            if col in c:
                c[col] = pd.to_numeric(c[col])
        self.clinics = c
        tt = self.wh.read("ref", "travel_times")
        for col in ("drive_minutes", "public_transport_minutes"):
            tt[col] = pd.to_numeric(tt[col])
        self.travel = tt if len(tt) else None
        env = os.environ.get("DNA_TODAY")
        self.as_of = pd.Timestamp(env) if env else a["extract_timestamp"].max().normalize()

    def next_working_day(self) -> pd.Timestamp:
        d = self.as_of + pd.Timedelta(days=1)
        while d.day_of_week >= 5:
            d += pd.Timedelta(days=1)
        return d

    def booked(self, start: pd.Timestamp, end: pd.Timestamp | None = None) -> pd.DataFrame:
        end = end if end is not None else start
        a = self.appts
        m = (a["outcome_group"] == "booked") & (a["appointment_datetime"].dt.normalize() >= start) & \
            (a["appointment_datetime"].dt.normalize() <= end)
        return a.loc[m].copy()

    # ------------------------------------------------------------------ scoring
    def score(self, targets: pd.DataFrame) -> pd.DataFrame:
        """Score appointments. `targets` needs: appointment_id, patient_id, clinic_code,
        appointment_datetime, booking_date, is_first_attendance, consultation_medium."""
        if targets.empty:
            return pd.DataFrame()
        t = targets[["appointment_id", "patient_id", "clinic_code", "appointment_datetime", "booking_date",
                     "is_first_attendance", "consultation_medium"]].copy()
        t["lead_time_days"] = (t["appointment_datetime"].dt.normalize() - pd.to_datetime(t["booking_date"])).dt.days
        t["prediction_cutoff"] = self.as_of
        t = features.assemble_features(t, self.appts, self.patients, self.clinics, self.travel)
        t = dd.prepare(t)
        sc = score_features(self.bundle, t)
        risk, band, reasons = sc["risk_score"], sc["risk_band"].to_numpy(), sc[["appointment_id", "reason_1", "reason_2",
                                                                             "reason_3", "reason_text"]]
        no_mobile = t["has_mobile"].fillna(1).eq(0).to_numpy()
        late = t["prior_turned_away"].fillna(0).gt(0).to_numpy() if "prior_turned_away" in t else np.zeros(len(t), bool)
        action = [ACTIONS_LATE[x] if lt and x != "Low" else (ACTIONS_NO_MOBILE[x] if nm else ACTIONS[x])
                  for x, nm, lt in zip(band, no_mobile, late)]
        clin = self.clinics.set_index("clinic_code")
        out = pd.DataFrame({
            "appointment_id": t["appointment_id"], "patient_id": t["patient_id"], "clinic_code": t["clinic_code"],
            "clinic_name": t["clinic_code"].map(clin["clinic_name"]), "site_name": t["clinic_code"].map(clin["site_name"]),
            "specialty": t["clinic_code"].map(clin["specialty_name"]), "slot_minutes": t["slot_minutes"],
            "appointment_datetime": t["appointment_datetime"], "age_band": t["age_band"],
            "is_first_attendance": t["is_first_attendance"], "consultation_medium": t["consultation_medium"],
            "lead_time_days": t["lead_time_days"], "has_mobile": t["has_mobile"],
            "prior_dnas": t["prior_dnas"], "prior_appointments": t["prior_appointments"],
            "prior_turned_away": t.get("prior_turned_away"), "prior_late_seen": t.get("prior_late_seen"),
            "distance_km": t["distance_km"], "distance_source": t["distance_source"],
            "travel_minutes": t["travel_minutes"], "public_transport_minutes": t["public_transport_minutes"],
            "risk_score": np.round(risk.to_numpy(), 4), "risk_band": band, "suggested_action": action,
            "out_of_range": sc["out_of_range"],
        }).join(reasons.drop(columns="appointment_id"))
        out["model_version"] = self.version
        return out.sort_values(["clinic_code", "appointment_datetime"]).reset_index(drop=True)

    def score_day(self, day: pd.Timestamp) -> pd.DataFrame:
        return self.score(self.booked(day))

    def score_window(self, days: int = 7, persist: bool = True) -> pd.DataFrame:
        """Nightly batch: score every booked appointment in the next `days` days and store the result."""
        s = self.score(self.booked(self.as_of, self.as_of + pd.Timedelta(days=days)))
        if persist and len(s):
            # SQLite stores dates as text, written as 'YYYY-MM-DD HH:MM:SS': match both spellings so a re-run
            # for the same day replaces that day's scores instead of failing on the primary key
            if self.wh.dialect == "sqlite":
                self.wh.execute(f"DELETE FROM {self.wh.fq('app', 'upcoming_scores')} WHERE as_of IN (:d, :dt)",  # table name from fq() allow-list; values are bound parameters  # nosec B608
                                d=self.as_of.strftime("%Y-%m-%d"), dt=self.as_of.strftime("%Y-%m-%d %H:%M:%S"))
            else:
                self.wh.execute(f"DELETE FROM {self.wh.fq('app', 'upcoming_scores')} WHERE as_of = :d",  # table name from fq() allow-list; values are bound parameters  # nosec B608
                                d=self.as_of.date())
            self.wh.write(s.assign(scored_at=pd.Timestamp.now().floor("s"), as_of=self.as_of), "app", "upcoming_scores")
        return s


def mask_nhs(n) -> str:
    s = str(n or "")
    return f"*** *** {s[-4:]}" if len(s) == 10 else "not recorded"
