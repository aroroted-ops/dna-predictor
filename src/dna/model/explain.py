"""SHAP explanations turned into plain-English reasons for clinic staff.

LightGBM's built-in TreeSHAP (`pred_contrib=True`) gives exact SHAP values in
log-odds for each feature of each appointment. Related features are summed
into "reason groups", so that, for example, prior DNAs and the prior DNA rate
appear as one history reason rather than two. Each appointment then gets its
top three positive reasons written as a sentence, such as:

    "3 previous missed appointments (43% of past visits) + booked 10 weeks ahead"
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from dna.model.data import to_lgb_frame

REASON_GROUPS = {
    "history": ["prior_dnas", "prior_dna_rate", "prior_appointments", "days_since_last_appointment",
                "prior_patient_cancellations"],
    "lateness": ["prior_late_seen", "prior_turned_away", "prior_avg_minutes_late"],
    "lead_time": ["lead_time_days"],
    # Demographic contributions are pooled and shown neutrally, so that staff see actionable
    # reasons rather than labels such as "age 16-29" or "deprived area". The individual SHAP
    # values are still stored for audit.
    "profile": ["age_at_appointment", "deprivation_decile", "sex"],
    "travel": ["distance_km"],
    "no_mobile": ["has_mobile"],
    "slot_time": ["day_of_week", "hour_of_day"],
    "season": ["month"],
    "clinic": ["treatment_function_code", "site_code", "slot_minutes", "clinic_dna_rate_90d"],
    "visit_type": ["is_first_attendance", "consultation_medium"],
}
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
SPECIALTY = {"100": "General Surgery", "101": "Urology", "110": "Trauma and Orthopaedics", "120": "ENT",
             "130": "Ophthalmology", "300": "General Medicine", "301": "Gastroenterology", "320": "Cardiology",
             "330": "Dermatology", "340": "Respiratory", "420": "Paediatrics", "502": "Gynaecology",
             "800": "Clinical Oncology", "307": "Diabetic Medicine", "650": "Physiotherapy",
             "710": "Adult Mental Illness"}
MIN_CONTRIB = 0.05  # log-odds; smaller pushes are not worth showing to staff


def _plural(n, word):
    n = int(n)
    return f"{n} {word}{'' if n == 1 else 's'}"


def _times(n):
    n = int(n)
    return {1: "once", 2: "twice"}.get(n, f"{n} times")


def reason_text(group: str, r: pd.Series) -> str:
    """One short phrase per reason group, written for booking clerks and clinic managers."""
    if group == "history":
        if r["prior_dnas"] > 0:
            away = r.get("prior_turned_away", 0) or 0
            incl = f", {int(away)} turned away for lateness" if 0 < away <= r["prior_dnas"] else ""
            return (f"{_plural(r['prior_dnas'], 'previous missed appointment')} "
                    f"({r['prior_dnas'] / max(r['prior_appointments'], 1):.0%} of past visits{incl})")
        if r["prior_patient_cancellations"] >= 2:
            return f"{_plural(r['prior_patient_cancellations'], 'previous cancellation')} by the patient"
        if r["prior_appointments"] == 0:
            return "first appointment – no attendance history"
        if pd.notna(r["days_since_last_appointment"]) and r["days_since_last_appointment"] > 365:
            return "not seen for over a year"
        return "limited appointment history"
    if group == "lateness":
        away, late = r.get("prior_turned_away", 0) or 0, r.get("prior_late_seen", 0) or 0
        if away > 0:
            return f"turned away for arriving late {_times(away)}"
        if late > 0:
            return f"arrived late {_times(late)} before"
        mins = r.get("prior_avg_minutes_late")
        if pd.notna(mins) and mins >= 5:
            return f"usually arrives about {mins:.0f} min late"
        return "arrival history"
    if group == "lead_time":
        d = int(r["lead_time_days"])
        return f"booked {d // 7} weeks ahead" if d >= 14 else f"booked {d} days ahead"
    if group == "profile":
        return "patient and area profile"
    if group == "travel":
        site = r.get("site_name") if isinstance(r.get("site_name"), str) and r.get("site_name") else "the site"
        mins = r.get("public_transport_minutes")
        if pd.notna(mins):
            how = f"about {mins:.0f} min by public transport"
        else:
            mins = r.get("travel_minutes")
            how = f"about {mins:.0f} min by car" if pd.notna(mins) else ""
        return f"lives {r['distance_km']:.0f} km from {site}" + (f" ({how})" if how else "")
    if group == "no_mobile":
        return "no mobile number for text reminders" if r["has_mobile"] == 0 else "contact details"
    if group == "slot_time":
        h, d = int(r["hour_of_day"]), int(r["day_of_week"])
        bits = []
        if d in (0, 4):
            bits.append(DAYS[d])
        if h < 9:
            bits.append("early-morning slot")
        elif h >= 15:
            bits.append("late-afternoon slot")
        return " ".join(bits) if bits else f"{DAYS[d]} {h:02d}:00 slot"
    if group == "season":
        return f"{MONTHS[int(r['month']) - 1]} appointment"
    if group == "clinic":
        return f"{SPECIALTY.get(str(r['treatment_function_code']), str(r['treatment_function_code']))} clinic"
    if group == "visit_type":
        kind = "first appointment" if r["is_first_attendance"] == 1 else "follow-up"
        return f"{kind} ({str(r['consultation_medium']).lower()})"
    return group


def shap_values(model, df, num, cat, cats) -> pd.DataFrame:
    X, _ = to_lgb_frame(df, num, cat, cats)
    contrib = model.booster_.predict(X, num_iteration=model.best_iteration_, pred_contrib=True)
    out = pd.DataFrame(contrib[:, :-1], columns=num + cat, index=df.index)
    out["_base"] = contrib[:, -1]
    return out


def grouped(shap_df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({g: shap_df[[c for c in cols if c in shap_df]].sum(axis=1)
                         for g, cols in REASON_GROUPS.items() if any(c in shap_df for c in cols)})


def top_reasons(df: pd.DataFrame, shap_df: pd.DataFrame, k: int = 3) -> pd.DataFrame:
    g = grouped(shap_df)
    vals = g.to_numpy()
    names = np.array(g.columns)
    order = np.argsort(-vals, axis=1)[:, :k]
    rows = []
    for i, (idx, r) in enumerate(df.iterrows()):
        reasons = []
        for j in order[i]:
            if vals[i, j] < MIN_CONTRIB:
                break
            reasons.append(reason_text(names[j], r))
        rows.append({"appointment_id": r["appointment_id"],
                     "reason_1": reasons[0] if len(reasons) > 0 else None,
                     "reason_2": reasons[1] if len(reasons) > 1 else None,
                     "reason_3": reasons[2] if len(reasons) > 2 else None,
                     "reason_text": " + ".join(reasons) if reasons else "no single strong factor"})
    return pd.DataFrame(rows, index=df.index)


def global_importance(shap_df: pd.DataFrame) -> pd.DataFrame:
    s = shap_df.drop(columns="_base").abs().mean().sort_values(ascending=False)
    return s.rename("mean_abs_shap").reset_index().rename(columns={"index": "feature"})
