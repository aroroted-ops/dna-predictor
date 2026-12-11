"""Operational incident detection: days and clinics where the data reflects an event, not patient behaviour.

Detected automatically from clean appointments, plus any manual entries in ref.known_incidents:

    dna_spike               whole-trust day with a DNA rate far above normal (snow, transport strike)
    missing_outcomes        most of a day's outcomes never recorded (IT outage)
    provider_cancellations  most of a day cancelled by the provider (industrial action)
    clinic_closed           a clinic-month where every appointment was provider-cancelled
    booking_surge           a clinic-day with far more bookings than that clinic normally has

Incidents that distort DNA behaviour (dna_spike, missing_outcomes, and any manual entry marked so)
set exclude_from_training on the affected appointments, so the model does not learn a snow day
as a property of the patients who happened to be booked on it.
"""
from __future__ import annotations

import pandas as pd

EXCLUDES = {"dna_spike": 1, "missing_outcomes": 1, "provider_cancellations": 0, "clinic_closed": 0,
            "booking_surge": 0}


def detect(appts: pd.DataFrame, missing_outcome_days: dict | None = None,
           known: pd.DataFrame | None = None) -> pd.DataFrame:
    a = appts[appts["outcome_group"] != "booked"].copy()
    a["d"] = a["appointment_datetime"].dt.normalize()
    rows = []

    # booking surges first, so one overloaded clinic does not look like a trust-wide spike
    cd = a.groupby(["clinic_code", "d"]).size().rename("n").reset_index()
    cd["median"] = cd.groupby("clinic_code")["n"].transform("median")
    surges = cd[(cd["n"] > 3 * cd["median"]) & (cd["n"] - cd["median"] >= 25)]
    for _, r in surges.iterrows():
        rows.append((r.d, r.clinic_code, "booking_surge", "appointments in clinic-day", r.n, r["median"], int(r.n),
                     f"{int(r.n)} appointments against a usual {r['median']:.0f}"))

    # trust-wide day DNA rate, robust baseline (median + MAD)
    seen = a[a["outcome_group"].isin(["attended", "dna"])]
    if len(surges):
        key = seen["clinic_code"] + "|" + seen["d"].astype(str)
        seen = seen[~key.isin(surges["clinic_code"] + "|" + surges["d"].astype(str))]
    day = seen.groupby("d").agg(n=("is_dna", "size"), dna=("is_dna", "sum"))
    day = day[day["n"] >= 30]
    if len(day) >= 10:
        rate = day["dna"] / day["n"]
        med = rate.median()
        mad = (rate - med).abs().median() or 0.005
        for d, r in rate[(rate > med + 8 * mad) & (rate > 2 * med)].items():
            rows.append((d, None, "dna_spike", "day DNA rate", r, med, int(day.loc[d, "n"]),
                         f"{r:.0%} of attended/DNA appointments missed, against a usual {med:.1%}"))

    for d, n in (missing_outcome_days or {}).items():
        rows.append((pd.Timestamp(d), None, "missing_outcomes", "appointments with no outcome", n, None, n,
                     f"{n} past appointments arrived with no outcome recorded"))

    allday = a.groupby("d").agg(n=("appointment_id", "size"),
                                prov=("cancelled_by", lambda x: (x == "provider").sum()))
    big = allday[(allday["n"] >= 20) & (allday["prov"] / allday["n"] >= 0.8)]
    for d, r in big.iterrows():
        rows.append((d, None, "provider_cancellations", "share cancelled by provider", r.prov / r.n, None, int(r.n),
                     f"{int(r.prov)} of {int(r.n)} appointments cancelled by the provider"))

    a["m"] = a["d"].dt.to_period("M")
    cm = a.groupby(["clinic_code", "m"]).agg(n=("appointment_id", "size"),
                                             prov=("cancelled_by", lambda x: (x == "provider").sum()))
    for (c, m), r in cm[(cm["n"] >= 10) & (cm["prov"] == cm["n"])].iterrows():
        rows.append((m.to_timestamp(), c, "clinic_closed", "share cancelled by provider", 1.0, None, int(r.n),
                     f"every one of {int(r.n)} appointments in {m} cancelled by the provider"))

    out = pd.DataFrame(rows, columns=["incident_date", "clinic_code", "incident_type", "metric", "value", "baseline",
                                      "appointments", "detail"])
    out["excludes_from_training"] = out["incident_type"].map(EXCLUDES).fillna(0).astype(int)
    out["source"] = "detected"
    if known is not None and len(known):
        k = known.rename(columns={"description": "detail", "exclude_from_training": "excludes_from_training"}).copy()
        k["incident_date"] = pd.to_datetime(k["incident_date"])
        k["metric"], k["source"] = "manual entry", "manual"
        out = pd.concat([out, k], ignore_index=True)
    out["incident_date"] = pd.to_datetime(out["incident_date"])
    return out.sort_values(["incident_date", "incident_type"]).reset_index(drop=True)


def exclusion_flags(appts: pd.DataFrame, incidents: pd.DataFrame) -> pd.DataFrame:
    """Per appointment: exclude_from_training + reason, from incidents that distort behaviour."""
    out = pd.DataFrame({"appointment_id": appts["appointment_id"], "exclude_from_training": 0,
                        "exclusion_reason": None})
    ex = incidents[incidents["excludes_from_training"] == 1] if len(incidents) else incidents
    if not len(ex):
        return out
    d = appts["appointment_datetime"].dt.normalize()
    for _, r in ex.iterrows():
        m = d == pd.Timestamp(r.incident_date).normalize()
        if pd.notna(r.clinic_code) and r.clinic_code:
            m &= appts["clinic_code"] == r.clinic_code
        out.loc[m.to_numpy(), "exclude_from_training"] = 1
        out.loc[m.to_numpy(), "exclusion_reason"] = f"{r.incident_type} {pd.Timestamp(r.incident_date):%Y-%m-%d}"
    return out
