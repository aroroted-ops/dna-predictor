"""
Outlier / stress-test datasets for the DNA Predictor (THE DISTINCT 5 Ltd).

Writes four scenario packs. Each pack is a full set of raw PAS-style extracts
(patients_raw.csv, clinics_raw.csv, appointments_raw.csv, sms_reminders_raw.csv)
with the SAME column layout as the Phase 2 generator, so it loads with
mappings/synthetic.json. Each pack also has answer_key.csv: one row per planted
outlier, what it is, and what the pipeline/model SHOULD do with it.

None of this data appears in the original 200k synthetic set:
  * period 1 Jul 2026 - 30 Nov 2026 (the original ends 30 Jun 2026)
  * patient IDs PAT8000001+ (original tops out near PAT0060000)
  * appointment IDs prefixed OAP
  * new behaviours, categories and data faults listed per pack

Everything is fake. NHS numbers are in the reserved 999 test range and pass modulus 11.

Usage:  python make_outlier_datasets.py --out outlier_datasets --seed 2026
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

SPECIALTIES = [  # code, name, DNA log-odds adj (same as original so only the planted things differ)
    ("100", "General Surgery", 0.00), ("101", "Urology", -0.05), ("110", "Trauma and Orthopaedics", -0.05),
    ("120", "ENT", 0.05), ("130", "Ophthalmology", -0.25), ("300", "General Internal Medicine", 0.10),
    ("301", "Gastroenterology", 0.10), ("320", "Cardiology", -0.10), ("330", "Dermatology", 0.15),
    ("340", "Respiratory Medicine", 0.10), ("420", "Paediatrics", 0.30), ("502", "Gynaecology", 0.15),
    ("800", "Clinical Oncology", -0.60),
]
SPEC_ABBR = {"100": "GSUR", "101": "UROL", "110": "TRAU", "120": "ENTS", "130": "OPHT", "300": "GIMD",
             "301": "GAST", "320": "CARD", "330": "DERM", "340": "RESP", "420": "PAED", "502": "GYNA",
             "800": "ONCO"}
SITES = [("RXX01", "City General Hospital"), ("RXX02", "Northside Community Hospital"),
         ("RXX03", "Riverside Treatment Centre")]
ETHNIC = ["A", "B", "C", "D", "E", "F", "G", "H", "J", "K", "L", "M", "N", "P", "R", "S", "Z"]
ETHNIC_P = np.array([0.74, 0.01, 0.04, 0.005, 0.005, 0.01, 0.01, 0.025, 0.02, 0.01, 0.01,
                     0.008, 0.012, 0.005, 0.01, 0.01, 0.05])
LETTERS = list("ABDEFGHJLNPQRSTUWXYZ")
START, END = "2026-07-01", "2026-11-30"

PAT_COLS = ["local_patient_id", "nhs_number", "date_of_birth", "sex", "postcode", "deprivation_decile",
            "ethnic_category", "has_mobile", "distance_km"]
CLN_COLS = ["clinic_code", "clinic_name", "treatment_function_code", "specialty_name", "site_code",
            "site_name", "slot_minutes"]
APP_COLS = ["appointment_id", "local_patient_id", "nhs_number", "clinic_code", "appointment_date",
            "appointment_time", "booking_date", "attendance_status", "first_attendance",
            "consultation_medium", "cancellation_date", "extract_timestamp"]
REM_COLS = ["appointment_id", "sent_datetime", "channel", "delivery_status"]


# ---------------------------------------------------------------- helpers
def nhs_numbers(n, rng, used):
    out = []
    while len(out) < n:
        body = "999" + "".join(str(d) for d in rng.integers(0, 10, 6))
        s = sum(int(d) * w for d, w in zip(body, range(10, 1, -1)))
        chk = 11 - (s % 11)
        chk = 0 if chk == 11 else chk
        if chk == 10:
            continue
        num = body + str(chk)
        if num not in used:
            used.add(num)
            out.append(num)
    return out


def postcode(rng):
    return f"ZZ{rng.integers(1, 30)} {rng.integers(0, 10)}{rng.choice(LETTERS)}{rng.choice(LETTERS)}"


class Ids:
    def __init__(self):
        self.pat, self.app, self.nhs = 8_000_000, 0, set()

    def patient(self):
        self.pat += 1
        return f"PAT{self.pat:07d}"

    def appointment(self):
        self.app += 1
        return f"OAP{self.app:08d}"


def make_clinics(rng, extra=()):
    rows = []
    for code, name, _ in SPECIALTIES:
        for i in range(1, 4):
            sc, sn = SITES[(int(code) + i) % 3]
            rows.append([f"{SPEC_ABBR[code]}{i:02d}", f"{name} Clinic {i}", code, name, sc, sn,
                         int(rng.choice([15, 20, 30]))])
    rows += [list(r) for r in extra]
    return pd.DataFrame(rows, columns=CLN_COLS)


def base_patients(n, rng, ids, age_range=(1, 95)):
    age = rng.uniform(*age_range, n)
    dob = pd.Timestamp(START) - pd.to_timedelta((age * 365.25).astype(int), unit="D")
    dec = rng.integers(1, 11, n)
    return pd.DataFrame({
        "local_patient_id": [ids.patient() for _ in range(n)],
        "nhs_number": nhs_numbers(n, rng, ids.nhs),
        "date_of_birth": dob.strftime("%Y-%m-%d"),
        "sex": rng.choice(["1", "2", "9"], n, p=[0.458, 0.540, 0.002]),
        "postcode": [postcode(rng) for _ in range(n)],
        "deprivation_decile": dec.astype(str),
        "ethnic_category": rng.choice(ETHNIC, n, p=ETHNIC_P / ETHNIC_P.sum()),
        "has_mobile": np.where(rng.random(n) < 0.88, "Y", "N"),
        "distance_km": np.clip(rng.lognormal(np.log(6 + 0.4 * dec), 0.7), 0.3, 80).round(1).astype(str),
    })


def dna_prob(age, dec, lead, prior_rate, spec_adj, medium, has_mobile, base=-2.7):
    """Same broad shape as the original generator: young, deprived, long lead, past DNAs -> higher risk."""
    x = (base + 0.55 * (age.between(16, 29)) - 0.45 * (age >= 65) + 0.06 * (5.5 - dec)
         + 0.006 * np.minimum(lead, 120) + 2.2 * prior_rate + spec_adj
         - 0.25 * (medium == "Telephone") - 0.35 * (has_mobile == "Y"))
    return 1 / (1 + np.exp(-x))


def build_appts(pat, clinics, n, rng, ids, *, days=None, dna_shift=0.0, medium_p=(0.80, 0.15, 0.05),
                hours=("08:30", "16:45"), lead=None, patient_weights=None, status_override=None):
    """Generate appointments in date order so 'prior DNA rate' builds up per patient."""
    days = days if days is not None else pd.bdate_range(START, END)
    pidx = rng.choice(len(pat), n, p=patient_weights)
    cl = clinics.sample(n, replace=True, random_state=int(rng.integers(1e9))).reset_index(drop=True)
    slots = pd.timedelta_range(hours[0] + ":00", hours[1] + ":00", freq="15min")
    dt = days[rng.integers(0, len(days), n)] + slots[rng.integers(0, len(slots), n)]
    lead_days = lead if lead is not None else np.clip(rng.gamma(2.0, 18.0, n), 1, 200).astype(int)
    df = pd.DataFrame({
        "pidx": pidx, "dt": dt, "lead": lead_days,
        "clinic_code": cl["clinic_code"], "spec": cl["treatment_function_code"],
        "medium": rng.choice(["Face to face", "Telephone", "Video"], n, p=medium_p),
    }).sort_values("dt").reset_index(drop=True)

    p = pat.iloc[df["pidx"]].reset_index(drop=True)
    age = (df["dt"] - pd.to_datetime(p["date_of_birth"], errors="coerce")).dt.days / 365.25
    dec = pd.to_numeric(p["deprivation_decile"], errors="coerce").fillna(5)
    adj = df["spec"].map({c: a for c, _, a in SPECIALTIES}).fillna(0.2)

    # sequential history (prior DNA rate per patient)
    seen, dnas = {}, {}
    status, first = [], []
    for i, row in df.iterrows():
        k = row["pidx"]
        s, d = seen.get(k, 0), dnas.get(k, 0)
        rate = (d + 0.15) / (s + 2)
        pr = dna_prob(pd.Series([age[i]]), pd.Series([dec[i]]), row["lead"], rate, adj[i],
                      row["medium"], p.at[i, "has_mobile"], base=-2.7 + dna_shift).iloc[0]
        u = rng.random()
        if u < 0.06:
            st = "2"
        elif u < 0.09:
            st = "4"
        else:
            st = "3" if rng.random() < pr else ("6" if rng.random() < 0.04 else "5")
            if st == "3" and rng.random() < 0.05:
                st = "7"
        status.append(st)
        first.append("1" if s == 0 or rng.random() < 0.3 else "2")
        seen[k] = s + 1
        dnas[k] = d + (st in ("3", "7"))
    df["status"] = status
    if status_override is not None:
        df["status"] = status_override(df, rng)

    book = df["dt"].dt.normalize() - pd.to_timedelta(df["lead"], unit="D")
    canc = np.where(df["status"].isin(["2", "4"]),
                    (book + (df["dt"].dt.normalize() - book) * 0.6).dt.strftime("%Y-%m-%d"), "")
    out = pd.DataFrame({
        "appointment_id": [ids.appointment() for _ in range(n)],
        "local_patient_id": p["local_patient_id"], "nhs_number": p["nhs_number"],
        "clinic_code": df["clinic_code"],
        "appointment_date": df["dt"].dt.strftime("%Y-%m-%d"),
        "appointment_time": df["dt"].dt.strftime("%H:%M"),
        "booking_date": book.dt.strftime("%Y-%m-%d"),
        "attendance_status": df["status"], "first_attendance": first,
        "consultation_medium": df["medium"], "cancellation_date": canc,
        "extract_timestamp": (df["dt"].dt.normalize() + pd.Timedelta(days=2, hours=2)).dt.strftime("%Y-%m-%d %H:%M:%S"),
    })
    return out


def reminders_for(appts, pat, rng, rate=0.85):
    mob = set(pat.loc[pat["has_mobile"].eq("Y"), "local_patient_id"])
    a = appts[appts["local_patient_id"].isin(mob) & ~appts["attendance_status"].isin(["2", "4"])]
    a = a[rng.random(len(a)) < rate]
    sent = pd.to_datetime(a["appointment_date"], errors="coerce") - pd.Timedelta(days=3) + pd.Timedelta(hours=10)
    return pd.DataFrame({"appointment_id": a["appointment_id"],
                         "sent_datetime": sent.dt.strftime("%Y-%m-%d %H:%M:%S"),
                         "channel": "SMS",
                         "delivery_status": rng.choice(["Delivered", "Failed"], len(a), p=[0.94, 0.06])})


def key_row(file, rid, kind, detail, expect):
    return {"file": file, "record_id": rid, "outlier_type": kind, "detail": detail, "expected_behaviour": expect}


def write(pack_dir, pat, cln, app, rem, key, notes):
    pack_dir.mkdir(parents=True, exist_ok=True)
    pat[PAT_COLS].to_csv(pack_dir / "patients_raw.csv", index=False)
    cln[CLN_COLS].to_csv(pack_dir / "clinics_raw.csv", index=False)
    app[APP_COLS].to_csv(pack_dir / "appointments_raw.csv", index=False)
    rem[REM_COLS].to_csv(pack_dir / "sms_reminders_raw.csv", index=False)
    pd.DataFrame(key).to_csv(pack_dir / "answer_key.csv", index=False)
    (pack_dir / "SCENARIO.md").write_text(notes, encoding="utf-8")
    return {"patients": len(pat), "clinics": len(cln), "appointments": len(app), "reminders": len(rem),
            "planted_outliers": len(key)}


# ================================================================ PACK 1
def pack_extreme_values(out, rng):
    """Valid-but-extreme records. Should pass the DQ gate (some WARN); the model must still score them."""
    ids, key = Ids(), []
    cln = make_clinics(rng)
    normal = base_patients(1200, rng, ids)

    # extreme patients
    ext = base_patients(10, rng, ids)
    ext.loc[0:2, "date_of_birth"] = ["1916-03-02", "1919-11-30", "1921-07-14"]  # 104-110 yrs
    ext.loc[3, "date_of_birth"] = "2026-07-20"                                # newborn
    ext.loc[4:5, "distance_km"] = ["412.6", "688.0"]                          # island / cross-border
    ext.loc[6, "distance_km"] = "0.0"                                         # lives on site
    ext.loc[7, "has_mobile"] = "N"
    ext.loc[7, "deprivation_decile"] = "1"
    for i, (k, d) in enumerate([("very_old", "age 107"), ("very_old", "age 106"), ("very_old", "age 105"),
                                ("newborn", "born 20 Jul 2026, seen days later"),
                                ("extreme_distance", "412.6 km"), ("extreme_distance", "688.0 km"),
                                ("zero_distance", "0.0 km")]):
        key.append(key_row("patients", ext.at[i, "local_patient_id"], k, d,
                           "Passes DQ; model scores it (outside training range - check no NaN/inf score)"))
    pat = pd.concat([normal, ext], ignore_index=True)

    app = build_appts(normal, cln, 4000, rng, ids)
    extra = []

    def one(pid_row, clinic, date, time, lead, status="5", medium="Face to face", first="2"):
        d = pd.Timestamp(date)
        return {"appointment_id": ids.appointment(), "local_patient_id": pid_row["local_patient_id"],
                "nhs_number": pid_row["nhs_number"], "clinic_code": clinic,
                "appointment_date": d.strftime("%Y-%m-%d"), "appointment_time": time,
                "booking_date": (d - pd.Timedelta(days=lead)).strftime("%Y-%m-%d"),
                "attendance_status": status, "first_attendance": first, "consultation_medium": medium,
                "cancellation_date": "", "extract_timestamp": (d + pd.Timedelta(days=2)).strftime("%Y-%m-%d 02:00:00")}

    for i in range(len(ext)):
        r = ext.iloc[i]
        clinic = "PAED01" if i == 3 else "GIMD01"
        date = "2026-07-27" if i == 3 else "2026-09-15"
        extra.append(one(r, clinic, date, "10:00", 14, first="1"))

    # frequent attender with 100% DNA history (45 appointments)
    fa = ext.iloc[8]
    for j, d in enumerate(pd.bdate_range("2026-07-01", periods=45, freq="2B")):
        extra.append(one(fa, "DERM01", d, "09:00", 10, status="3"))
    key.append(key_row("patients", fa["local_patient_id"], "serial_non_attender",
                       "45 appointments, every one a DNA", "Top risk band; prior_dna_rate near 1.0; reason text "
                       "should say 'N previous missed appointments'"))
    # frequent attender who never misses (60 appointments, oncology)
    good = ext.iloc[9]
    for d in pd.bdate_range("2026-07-01", periods=60, freq="B"):
        extra.append(one(good, "ONCO01", d, "11:00", 7, status="5"))
    key.append(key_row("patients", good["local_patient_id"], "hyper_frequent_attender",
                       "60 oncology appointments, all attended", "Lowest risk band; history features not capped wrongly"))

    # timing / lead-time / slot extremes on normal patients
    pr = normal.sample(12, random_state=1).reset_index(drop=True)
    cases = [
        ("same_day_booking", "GSUR01", "2026-08-12", "11:15", 0, "lead_time_days = 0"),
        ("same_day_booking", "CARD01", "2026-10-06", "14:00", 0, "lead_time_days = 0"),
        ("very_long_lead", "OPHT01", "2026-11-03", "09:30", 540, "booked 540 days ahead"),
        ("very_long_lead", "TRAU01", "2026-09-22", "15:00", 730, "booked 2 years ahead"),
        ("weekend", "UROL01", "2026-08-15", "10:00", 21, "Saturday clinic (none in training data)"),
        ("weekend", "GYNA01", "2026-10-11", "12:00", 30, "Sunday clinic (none in training data)"),
        ("out_of_hours", "RESP01", "2026-09-09", "07:00", 14, "07:00 start (training 08:30-16:45)"),
        ("out_of_hours", "GAST01", "2026-11-17", "19:45", 14, "19:45 evening clinic"),
        ("bank_holiday", "ENTS01", "2026-08-31", "10:30", 28, "Summer bank holiday (England)"),
        ("midnight", "GIMD02", "2026-10-20", "00:00", 10, "time 00:00 - likely a default, not real"),
    ]
    for i, (k, c, d, t, lead, det) in enumerate(cases):
        row = one(pr.iloc[i], c, d, t, lead)
        extra.append(row)
        key.append(key_row("appointments", row["appointment_id"], k, det,
                           "Loads; feature values outside training range - model must still return a score"))

    # slot length extremes via clinics
    cln = pd.concat([cln, pd.DataFrame([
        ["DERM90", "Dermatology Rapid Check", "330", "Dermatology", "RXX01", "City General Hospital", 5],
        ["ONCO90", "Oncology New Patient Extended", "800", "Clinical Oncology", "RXX02", "Northside Community Hospital", 120],
    ], columns=CLN_COLS)], ignore_index=True)
    for c, det in [("DERM90", "5-minute slot"), ("ONCO90", "120-minute slot")]:
        row = one(pr.iloc[10 if c == "DERM90" else 11], c, "2026-09-30", "13:00", 20)
        extra.append(row)
        key.append(key_row("appointments", row["appointment_id"], "extreme_slot_length", det,
                           "Loads; clinic_daily minutes-lost shows a spike for 120-min DNAs"))

    app = pd.concat([app, pd.DataFrame(extra)], ignore_index=True)
    rem = reminders_for(app, pat, rng)
    notes = """# Pack 1: Extreme but valid values

**Tests:** whether the model and the reason text cope with records outside the training range, and
whether the DQ gate lets *valid* extremes through instead of wrongly rejecting them.

**Planted:** patients aged 104 to 110, a newborn, distances of 0 km and 412 to 688 km, a serial
non-attender (45 out of 45 missed), a hyper-frequent attender (60 out of 60 attended), same-day
bookings, bookings 540 and 730 days ahead, Saturday, Sunday and bank-holiday clinics, 07:00, 19:45
and 00:00 slots, and 5- and 120-minute slot lengths.

**Pass criteria:**
- The load succeeds. A WARN on plausibility is acceptable, a FAIL is not.
- Every planted row in `answer_key.csv` reaches `mart.dna_features` and gets a finite score.
- The serial non-attender lands in the High band and the frequent attender in Low.
"""
    return write(out / "01_extreme_values", pat, cln, app, rem, key, notes)


# ================================================================ PACK 2
def pack_drift(out, rng):
    """Population and process drift: unseen categories, higher DNA rate, video-first service."""
    ids, key = Ids(), []
    extra_clinics = [
        ("MHAD01", "Adult Mental Health OP 1", "710", "Adult Mental Illness", "RXX04", "Eastfield Wellbeing Centre", 50),
        ("MHAD02", "Adult Mental Health OP 2", "710", "Adult Mental Illness", "RXX04", "Eastfield Wellbeing Centre", 50),
        ("PHYS01", "MSK Physiotherapy 1", "650", "Physiotherapy", "RXX04", "Eastfield Wellbeing Centre", 30),
        ("PHYS02", "MSK Physiotherapy 2", "650", "Physiotherapy", "RXX02", "Northside Community Hospital", 30),
        ("DIAB01", "Diabetic Medicine 1", "307", "Diabetic Medicine", "RXX04", "Eastfield Wellbeing Centre", 20),
    ]
    cln = make_clinics(rng, extra_clinics)
    # younger, more deprived population (new catchment)
    pat = base_patients(7000, rng, ids, age_range=(16, 60))
    dec = rng.choice(np.arange(1, 11), len(pat), p=np.array([18, 16, 14, 12, 10, 8, 7, 6, 5, 4]) / 100)
    pat["deprivation_decile"] = dec.astype(str)
    pat["distance_km"] = np.clip(rng.lognormal(np.log(4 + 0.3 * dec), 0.6), 0.3, 40).round(1).astype(str)

    # half of activity goes to the new specialties
    new = cln["clinic_code"].isin([c[0] for c in extra_clinics])
    w_cln = cln.copy()
    w_cln = pd.concat([w_cln[new]] * 8 + [w_cln[~new]], ignore_index=True)
    app = build_appts(pat, w_cln, 22000, rng, ids, dna_shift=0.85, medium_p=(0.35, 0.20, 0.45))
    rem = reminders_for(app, pat, rng, rate=0.55)  # SMS supplier outage halves reminders

    for c in extra_clinics:
        key.append(key_row("clinics", c[0], "unseen_category",
                           f"treatment_function_code {c[2]} / site {c[4]} not in training data",
                           "Loads; model handles unseen category (no crash); flagged in drift report"))
    mix = app["attendance_status"].value_counts(normalize=True)
    known = app[app["attendance_status"].isin(["3", "5", "6", "7"])]
    rate = known["attendance_status"].isin(["3", "7"]).mean()
    key.append(key_row("appointments", "ALL", "dna_rate_shift", f"DNA rate {rate:.1%} vs 7.5% in training",
                       "Monthly drift check fires: calibration off by >5 points; retrain recommended"))
    key.append(key_row("appointments", "ALL", "medium_shift", "45% video vs ~3% in training",
                       "Drift report flags consultation_medium distribution change"))
    key.append(key_row("sms_reminders", "ALL", "reminder_coverage_drop", "Reminders sent for ~55% of eligible",
                       "reminder_delivered share drops; Power BI shows it"))
    key.append(key_row("patients", "ALL", "case_mix_shift", "Ages 16-60 only; 48% in deciles 1-3",
                       "Fairness ratios recomputed; age/deprivation PSI above 0.25"))
    notes = f"""# Pack 2: Drift and unseen categories

**Tests:** the monitoring described in the model card (a monthly check of AUC, calibration and
fairness ratios) and how the model handles categories it has never seen.

**Planted:**
- Three new specialty codes, 710 Adult Mental Illness, 650 Physiotherapy and 307 Diabetic Medicine,
  with about half of all activity, at a new site RXX04 with 50-minute slots.
- A younger, more deprived catchment.
- 45% video appointments.
- An SMS outage, so only about 55% of eligible appointments get a reminder.
- A DNA rate of about {rate:.0%}.

**Pass criteria:**
- The load succeeds. The overall DNA rate is still inside the 2–25% plausibility band.
- Scoring doesn't crash on the unseen `treatment_function_code` and `site_code` values.
- Calibration error on this pack is clearly worse than the 0.4 points on the original test set, and
  the drift check recommends retraining.
"""
    return write(out / "02_distribution_drift", pat, cln, app, rem, key, notes)


# ================================================================ PACK 3
def pack_bad_data(out, rng):
    """Data faults NOT injected in the original set. Expect quarantine, and some FAILs."""
    ids, key = Ids(), []
    cln = make_clinics(rng)
    pat = base_patients(800, rng, ids)
    app = build_appts(pat, cln, 3000, rng, ids)
    rem = reminders_for(app, pat, rng)
    Q = "Quarantined to audit.dq_rejects with a reason"

    def pmod(i, col, val, kind, expect=Q):
        old = pat.at[i, col]
        pat.at[i, col] = val
        key.append(key_row("patients", pat.at[i, "local_patient_id"], kind, f"{col}: '{old}' -> '{val}'", expect))

    def amod(i, col, val, kind, expect=Q):
        old = app.at[i, col]
        app.at[i, col] = val
        key.append(key_row("appointments", app.at[i, "appointment_id"], kind, f"{col}: '{old}' -> '{val}'", expect))

    # ---- patients
    n = pat["nhs_number"]
    pmod(0, "nhs_number", f"{n[0][:3]} {n[0][3:6]} {n[0][6:]}", "nhs_spaces",
         "Normalised (spaces stripped) and kept, not rejected")
    pmod(1, "nhs_number", f"{n[1][:3]}-{n[1][3:6]}-{n[1][6:]}", "nhs_hyphens", "Normalised and kept")
    pmod(2, "nhs_number", "9.99123E+09", "excel_scientific_notation", "nhs_number_valid = 0 (value nulled), row kept")
    pmod(3, "nhs_number", "0000000000", "nhs_all_zeros", "nhs_number_valid = 0")
    pmod(4, "nhs_number", n[4][:9], "nhs_9_digits", "nhs_number_valid = 0")
    pmod(5, "date_of_birth", "07/23/1984", "us_date_format", "Rejected or nulled: month 23 is invalid in UK format")
    pmod(6, "date_of_birth", "1900-01-01", "sentinel_dob", "WARN: placeholder DOB (age 126)")
    pmod(7, "date_of_birth", "1984-07-23T00:00:00Z", "iso_with_timezone", "Parsed or rejected, never silently wrong")
    pmod(8, "deprivation_decile", "0", "decile_out_of_range")
    pmod(9, "deprivation_decile", "11", "decile_out_of_range")
    pmod(10, "deprivation_decile", "3.5", "decile_non_integer")
    pmod(11, "distance_km", "-12.4", "negative_distance", "Nulled or rejected")
    pmod(12, "distance_km", "12,4", "comma_decimal", "Nulled or rejected (European decimal)")
    pmod(13, "has_mobile", "Maybe", "unmapped_flag", "DQ check fails or value nulled")
    pmod(14, "ethnic_category", "99", "invalid_ethnic_code", "Mapped to Z (not stated) or flagged")
    pmod(15, "ethnic_category", "Not stated", "ethnic_free_text", "Mapped to Z or flagged")
    pmod(16, "sex", "Other", "unmapped_sex", "Gate stops on unmapped code (as in the SUS test)")
    pmod(17, "postcode", "BFPO 105", "non_geographic_postcode", "Postcode format check WARN; row kept")
    pmod(18, "postcode", "SW1A 1AA; flat 2", "postcode_with_junk", "Postcode nulled; row kept")
    pmod(19, "local_patient_id", "  " + pat.at[19, "local_patient_id"] + " ", "whitespace_padded_id",
         "Trimmed so the join to appointments still works")
    pat.at[20, "date_of_birth"] = ""
    pat.at[20, "sex"] = ""
    pat.at[20, "nhs_number"] = ""
    key.append(key_row("patients", pat.at[20, "local_patient_id"], "mostly_empty_row",
                       "DOB, sex and NHS number all blank", Q))
    # same NHS number on two different local IDs (merge failure in the PAS)
    pmod(21, "nhs_number", pat.at[22, "nhs_number"], "nhs_on_two_patients",
         "Flagged: one NHS number, two local IDs")
    # Unicode in names isn't a column here, so put it in a postcode with a non-breaking space
    pmod(23, "postcode", pat.at[23, "postcode"].replace(" ", " "), "non_breaking_space",
         "Normalised to the AA9 9AA format")

    # ---- appointments
    amod(0, "appointment_date", "09/15/2026", "us_date_format", "Rejected (month 15) - never parsed as 9 Mar")
    amod(1, "appointment_date", "2026-02-30", "impossible_date")
    amod(2, "appointment_date", "2099-12-31", "sentinel_future_date", "Excluded from model population (no outcome)")
    amod(3, "appointment_date", "1900-01-01", "sentinel_past_date")
    amod(4, "appointment_time", "25:15", "invalid_time")
    amod(5, "appointment_time", "9.30am", "free_text_time", "Parsed to 09:30 or rejected")
    amod(6, "attendance_status", "8", "unknown_cds_code", "Rejected: 8 is not a valid attended/DNA code")
    amod(7, "attendance_status", "0", "not_yet_happened_code", "Excluded from model population (code 0)")
    amod(8, "attendance_status", "9", "not_known_code", "Excluded from model population")
    amod(9, "attendance_status", "DNA - patient rang after", "free_text_status", "Unmapped -> gate stops or reject")
    amod(10, "first_attendance", "5", "invalid_first_attendance")
    amod(11, "consultation_medium", "Telephone/Video", "ambiguous_medium", "Unmapped value flagged")
    amod(12, "cancellation_date", "2020-01-01", "cancel_before_booking", "Consistency check flags it")
    amod(13, "cancellation_date", app.at[13, "appointment_date"], "cancel_on_attended",
         "Flagged: cancellation date on an attended/DNA appointment")
    amod(14, "extract_timestamp", "2026-13-01 25:61:00", "invalid_timestamp")
    amod(15, "clinic_code", "gsur01", "lowercase_clinic_code", "Upper-cased and matched, or rejected as orphan")
    amod(16, "nhs_number", "9991234560" if app.at[16, "nhs_number"] != "9991234560" else "9991234579",
         "nhs_mismatch_with_master", "Consistency check: NHS number does not match patient master")
    amod(17, "booking_date", "", "missing_booking_date")
    amod(18, "local_patient_id", "", "missing_patient_id")
    # same appointment_id, same extract time, different content (true conflict, not a later version)
    dup = app.iloc[[19]].copy()
    dup["attendance_status"] = "5" if app.at[19, "attendance_status"] != "5" else "3"
    dup["local_patient_id"] = pat.at[30, "local_patient_id"]
    dup["nhs_number"] = pat.at[30, "nhs_number"]
    key.append(key_row("appointments", app.at[19, "appointment_id"], "conflicting_duplicate_id",
                       "Same ID and extract_timestamp, different patient and outcome",
                       "Both rows rejected or flagged - cannot tell which is right"))
    # whole-day double delivery (same file content appended twice for one day)
    day = app["appointment_date"].iloc[1500]
    redeliver = app[app["appointment_date"].eq(day)].copy()
    key.append(key_row("appointments", f"date={day}", "day_delivered_twice",
                       f"{len(redeliver)} rows for {day} repeated exactly", "Exact-duplicate check removes them"))
    # an extract dated before the appointment it reports an outcome for
    amod(20, "extract_timestamp", (pd.Timestamp(app.at[20, "appointment_date"]) - pd.Timedelta(days=3))
         .strftime("%Y-%m-%d %H:%M:%S"), "outcome_before_event",
         "Flagged: attendance recorded in an extract taken before the appointment")
    app = pd.concat([app, dup, redeliver], ignore_index=True)

    # ---- reminders
    r = rem.reset_index(drop=True)
    orphan = {"appointment_id": "OAP99999999", "sent_datetime": "2026-08-01 10:00:00",
              "channel": "SMS", "delivery_status": "Delivered"}
    clean_ids = set(app["appointment_id"].iloc[100:1400])  # rows untouched by the faults above
    late_i = r.index[r["appointment_id"].isin(clean_ids)][0]
    a_date = app.loc[app["appointment_id"].eq(r.at[late_i, "appointment_id"]), "appointment_date"].iloc[0]
    r.at[late_i, "sent_datetime"] = (pd.Timestamp(a_date) + pd.Timedelta(days=2)).strftime("%Y-%m-%d %H:%M:%S")
    ch_i, st_i = [i for i in r.index if i != late_i][:2]
    r.at[ch_i, "channel"] = "Carrier pigeon"
    r.at[st_i, "delivery_status"] = "Pending"
    r = pd.concat([r, pd.DataFrame([orphan])], ignore_index=True)
    key += [key_row("sms_reminders", "OAP99999999", "orphan_reminder", "No such appointment", "Referential check"),
            key_row("sms_reminders", r.at[late_i, "appointment_id"], "reminder_after_appointment",
                    "Sent 2 days after the appointment", "Not counted as reminder_delivered"),
            key_row("sms_reminders", r.at[ch_i, "appointment_id"], "unknown_channel", "channel = Carrier pigeon", "Flagged"),
            key_row("sms_reminders", r.at[st_i, "appointment_id"], "unknown_delivery_status", "Pending", "Flagged")]

    notes = """# Pack 3: Data faults not in the original set

**Tests:** whether the DQ gate catches faults it has never seen. The original generator injected
blank and bad-check-digit NHS numbers, a future DOB, lower-case postcodes, "Female" for sex, UK
dates, text attendance codes, swapped dates, `XXXX99` clinics, `PAT9999999`, code `Q`, earlier
extract versions and exact duplicates. **None of those are repeated here.**

**Planted (about 50 faults):**
- **NHS numbers:** spaces, hyphens, Excel scientific notation, all zeros, 9 digits, one NHS number
  on two local IDs, a mismatch against the patient master.
- **Dates:** US format, 30 February, 1900 and 2099 sentinels, ISO with a timezone, a 25:15 time,
  "9.30am".
- **Codes:** CDS attendance codes 0, 8 and 9 and free text; `first_attendance` = 5; deciles 0, 11
  and 3.5; ethnic "99" and "Not stated"; sex "Other"; `has_mobile` "Maybe"; "Telephone/Video".
- **Numbers:** negative distance, a comma decimal.
- **Postcodes:** BFPO, trailing junk, a non-breaking space.
- **IDs:** a whitespace-padded patient ID, a lower-case clinic code.
- **Consistency:** cancellation before booking, a cancellation date on an attended appointment, an
  outcome in an extract taken before the appointment, an appointment ID with conflicting content,
  a whole day delivered twice.
- **Reminders:** an orphan, one sent after the appointment, an unknown channel, an unknown status.

**Pass criteria:** go through `answer_key.csv` line by line against `audit.dq_rejects` and
`audit.dq_results`. Every row should be caught or correctly normalised. Anything that reaches
`clean.*` unchanged and wrong is a gap to fix in `transform.py`. The run is *expected* to stop on
at least one FAIL (unmapped sex, has_mobile or status). Re-run with `--force` to see the rest.
"""
    return write(out / "03_new_data_faults", pat, cln, app, r, key, notes)


# ================================================================ PACK 4
def pack_operational_shocks(out, rng):
    """Real-world events that create outliers in clinic_daily and the Power BI dashboard."""
    ids, key = Ids(), []
    cln = make_clinics(rng)
    pat = base_patients(3500, rng, ids)
    snow_day, outage_day, strike_days = "2026-11-24", "2026-10-14", pd.bdate_range("2026-09-21", "2026-09-23")
    closed_clinic = "CARD02"

    def override(df, rng):
        st = df["status"].copy()
        d = df["dt"].dt.strftime("%Y-%m-%d")
        snow = d.eq(snow_day) & df["medium"].eq("Face to face")
        st[snow] = np.where(rng.random(snow.sum()) < 0.80, "3", st[snow])
        strike = d.isin(strike_days.strftime("%Y-%m-%d"))
        st[strike] = "4"
        closed = df["clinic_code"].eq(closed_clinic) & d.between("2026-10-01", "2026-10-31")
        st[closed] = "4"
        return st

    app = build_appts(pat, cln, 15000, rng, ids, status_override=override)
    # IT outage: outcomes never keyed for one day
    out_mask = app["appointment_date"].eq(outage_day)
    app.loc[out_mask, "attendance_status"] = ""
    # a clinic-booking-error: one Dermatology clinic double-booked 3x its normal volume on one day
    surge_day = "2026-08-19"
    surge = app[app["clinic_code"].eq("DERM01")].head(1)
    burst = pd.concat([surge] * 60, ignore_index=True)
    burst["appointment_id"] = [ids.appointment() for _ in range(len(burst))]
    burst["appointment_date"] = surge_day
    burst["appointment_time"] = (pd.Timestamp("09:00") + pd.to_timedelta(np.arange(60) % 32 * 15, unit="min")).strftime("%H:%M")
    pick = pat.sample(60, random_state=3)
    burst["local_patient_id"] = pick["local_patient_id"].to_numpy()
    burst["nhs_number"] = pick["nhs_number"].to_numpy()
    burst["attendance_status"] = rng.choice(["5", "3"], 60, p=[0.6, 0.4])
    burst["booking_date"] = "2026-08-18"
    # fix (Dec 2026): the copied row carried its own extract_timestamp (3 Jul), which put an outcome in an
    # extract taken before the appointment. The pipeline rightly quarantined all 60 rows, so the surge
    # never reached clinic_daily. Stamp them with an extract after the surge day instead.
    burst["extract_timestamp"] = "2026-08-21 02:00:00"
    app = pd.concat([app, burst], ignore_index=True)
    rem = reminders_for(app, pat, rng)
    # reminder system sent every reminder for one week at 03:00 (a scheduler bug)
    wk = pd.to_datetime(rem["sent_datetime"]).between("2026-10-26", "2026-10-31")
    rem.loc[wk, "sent_datetime"] = pd.to_datetime(rem.loc[wk, "sent_datetime"]).dt.normalize().add(
        pd.Timedelta(hours=3)).dt.strftime("%Y-%m-%d %H:%M:%S")

    def day_rate(d):
        k = app[app["appointment_date"].eq(d) & app["attendance_status"].isin(["3", "5", "6", "7"])]
        return k["attendance_status"].isin(["3", "7"]).mean() if len(k) else float("nan")

    key += [
        key_row("appointments", f"date={snow_day}", "snow_day",
                f"~80% of face-to-face appointments DNA (day rate {day_rate(snow_day):.0%})",
                "clinic_daily spike; should NOT be learned as patient behaviour - exclude or flag the day before retraining"),
        key_row("appointments", f"date={outage_day}", "it_outage_no_outcomes",
                f"{int(out_mask.sum())} appointments with blank attendance_status",
                "Excluded from model population; DQ completeness WARN for that day"),
        key_row("appointments", "dates=2026-09-21..23", "industrial_action",
                "All appointments cancelled by provider (code 4)", "Zero DNAs those days; capacity chart dips"),
        key_row("clinics", closed_clinic, "clinic_closed_for_month", "All October appointments provider-cancelled",
                "Clinic shows 0 attended / 0 DNA in October"),
        key_row("appointments", f"DERM01 {surge_day}", "booking_surge",
                "60 extra appointments in one clinic-day, all booked the day before, 40% DNA",
                "clinic_daily outlier; plausibility on slots per session"),
        key_row("sms_reminders", "2026-10-26..31", "reminders_sent_at_3am", "All reminders that week at 03:00",
                "Reminders still count as delivered; worth a WARN on send-time distribution"),
    ]
    notes = f"""# Pack 4: Operational shocks

**Tests:** whether `mart.clinic_daily` and the Power BI dashboard show real-world events clearly,
and whether these days are kept out of retraining so the model doesn't learn them as patient
behaviour.

**Planted:**
- A snow day ({snow_day}): about 80% of face-to-face appointments are DNAs.
- An IT outage ({outage_day}): no outcomes were recorded.
- Industrial action (21–23 Sep 2026): everything was cancelled by the provider.
- Clinic {closed_clinic} was closed for all of October.
- A booking surge on {surge_day}: 60 extra appointments in one Dermatology clinic, booked the day
  before.
- A reminder scheduler bug sent every reminder for one week at 03:00.

**Pass criteria:**
- The load succeeds, with possible WARNs.
- Each event is visible on the dashboard's daily trend.
- The snow day and outage day can be excluded with a "known incident" filter before retraining.
"""
    return write(out / "04_operational_shocks", pat, cln, app, rem, key, notes)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outlier_datasets")
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args()
    out = Path(a.out)
    rng = np.random.default_rng(a.seed)
    for name, fn in [("01_extreme_values", pack_extreme_values), ("02_distribution_drift", pack_drift),
                     ("03_new_data_faults", pack_bad_data), ("04_operational_shocks", pack_operational_shocks)]:
        print(name, fn(out, rng))


if __name__ == "__main__":
    main()
