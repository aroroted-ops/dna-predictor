"""Synthetic outpatient data generator.

Produces four CSV extracts shaped like what a trust's Patient Administration
System (PAS) and SMS reminder service would export:

    patients_raw.csv      demographics (one row per patient, some duplicates)
    clinics_raw.csv       clinic reference data
    appointments_raw.csv  outpatient appointments with attendance outcome
    sms_reminders_raw.csv reminder messages sent before appointments

DNA (did not attend) risk is driven by realistic, published-style factors:
age, deprivation, booking lead time, previous DNAs (via a hidden per-patient
propensity), specialty, day/time, consultation medium, distance, reminders and
season. Deliberate data quality problems are injected so the ETL's checks have
something to catch. Every value is fake. NHS numbers are in the reserved
999 test range.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from dna.nhs_number import generate_test_numbers

# code, name, share of adult activity, DNA log-odds adjustment, follow-up share, telephone share
SPECIALTIES = [
    ("100", "General Surgery", 0.09, 0.00, 0.55, 0.15),
    ("101", "Urology", 0.06, -0.05, 0.60, 0.20),
    ("110", "Trauma and Orthopaedics", 0.12, -0.05, 0.60, 0.10),
    ("120", "ENT", 0.07, 0.05, 0.50, 0.10),
    ("130", "Ophthalmology", 0.12, -0.25, 0.70, 0.02),
    ("300", "General Internal Medicine", 0.06, 0.10, 0.55, 0.25),
    ("301", "Gastroenterology", 0.07, 0.10, 0.60, 0.30),
    ("320", "Cardiology", 0.08, -0.10, 0.60, 0.25),
    ("330", "Dermatology", 0.08, 0.15, 0.50, 0.15),
    ("340", "Respiratory Medicine", 0.06, 0.10, 0.60, 0.25),
    ("420", "Paediatrics", 0.08, 0.30, 0.55, 0.15),
    ("502", "Gynaecology", 0.07, 0.15, 0.45, 0.15),
    ("800", "Clinical Oncology", 0.04, -0.60, 0.80, 0.30),
]
SPEC_ABBR = {"100": "GSUR", "101": "UROL", "110": "TRAU", "120": "ENTS", "130": "OPHT",
             "300": "GIMD", "301": "GAST", "320": "CARD", "330": "DERM", "340": "RESP",
             "420": "PAED", "502": "GYNA", "800": "ONCO"}
SITES = [("RXX01", "City General Hospital"),
         ("RXX02", "Northside Community Hospital"),
         ("RXX03", "Riverside Treatment Centre")]
# Fictional geography: real latitude/longitude (so maps draw) but invented "ZZ" postcodes, which do not
# exist in the UK. City General is the centre; the supplied distance_km in the extract is to City General.
CITY_CENTRE = (53.0000, -1.4000)
SITE_GEO = {"RXX01": ("ZZ1 0AA", 0.0, 0.0), "RXX02": ("ZZ2 0AB", 6.5, 0.0),   # km north, km east
            "RXX03": ("ZZ3 0AD", -3.5, 3.6)}

# NHS Data Dictionary ethnic category codes (used later for fairness checks only)
ETHNIC_CODES = ["A", "B", "C", "D", "E", "F", "G", "H", "J", "K", "L", "M", "N", "P", "R", "S", "Z"]
ETHNIC_PROBS = [0.74, 0.01, 0.04, 0.005, 0.005, 0.01, 0.01, 0.025, 0.02, 0.01, 0.01,
                0.008, 0.012, 0.005, 0.01, 0.01, 0.05]

# CDS "Attended or did not attend" codes
ATT_TEXT = {"5": "Attended", "6": "Attended late", "7": "Arrived late - not seen",
            "3": "DNA", "2": "Cancelled by patient", "4": "Cancelled by provider"}

POSTCODE_LETTERS = list("ABDEFGHJLNPQRSTUWXYZ")


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _calibrate_shift(logit: np.ndarray, target: float) -> float:
    """Find a constant to add to the logits so the mean probability equals target."""
    lo, hi = -10.0, 10.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if _sigmoid(logit + mid).mean() > target:
            hi = mid
        else:
            lo = mid
    return (lo + hi) / 2


def make_patients(n: int, ref_date: pd.Timestamp, rng: np.random.Generator) -> pd.DataFrame:
    bands = [(0, 15, 0.10), (16, 29, 0.12), (30, 44, 0.15), (45, 64, 0.28), (65, 79, 0.23), (80, 95, 0.12)]
    b = rng.choice(len(bands), size=n, p=[x[2] for x in bands])
    lo = np.array([bands[i][0] for i in b])
    hi = np.array([bands[i][1] for i in b])
    age_years = lo + rng.random(n) * (hi - lo + 1)
    dob = ref_date - pd.to_timedelta((age_years * 365.25).astype(int), unit="D")

    sex = rng.choice(["1", "2", "9"], size=n, p=[0.458, 0.540, 0.002])
    decile = rng.integers(1, 11, size=n)
    # more deprived areas tend to be urban and closer to the main sites
    distance = np.clip(rng.lognormal(np.log(6 + 0.4 * decile), 0.7), 0.3, 80).round(1)
    has_mobile = rng.random(n) < np.where(age_years >= 75, 0.70, 0.90)
    ethnic = rng.choice(ETHNIC_CODES, size=n, p=np.array(ETHNIC_PROBS) / sum(ETHNIC_PROBS))

    outward = [f"ZZ{d}" for d in rng.integers(1, 30, size=n)]
    inward = [f"{d}{a}{c}" for d, a, c in zip(rng.integers(0, 10, size=n),
                                              rng.choice(POSTCODE_LETTERS, size=n),
                                              rng.choice(POSTCODE_LETTERS, size=n))]
    return pd.DataFrame({
        "local_patient_id": [f"PAT{i:07d}" for i in range(1, n + 1)],
        "nhs_number": rng.permutation(generate_test_numbers(n, rng)),
        "date_of_birth": dob,
        "sex": sex,
        "postcode": [f"{o} {i}" for o, i in zip(outward, inward)],
        "deprivation_decile": decile,
        "ethnic_category": ethnic,
        "has_mobile": np.where(has_mobile, "Y", "N"),
        "distance_km": distance,
        # hidden: never written out
        "_age_ref": age_years,
        "_propensity": rng.normal(0, 0.85, size=n),
    })


def _offset(lat0, lon0, north_km, east_km):
    return lat0 + north_km / 111.2, lon0 + east_km / (111.2 * np.cos(np.radians(lat0)))


def make_geography(patients: pd.DataFrame, seed: int):
    """Place each patient's home, give postcodes a district that matches where they are, and build
    the hospital site list and a postcode lookup in the slim format dna.geo reads (the synthetic
    stand-in for the ONS Postcode Directory). Uses its own random stream, so appointments are unchanged."""
    rng = np.random.default_rng(seed + 2000)
    n = len(patients)
    d = patients["distance_km"].to_numpy(dtype=float)
    theta = rng.uniform(0, 2 * np.pi, n)
    lat, lon = _offset(*CITY_CENTRE, d * np.cos(theta), d * np.sin(theta))
    ring = np.digitize(d, [2, 4, 7, 12, 20])                 # 6 distance rings
    sector = (theta / (2 * np.pi) * 5).astype(int) % 5        # 5 compass sectors
    district = ring * 5 + sector + 1                          # ZZ1 .. ZZ30
    inward = patients["postcode"].str.split(" ").str[1]
    p = patients.copy()
    p["postcode"] = [f"ZZ{k} {i}" for k, i in zip(district, inward)]

    sites = []
    for code, name in SITES:
        pc, north, east = SITE_GEO[code]
        sites.append({"site_code": code, "site_name": name, "postcode": pc,
                      "latitude": _offset(*CITY_CENTRE, north, east)[0],
                      "longitude": _offset(*CITY_CENTRE, north, east)[1]})
    sites = pd.DataFrame(sites)
    homes = pd.DataFrame({"postcode": p["postcode"], "latitude": lat.round(6), "longitude": lon.round(6),
                          "lsoa_code": [f"Z99{k:03d}{i[0]}" for k, i in zip(district, inward)],
                          "imd_decile": p["deprivation_decile"].astype(int)})
    homes = homes[~homes["postcode"].isin(sites["postcode"])].drop_duplicates("postcode")
    homes = homes[rng.random(len(homes)) > 0.005]             # ~0.5% not in the lookup, as with real directories
    lookup = pd.concat([sites[["postcode", "latitude", "longitude"]].assign(lsoa_code="Z99000A", imd_decile=5),
                        homes], ignore_index=True)
    return p, sites[["site_code", "site_name", "postcode"]], lookup


def make_clinics(rng: np.random.Generator) -> pd.DataFrame:
    rows = []
    for code, name, *_ in SPECIALTIES:
        for i in range(1, int(rng.integers(2, 6)) + 1):
            site_code, site_name = SITES[int(rng.integers(0, len(SITES)))]
            rows.append({
                "clinic_code": f"{SPEC_ABBR[code]}{i:02d}",
                "clinic_name": f"{name} Clinic {i}",
                "treatment_function_code": code,
                "specialty_name": name,
                "site_code": site_code,
                "site_name": site_name,
                "slot_minutes": int(rng.choice([15, 20, 30], p=[0.4, 0.3, 0.3])),
            })
    return pd.DataFrame(rows)


def make_appointments(patients, clinics, n, start, end, target_dna_rate, rng, id_offset: int = 0):
    # --- who: heavier users are older; each patient has a "home" specialty ---
    age = patients["_age_ref"].to_numpy()
    w = rng.gamma(0.7, 1.0, size=len(patients)) * np.select([age >= 65, age >= 45], [1.6, 1.2], 1.0)
    pidx = rng.choice(len(patients), size=n, p=w / w.sum())

    spec_codes = np.array([s[0] for s in SPECIALTIES])
    adult_mask = spec_codes != "420"
    adult_p = np.array([s[2] for s in SPECIALTIES])[adult_mask]
    adult_p = adult_p / adult_p.sum()
    child_codes, child_p = np.array(["420", "120", "130"]), np.array([0.7, 0.15, 0.15])

    def pick_spec(is_child):
        out = np.empty(len(is_child), dtype=object)
        out[~is_child] = rng.choice(spec_codes[adult_mask], size=(~is_child).sum(), p=adult_p)
        out[is_child] = rng.choice(child_codes, size=is_child.sum(), p=child_p)
        return out

    home_spec = pick_spec(age < 16)
    spec = home_spec[pidx]
    switch = rng.random(n) < 0.2
    spec[switch] = pick_spec(age[pidx][switch] < 16)

    # --- where: a clinic of that specialty ---
    clinic_by_spec = clinics.groupby("treatment_function_code")["clinic_code"].apply(list).to_dict()
    clinic = np.array([clinic_by_spec[s][int(rng.integers(0, len(clinic_by_spec[s])))] for s in spec])

    # --- when: weekdays, quieter in August and December, fewer slots over lunch ---
    days = pd.bdate_range(start, end)
    month_w = np.where(days.month == 8, 0.85, np.where(days.month == 12, 0.75, 1.0))
    appt_day = days[rng.choice(len(days), size=n, p=month_w / month_w.sum())]
    slots = pd.timedelta_range("08:30:00", "16:45:00", freq="15min")
    slot_w = np.array([0.5 if pd.Timedelta("12:30:00") <= s < pd.Timedelta("13:30:00") else 1.0 for s in slots])
    appt_dt = appt_day + slots[rng.choice(len(slots), size=n, p=slot_w / slot_w.sum())]

    sp = {s[0]: s for s in SPECIALTIES}
    fu_share = np.array([sp[s][4] for s in spec])
    phone_share = np.array([sp[s][5] for s in spec])
    spec_adj = np.array([sp[s][3] for s in spec])

    is_first = rng.random(n) >= fu_share
    r = rng.random(n)
    medium = np.where(r < phone_share, "Telephone", np.where(r < phone_share + 0.03, "Video", "Face to face"))

    # --- lead time: first appointments include a 2-week-wait (urgent) subset ---
    lead = np.where(is_first, rng.gamma(2.0, 22.0, n), rng.gamma(4.0, 15.0, n))
    urgent = is_first & (rng.random(n) < 0.08)
    lead[urgent] = rng.integers(3, 14, size=urgent.sum())
    lead = np.clip(np.round(lead), 1, 365).astype(int)
    booking_date = appt_dt.normalize() - pd.to_timedelta(lead, unit="D")

    # --- reminders: SMS programme expands in April 2025 ---
    p_age = age[pidx]
    mobile = patients["has_mobile"].to_numpy()[pidx] == "Y"
    rollout = np.where(appt_dt < pd.Timestamp("2025-04-01"), 0.55, 0.90)
    reminder_sent = mobile & (lead >= 4) & (rng.random(n) < rollout)
    reminder_delivered = reminder_sent & (rng.random(n) < 0.95)

    # --- DNA risk model (log-odds) ---
    decile = patients["deprivation_decile"].to_numpy()[pidx]
    dist = patients["distance_km"].to_numpy()[pidx]
    male = patients["sex"].to_numpy()[pidx] == "1"
    hour = appt_dt.hour.to_numpy()
    dow = appt_dt.day_of_week.to_numpy()
    month = appt_dt.month.to_numpy()

    logit = (
        patients["_propensity"].to_numpy()[pidx]
        + np.select([p_age < 16, p_age < 30, p_age < 45, p_age < 65, p_age < 80], [0.20, 0.55, 0.25, 0.0, -0.20], 0.05)
        + (5.5 - decile) * 0.09
        + 0.25 * np.log1p(lead / 14)
        + np.where(is_first, 0.0, 0.15)
        + spec_adj
        + np.select([dow == 0, dow == 4], [0.10, 0.12], 0.0)
        + np.select([hour < 9, hour >= 15], [0.15, 0.10], 0.0)
        + np.select([medium == "Telephone", medium == "Video"], [-0.30, 0.10], 0.0)
        - 0.35 * reminder_delivered
        + 0.12 * np.log1p(dist / 10)
        + np.select([month == 12, month == 8, month == 1], [0.20, 0.10, 0.05], 0.0)
        + 0.08 * male
    )
    p_dna = _sigmoid(logit + _calibrate_shift(logit, target_dna_rate))

    # --- outcomes ---
    u = rng.random(n)
    p_pcancel = 0.05 * (1 + lead / 120)
    p_hcancel = 0.045
    status = np.full(n, "", dtype=object)
    status[u < p_pcancel] = "2"
    status[(u >= p_pcancel) & (u < p_pcancel + p_hcancel)] = "4"
    open_ = status == ""
    dna = open_ & (rng.random(n) < p_dna)
    status[dna] = np.where(rng.random(dna.sum()) < 0.9, "3", "7")
    att = open_ & ~dna
    status[att] = np.where(rng.random(att.sum()) < 0.96, "5", "6")

    cancelled = np.isin(status, ["2", "4"])
    frac = rng.random(n)
    cancel_date = booking_date + pd.to_timedelta((frac * lead).astype(int), unit="D")

    appts = pd.DataFrame({
        "appointment_id": [f"APT{i:08d}" for i in range(id_offset + 1, id_offset + n + 1)],
        "local_patient_id": patients["local_patient_id"].to_numpy()[pidx],
        "nhs_number": patients["nhs_number"].to_numpy()[pidx],
        "clinic_code": clinic,
        "appointment_date": appt_dt.strftime("%Y-%m-%d"),
        "appointment_time": appt_dt.strftime("%H:%M"),
        "booking_date": booking_date.strftime("%Y-%m-%d"),
        "attendance_status": status,
        "first_attendance": np.where(is_first, "1", "2"),
        "consultation_medium": medium,
        "cancellation_date": np.where(cancelled, cancel_date.strftime("%Y-%m-%d"), ""),
        "_p_dna": p_dna,
        "extract_timestamp": (appt_dt.normalize() + pd.to_timedelta(rng.integers(1, 4, n), unit="D")
                              + pd.Timedelta("02:00:00")).strftime("%Y-%m-%d %H:%M:%S"),
    })

    # reminders are only sent for appointments not cancelled more than 3 days ahead
    send_dt = appt_dt.normalize() - pd.Timedelta(days=3) + pd.to_timedelta(rng.integers(9 * 60, 18 * 60, n), unit="min")
    keep = reminder_sent & ~(cancelled & (cancel_date < send_dt.normalize()))
    reminders = pd.DataFrame({
        "appointment_id": appts["appointment_id"].to_numpy()[keep],
        "sent_datetime": send_dt[keep].strftime("%Y-%m-%d %H:%M:%S"),
        "channel": "SMS",
        "delivery_status": np.where(reminder_delivered[keep], "Delivered", "Failed"),
    })
    return appts, reminders


def inject_issues(patients: pd.DataFrame, appts: pd.DataFrame, reminders: pd.DataFrame, rng):
    """Add the kinds of problems real PAS extracts contain."""
    p, a = patients.copy(), appts.copy()

    def pick(df, rate):
        return rng.random(len(df)) < rate

    # --- patients ---
    p.loc[pick(p, 0.003), "nhs_number"] = ""
    bad = pick(p, 0.002) & (p["nhs_number"].str.len() == 10)
    p.loc[bad, "nhs_number"] = p.loc[bad, "nhs_number"].str[:9] + p.loc[bad, "nhs_number"].str[9].map(
        lambda d: str((int(d) + 1) % 10))
    p.loc[pick(p, 0.001), "date_of_birth"] = ""
    fut = pick(p, 0.0003)
    p.loc[fut, "date_of_birth"] = "2031-05-17"
    m = pick(p, 0.05)
    p.loc[m, "sex"] = p.loc[m, "sex"].map({"1": "M", "2": "Female", "9": "U"})
    m = pick(p, 0.05)
    p.loc[m, "postcode"] = p.loc[m, "postcode"].str.lower().str.replace(" ", "", regex=False)
    p.loc[pick(p, 0.01), "deprivation_decile"] = ""
    p = pd.concat([p, p.sample(frac=0.002, random_state=1)], ignore_index=True)  # duplicate rows

    # --- appointments ---
    m = pick(a, 0.08)  # UK-style dates from a second feed
    for c in ["appointment_date", "booking_date"]:
        a.loc[m, c] = pd.to_datetime(a.loc[m, c]).dt.strftime("%d/%m/%Y")
    m = pick(a, 0.02)
    a.loc[m, "attendance_status"] = a.loc[m, "attendance_status"].map(ATT_TEXT)
    m = pick(a, 0.03)
    a.loc[m, "consultation_medium"] = a.loc[m, "consultation_medium"].str.lower() + " "
    a.loc[pick(a, 0.001), "attendance_status"] = ""
    m = pick(a, 0.0008) & ~a["appointment_date"].str.contains("/")
    a.loc[m, ["booking_date", "appointment_date"]] = a.loc[m, ["appointment_date", "booking_date"]].to_numpy()
    a.loc[pick(a, 0.0005), "clinic_code"] = "XXXX99"
    a.loc[pick(a, 0.0005), "local_patient_id"] = "PAT9999999"
    m = pick(a, 0.0002)
    a.loc[m, "attendance_status"] = "Q"

    # earlier extract versions of the same appointment (status not yet recorded)
    older = a.sample(frac=0.003, random_state=2).copy()
    older["extract_timestamp"] = (pd.to_datetime(older["extract_timestamp"]) - pd.Timedelta(days=5)).dt.strftime("%Y-%m-%d %H:%M:%S")
    older["attendance_status"] = ""
    a = pd.concat([a, older, a.sample(frac=0.004, random_state=3)], ignore_index=True)  # + exact dupes
    a = a.sample(frac=1.0, random_state=4).reset_index(drop=True)

    r = pd.concat([reminders, reminders.sample(frac=0.002, random_state=5)], ignore_index=True)
    return p, a, r


def make_upcoming(patients, clinics, n_hist, start, end, days, target_dna_rate, seed, id_offset):
    """Booked appointments for the `days` after the extract date, with outcomes blanked.

    Uses its own random stream so the historical data is identical with or without it.
    The extract is taken at 02:00 the day after `end`, which is the "as of" date.
    """
    rng = np.random.default_rng(seed + 1000)
    as_of = pd.Timestamp(end) + pd.Timedelta(days=1)
    hist_days = (pd.Timestamp(end) - pd.Timestamp(start)).days + 1
    n = int(round(n_hist * days / hist_days * 1.15))  # extra, because some are booked after the extract
    up_end = (as_of + pd.Timedelta(days=days - 1)).strftime("%Y-%m-%d")
    up, _ = make_appointments(patients, clinics, n, as_of.strftime("%Y-%m-%d"), up_end, target_dna_rate, rng,
                              id_offset=id_offset)
    up = up[pd.to_datetime(up["booking_date"]) < as_of].copy()  # not booked yet at extract time
    cancelled_known = up["attendance_status"].isin(["2", "4"]) & (pd.to_datetime(up["cancellation_date"]) < as_of)
    up.loc[~cancelled_known, ["attendance_status", "cancellation_date"]] = ""
    up["extract_timestamp"] = (as_of + pd.Timedelta("02:00:00")).strftime("%Y-%m-%d %H:%M:%S")
    return up.reset_index(drop=True), as_of


def generate(out_dir: str | Path = "data/raw", n_appointments: int = 200_000, n_patients: int | None = None,
             seed: int = 42, start: str = "2024-07-01", end: str = "2026-06-30",
             target_dna_rate: float = 0.075, messy: bool = True, upcoming_days: int = 28) -> dict:
    rng = np.random.default_rng(seed)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    n_patients = n_patients or max(500, int(n_appointments * 0.3))

    patients = make_patients(n_patients, pd.Timestamp(start), rng)
    clinics = make_clinics(rng)
    appts, reminders = make_appointments(patients, clinics, n_appointments, start, end, target_dna_rate, rng)

    # the extract is taken at 02:00 the day after `end`: no row can have been extracted later than that
    snapshot = (pd.Timestamp(end) + pd.Timedelta(days=1, hours=2)).strftime("%Y-%m-%d %H:%M:%S")
    appts["extract_timestamp"] = appts["extract_timestamp"].where(appts["extract_timestamp"] <= snapshot, snapshot)

    patients, sites, lookup = make_geography(patients, seed)
    patients_out = patients.drop(columns=["_age_ref", "_propensity"]).copy()
    patients_out["date_of_birth"] = patients_out["date_of_birth"].dt.strftime("%Y-%m-%d")
    patients_out["deprivation_decile"] = patients_out["deprivation_decile"].astype(str)
    # the hidden "true" DNA probability is kept apart from the extracts (benchmarking only)
    truth_dir = out.parent / "truth"
    truth_dir.mkdir(parents=True, exist_ok=True)
    appts[["appointment_id", "_p_dna"]].rename(columns={"_p_dna": "true_p_dna"}).to_csv(
        truth_dir / "appointments_truth.csv", index=False)
    appts = appts.drop(columns="_p_dna")
    if messy:
        patients_out, appts, reminders = inject_issues(patients_out, appts, reminders, rng)

    # ---- upcoming (booked) appointments after the extract date: outcome not yet known ----
    if upcoming_days > 0:
        up, as_of = make_upcoming(patients, clinics, n_appointments, start, end, upcoming_days, target_dna_rate,
                                  seed, id_offset=10_000_000)
        up[["appointment_id", "_p_dna"]].rename(columns={"_p_dna": "true_p_dna"}).to_csv(
            truth_dir / "appointments_truth.csv", mode="a", header=False, index=False)
        appts = pd.concat([appts, up.drop(columns="_p_dna")], ignore_index=True)

    files = {
        "patients": out / "patients_raw.csv",
        "clinics": out / "clinics_raw.csv",
        "appointments": out / "appointments_raw.csv",
        "reminders": out / "sms_reminders_raw.csv",
        "sites": out / "sites_raw.csv",
        "postcode_lookup": out / "postcode_lookup.csv",
    }
    patients_out.to_csv(files["patients"], index=False)
    clinics.to_csv(files["clinics"], index=False)
    appts.to_csv(files["appointments"], index=False)
    reminders.to_csv(files["reminders"], index=False)
    sites.to_csv(files["sites"], index=False)
    lookup.to_csv(files["postcode_lookup"], index=False)
    return {k: (str(v), len(pd.read_csv(v, dtype=str))) for k, v in files.items()}


def main(argv=None):
    ap = argparse.ArgumentParser(description="Generate synthetic NHS outpatient extracts")
    ap.add_argument("--out", default="data/raw")
    ap.add_argument("--n", type=int, default=200_000, help="number of appointments")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dna-rate", type=float, default=0.075)
    ap.add_argument("--clean", action="store_true", help="skip injected data quality issues")
    ap.add_argument("--upcoming-days", type=int, default=28, help="days of booked future appointments")
    args = ap.parse_args(argv)
    for k, (path, rows) in generate(args.out, args.n, seed=args.seed, target_dna_rate=args.dna_rate,
                                    messy=not args.clean, upcoming_days=args.upcoming_days).items():
        print(f"{k:13s} {rows:>8,d} rows -> {path}")


if __name__ == "__main__":
    main()
