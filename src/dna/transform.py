"""Transform: raw (text) -> clean (typed, standardised, validated).

Each function takes a raw DataFrame, a DQLog and the mapping's value maps, and
returns the clean DataFrame. Failing rows are quarantined through the DQLog.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from dna import nhs_number
from dna.dq import DQLog
from dna.schema import REF_ATTENDANCE

VALID_ATT = {r[0]: r for r in REF_ATTENDANCE}
ETHNIC_VALID = set("ABCDEFGHJKLMNPRSZ")
POSTCODE_RE = re.compile(r"^[A-Z]{1,2}[0-9][A-Z0-9]? [0-9][A-Z]{2}$")


def parse_dates(s: pd.Series, formats: list[str]) -> pd.Series:
    """Try each format in order; values that match none become NaT.

    ISO timestamps on a date field ("1984-07-23T00:00:00Z") are cut to their date part. A US-style
    date is only caught when it cannot be a UK date (07/23/1984); 07/04/1984 would read as 7 April.
    """
    out = pd.Series(pd.NaT, index=s.index, dtype="datetime64[ns]")
    s = s.fillna("").astype(str).str.strip()
    iso = s.str.match(r"^\d{4}-\d{2}-\d{2}T")
    s = s.where(~iso, s.str[:10])
    for fmt in formats:
        todo = out.isna() & (s != "")
        if not todo.any():
            break
        out.loc[todo] = pd.to_datetime(s[todo], format=fmt, errors="coerce")
    return out


def _map(s: pd.Series, mapping: dict, keep_unmapped: bool = True) -> pd.Series:
    key = s.fillna("").astype(str).str.strip().str.lower()
    mapped = key.map({str(k).lower(): v for k, v in mapping.items()})
    return mapped.where(mapped.notna(), s if keep_unmapped else np.nan)


def _blank(s: pd.Series) -> pd.Series:
    return s.isna() | (s.astype(str).str.strip() == "")


TIME_RE = re.compile(r"^(\d{1,2})[:.](\d{2})(?::(\d{2}))?\s*([ap]\.?m\.?)?$", re.I)


def parse_times(s: pd.Series) -> pd.Series:
    """'14:30', '9:05', '09:30:00', '9.30am', '2.15 pm' -> Timedelta. Anything else (e.g. '25:15') -> NaT."""
    def one(v):
        m = TIME_RE.match(str(v).strip()) if isinstance(v, str) else None
        if not m:
            return pd.NaT
        h, mi, ap = int(m.group(1)), int(m.group(2)), (m.group(4) or "").lower().replace(".", "")
        if ap:
            if not 1 <= h <= 12:
                return pd.NaT
            h = (h % 12) + (12 if ap == "pm" else 0)
        if h > 23 or mi > 59:
            return pd.NaT
        return pd.Timedelta(hours=h, minutes=mi)
    return s.map(one).astype("timedelta64[ns]")


def normalise_nhs(s: pd.Series) -> pd.Series:
    """Strip spaces (incl. non-breaking), hyphens and dots between digit groups. Anything else is left as-is."""
    x = s.fillna("").astype(str).str.replace(r"[\s\u00a0\-]", "", regex=True)
    return x.where(x.str.fullmatch(r"\d+") | (x == ""), s.fillna("").astype(str).str.strip())


def nhs_ok(v: str) -> bool:
    """Modulus 11 AND not a placeholder such as 0000000000 (which passes modulus 11)."""
    return nhs_number.is_valid(v) and len(set(str(v))) > 1


# --------------------------------------------------------------------------- clinics
def clean_clinics(raw: pd.DataFrame, dq: DQLog, maps: dict) -> pd.DataFrame:
    t = "clean.clinics"
    df = dq.check(raw, _blank(raw["clinic_code"]), table=t, name="clinic_code present",
                  dimension="completeness", key="clinic_code")
    dup = df.duplicated("clinic_code", keep="last")
    dq.check(df, dup, table=t, name="clinic_code unique (kept last)", dimension="uniqueness", action="fix",
             threshold=0.05)
    df = df.loc[~dup].copy()
    df["clinic_code"] = df["clinic_code"].str.upper()
    df = dq.check(df, ~df["treatment_function_code"].str.fullmatch(r"\d{3}"), table=t,
                  name="treatment_function_code is 3 digits", dimension="validity", key="clinic_code")
    slot = pd.to_numeric(df["slot_minutes"], errors="coerce")
    bad = slot.isna() | (slot <= 0) | (slot > 240)
    dq.check(df, bad, table=t, name="slot_minutes 1–240 (defaulted to 15)", dimension="validity", action="fix",
             threshold=0.2)
    df["slot_minutes"] = slot.where(~bad, 15).astype(int)
    return df


# --------------------------------------------------------------------------- patients
def clean_patients(raw: pd.DataFrame, dq: DQLog, maps: dict, date_formats: list[str],
                   as_of: pd.Timestamp) -> pd.DataFrame:
    t, K = "clean.patients", "local_patient_id"
    raw = raw.assign(local_patient_id=raw[K].fillna("").astype(str).str.strip())
    df = dq.check(raw, _blank(raw[K]), table=t, name="local_patient_id present", dimension="completeness", key=K)
    exact = df.drop(columns=["load_batch_id", "source_file", "loaded_at"], errors="ignore").duplicated()
    dq.check(df, exact, table=t, name="exact duplicate rows removed", dimension="uniqueness", action="fix",
             threshold=0.02)
    df = df.loc[~exact.to_numpy()]
    dup = df.duplicated(K, keep="last")
    dq.check(df, dup, table=t, name="local_patient_id unique (kept last)", dimension="uniqueness",
             action="fix", threshold=0.02, key=K)
    df = df.loc[~dup].copy()

    # a row with no DOB, no sex and no NHS number cannot be matched to a person safely
    empty = _blank(df["date_of_birth"]) & _blank(df["sex"]) & _blank(df["nhs_number"])
    df = dq.check(df, empty, table=t, name="too few identifiers (no DOB, sex or NHS number)",
                  dimension="completeness", key=K, threshold=0.01)
    df["patient_id"] = df[K]

    # NHS number: strip spaces/hyphens, validate modulus 11, refuse placeholders; invalid -> null, patient kept
    nhs = normalise_nhs(df["nhs_number"])
    dq.check(df, _blank(nhs), table=t, name="nhs_number present", dimension="completeness", action="flag",
             threshold=0.05, key=K)
    valid = nhs.map(nhs_ok)
    dq.check(df, ~valid & ~_blank(nhs), table=t, name="nhs_number valid: modulus 11, 10 digits, not a placeholder (nulled)",
             dimension="validity", action="fix", threshold=0.01, key=K)
    df["nhs_number"] = nhs.where(valid, None)
    df["nhs_number_valid"] = valid.astype(int)
    shared = df["nhs_number"].notna() & df.duplicated("nhs_number", keep=False)
    dq.check(df, shared, table=t, name="nhs_number shared by more than one local patient ID", dimension="uniqueness",
             action="flag", threshold=0.001, key=K)

    dob = parse_dates(df["date_of_birth"], date_formats)
    dq.check(df, dob.isna(), table=t, name="date_of_birth present and parseable", dimension="completeness",
             action="flag", threshold=0.02, key=K)
    implausible = (dob > as_of) | (dob < as_of - pd.DateOffset(years=115))
    dq.check(df, implausible, table=t, name="date_of_birth plausible: not future, not a placeholder like 1900-01-01 (nulled)",
             dimension="validity", action="fix", threshold=0.01, key=K)
    df["date_of_birth"] = dob.where(~implausible).dt.normalize()

    # codes the mapping does not know stop the run: someone must decide what they mean
    sex = _map(df["sex"], maps.get("sex", {}), keep_unmapped=False)
    dq.check(df, sex.isna() & ~_blank(df["sex"]), table=t, name="sex code recognised by mapping (else U)",
             dimension="validity", action="fix", threshold=0.0, key=K)
    df["sex"] = sex.fillna("U")

    pc = df["postcode"].fillna("").str.upper().str.replace(r"[\s\u00a0]", "", regex=True)
    pc = pc.where(pc.str.len() < 5, pc.str[:-3] + " " + pc.str[-3:])
    ok = pc.str.match(POSTCODE_RE)
    dq.check(df, ~ok & (pc != ""), table=t, name="postcode format valid (nulled; BFPO and free text included)",
             dimension="validity", action="fix", threshold=0.05, key=K)
    df["postcode"] = pc.where(ok, None)
    df["postcode_district"] = df["postcode"].str.split(" ").str[0]

    raw_dec = df["deprivation_decile"].fillna("").astype(str).str.strip()
    dec = pd.to_numeric(raw_dec, errors="coerce")
    good = dec.notna() & (dec == dec.round()) & dec.between(1, 10)
    # blanks are expected for patients new to the area; they are filled from the postcode later
    # (add_geography), and the hard limit is checked after that fill
    dq.check(df, raw_dec.eq(""), table=t, name="deprivation_decile present in extract", dimension="completeness",
             action="flag", threshold=0.05, key=K, warn_only=True)
    dq.check(df, ~good & raw_dec.ne(""), table=t, name="deprivation_decile is a whole number 1–10 (nulled)",
             dimension="validity", action="fix", threshold=0.01, key=K)
    df["deprivation_decile"] = dec.where(good).astype("Int64")

    eth = _map(df["ethnic_category"], maps.get("ethnic_category", {})).fillna("").astype(str).str.upper().str.strip()
    bad = ~eth.isin(ETHNIC_VALID) & (eth != "")
    dq.check(df, bad, table=t, name="ethnic_category valid NHS code (nulled)", dimension="validity",
             action="fix", threshold=0.05, key=K)
    df["ethnic_category"] = eth.where(eth.isin(ETHNIC_VALID), None)

    mob = _map(df["has_mobile"], maps.get("has_mobile", {}), keep_unmapped=False)
    dq.check(df, mob.isna() & ~_blank(df["has_mobile"]), table=t, name="has_mobile value recognised by mapping (nulled)",
             dimension="validity", action="fix", threshold=0.0, key=K)
    df["has_mobile"] = mob.astype("Int64")

    raw_d = df["distance_km"].fillna("").astype(str).str.strip()
    dist = pd.to_numeric(raw_d, errors="coerce")  # "12,4" is not silently read as 124
    bad = raw_d.ne("") & (dist.isna() | ~dist.between(0, 500))
    dq.check(df, bad, table=t, name="distance_km is a number 0–500 (nulled)", dimension="validity",
             action="fix", threshold=0.01, key=K)
    df["distance_km"] = dist.where(~bad)
    return df


# --------------------------------------------------------------------------- appointments
def clean_appointments(raw: pd.DataFrame, dq: DQLog, maps: dict, date_formats: list[str],
                       datetime_formats: list[str], clinics: pd.DataFrame, patients: pd.DataFrame) -> pd.DataFrame:
    t, K = "clean.appointments", "appointment_id"
    raw = raw.assign(**{c: raw[c].fillna("").astype(str).str.strip() for c in (K, "local_patient_id", "clinic_code")})
    df = dq.check(raw, _blank(raw[K]), table=t, name="appointment_id present", dimension="completeness", key=K)

    exact = df.drop(columns=["load_batch_id", "source_file", "loaded_at"], errors="ignore").duplicated()
    dq.check(df, exact, table=t, name="exact duplicate rows removed", dimension="uniqueness", action="fix",
             threshold=0.02)
    df = df.loc[~exact.to_numpy()].copy()

    df["_extract_ts"] = parse_dates(df["extract_timestamp"], datetime_formats)
    df = dq.check(df, df["_extract_ts"].isna() & ~_blank(df["extract_timestamp"]), table=t,
                  name="extract_timestamp parseable", dimension="validity", key=K)
    # same ID in the same extract with different content: no way to know which is right, so reject all copies
    conflict = df.duplicated([K, "_extract_ts"], keep=False)
    df = dq.check(df, conflict, table=t, name="conflicting rows for one appointment_id in the same extract",
                  dimension="uniqueness", key=K, threshold=0.005)
    df = df.sort_values([K, "_extract_ts"], na_position="first")
    older = df.duplicated(K, keep="last")
    dq.check(df, older, table=t, name="superseded extract versions removed (kept latest)",
             dimension="uniqueness", action="fix", threshold=0.05)
    df = df.loc[~older].copy()

    appt_date = parse_dates(df["appointment_date"], date_formats)
    df = dq.check(df.assign(_d=appt_date), appt_date.isna(), table=t, name="appointment_date parseable",
                  dimension="validity", key=K)
    ref = df["_extract_ts"].fillna(df["_extract_ts"].max())
    far = (df["_d"] > ref + pd.DateOffset(years=2)) | (df["_d"] < ref - pd.DateOffset(years=15))
    df = dq.check(df, far, table=t, name="appointment_date plausible (not a placeholder like 1900 or 2099)",
                  dimension="validity", key=K)
    tm = parse_times(df["appointment_time"])
    df = dq.check(df.assign(_tm=tm), tm.isna(), table=t, name="appointment_time valid (00:00–23:59)",
                  dimension="validity", key=K)
    dq.check(df, df["_tm"] == pd.Timedelta(0), table=t, name="appointment_time 00:00 (likely a system default)",
             dimension="validity", action="flag", threshold=0.01, key=K)
    df["appointment_datetime"] = df["_d"] + df["_tm"]

    book = parse_dates(df["booking_date"], date_formats)
    df = dq.check(df.assign(_b=book), book.isna(), table=t, name="booking_date present and parseable",
                  dimension="validity", key=K)
    df = dq.check(df, df["_b"] > df["_d"], table=t, name="booking_date on or before appointment_date",
                  dimension="consistency", key=K)
    df["booking_date"] = df["_b"]

    att = _map(df["attendance_status"], maps.get("attendance_status", {}))
    after_extract = df["appointment_datetime"] >= df["_extract_ts"]
    # blank outcome on an appointment that is still in the future at extract time = booked (code 0)
    booked = _blank(att) & after_extract
    att = att.where(~booked, "0")
    missing = _blank(att)
    if missing.any():  # an IT outage shows as most of one day's outcomes missing
        day = df["_d"].dt.strftime("%Y-%m-%d")
        share = missing.groupby(day).mean()
        size = missing.groupby(day).size()
        bad_days = share[(share >= 0.5) & (size >= 20)]
        dq.extra["missing_outcome_days"] = {d: int(missing[day == d].sum()) for d in bad_days.index}
        dq.metric(table=t, name="missing outcomes concentrated on one day (possible outage)",
                  value=float(len(bad_days)), low=0, high=0, dimension="completeness", severity="WARN",
                  detail=", ".join(f"{d}: {dq.extra['missing_outcome_days'][d]} rows" for d in bad_days.index))
    df = dq.check(df.assign(_att=att), missing, table=t, name="attendance_status present (past appointments)",
                  dimension="completeness", key=K)
    df = dq.check(df, ~df["_att"].isin(VALID_ATT), table=t, name="attendance_status valid CDS code",
                  dimension="validity", key=K)
    after_extract = df["appointment_datetime"] >= df["_extract_ts"]
    outcome = df["_att"].isin([k for k, v in VALID_ATT.items() if v[2] in ("attended", "dna")])
    df = dq.check(df, outcome & after_extract, table=t,
                  name="outcome recorded in an extract taken before the appointment", dimension="consistency", key=K)
    df = dq.check(df, (df["_att"] == "0") & ~after_extract, table=t,
                  name="code 0 (future) on an appointment that has already happened", dimension="consistency", key=K)
    df["attendance_code"] = df["_att"]

    df["clinic_code"] = df["clinic_code"].str.upper()
    df = dq.check(df, ~df["clinic_code"].isin(clinics["clinic_code"]), table=t,
                  name="clinic_code exists in clinics", dimension="integrity", key=K)
    df = dq.check(df, ~df["local_patient_id"].isin(patients["patient_id"]), table=t,
                  name="patient exists in patients", dimension="integrity", key=K)
    df["patient_id"] = df["local_patient_id"]

    pnhs = df["patient_id"].map(patients.set_index("patient_id")["nhs_number"])
    anhs = normalise_nhs(df["nhs_number"])
    mismatch = anhs.ne(pnhs) & pnhs.notna() & ~_blank(anhs)
    dq.check(df, mismatch, table=t, name="nhs_number matches patient master", dimension="consistency",
             action="flag", threshold=0.01, key=K)

    fa = _map(df["first_attendance"], maps.get("first_attendance", {}), keep_unmapped=False)
    df = dq.check(df.assign(_fa=fa), fa.isna(), table=t, name="first_attendance code recognised",
                  dimension="validity", key=K)
    df["is_first_attendance"] = df["_fa"].astype(int)

    med = _map(df["consultation_medium"], maps.get("consultation_medium", {}), keep_unmapped=False)
    dq.check(df, med.isna(), table=t, name="consultation_medium recognised by mapping (else Unknown)",
             dimension="validity", action="fix", threshold=0.0, key=K)
    df["consultation_medium"] = med.fillna("Unknown")

    df["outcome_group"] = df["attendance_code"].map({k: v[2] for k, v in VALID_ATT.items()})
    df["is_dna"] = df["attendance_code"].map({k: v[3] for k, v in VALID_ATT.items()}).astype(int)
    df["is_attended"] = (df["outcome_group"] == "attended").astype(int)
    df["is_cancelled"] = (df["outcome_group"] == "cancelled").astype(int)
    df["cancelled_by"] = df["attendance_code"].map({"2": "patient", "4": "provider"})

    canc = parse_dates(df["cancellation_date"], date_formats)
    dq.check(df, (df["is_cancelled"] == 1) & canc.isna(), table=t, name="cancelled appointments have a date",
             dimension="completeness", action="flag", threshold=0.05, key=K)
    dq.check(df, canc.notna() & (canc < df["booking_date"]), table=t,
             name="cancellation_date before booking_date", dimension="consistency", action="flag",
             threshold=0.01, key=K)
    dq.check(df, canc.notna() & df["outcome_group"].isin(["attended", "dna"]), table=t,
             name="cancellation_date on an attended or DNA appointment (ignored)", dimension="consistency",
             action="fix", threshold=0.01, key=K)
    df["cancellation_date"] = canc.where(df["is_cancelled"] == 1)
    df["lead_time_days"] = (df["_d"] - df["_b"]).dt.days.astype(int)
    df["extract_timestamp"] = df["_extract_ts"]

    # table-level sanity checks
    seen = df[df["outcome_group"].isin(["attended", "dna"])]
    dna_rate = seen["is_dna"].mean() if len(seen) else 0.0
    dq.metric(table=t, name="overall DNA rate plausible", value=dna_rate, low=0.02, high=0.25)
    dq.metric(table=t, name="lead time median plausible (days)", value=float(df["lead_time_days"].median()),
              low=3, high=180)
    dq.metric(table=t, name="booked (future) appointments share", value=float((df["outcome_group"] == "booked").mean()),
              low=0.0, high=0.5)
    return df.drop(columns=[c for c in df.columns if c.startswith("_")])


# --------------------------------------------------------------------------- reminders
REMINDER_CHANNELS = {"SMS", "EMAIL", "LETTER", "VOICE", "APP"}
REMINDER_FINAL_STATUS = {"Delivered", "Failed", "Permanent-Failure", "Temporary-Failure", "Technical-Failure"}


def clean_reminders(raw: pd.DataFrame, dq: DQLog, datetime_formats: list[str],
                    appts: pd.DataFrame) -> pd.DataFrame:
    t, K = "clean.reminders", "appointment_id"
    if raw.empty:
        return pd.DataFrame(columns=["appointment_id", "sent_datetime", "channel", "delivery_status"])
    exact = raw.drop(columns=["load_batch_id", "source_file", "loaded_at"], errors="ignore").duplicated()
    dq.check(raw, exact, table=t, name="exact duplicate rows removed", dimension="uniqueness", action="fix",
             threshold=0.02)
    df = raw.loc[~exact.to_numpy()].copy()
    sent = parse_dates(df["sent_datetime"], datetime_formats)
    df = dq.check(df.assign(_s=sent), sent.isna(), table=t, name="sent_datetime parseable",
                  dimension="validity", key=K)
    # validity first, so a bad value is reported even if the row is later rejected as an orphan
    dq.check(df, ~df["channel"].str.upper().isin(REMINDER_CHANNELS), table=t, name="channel recognised",
             dimension="validity", action="flag", threshold=0.01, key=K)
    df["delivery_status"] = df["delivery_status"].str.title()
    dq.check(df, ~df["delivery_status"].isin(REMINDER_FINAL_STATUS), table=t,
             name="delivery status is a final status (Delivered / Failed)", dimension="validity", action="flag",
             threshold=0.01, key=K)
    h = df["_s"].dt.hour
    dq.check(df, (h < 7) | (h >= 22), table=t, name="send time at night (22:00–07:00): check the scheduler",
             dimension="plausibility", action="flag", threshold=0.01, key=K, warn_only=True)
    df = dq.check(df, ~df[K].isin(appts["appointment_id"]), table=t,
                  name="appointment exists", dimension="integrity", key=K, threshold=0.02)
    appt_dt = df[K].map(appts.set_index("appointment_id")["appointment_datetime"])
    dq.check(df, df["_s"] > appt_dt, table=t, name="sent before appointment (later ones are not counted)",
             dimension="consistency", action="flag", threshold=0.01, key=K)
    df["sent_datetime"] = df["_s"]
    return df.drop(columns=["_s"])


# --------------------------------------------------------------------------- location
def clean_sites(raw: pd.DataFrame, dq: DQLog, clinics: pd.DataFrame) -> pd.DataFrame:
    """Hospital sites with their postcode. A site named on a clinic but missing here keeps its clinic name."""
    t, K = "clean.sites", "site_code"
    from dna.geo import normalise_postcode
    raw = raw.assign(site_code=raw[K].fillna("").astype(str).str.strip().str.upper())
    df = dq.check(raw, _blank(raw[K]), table=t, name="site_code present", dimension="completeness", key=K)
    dup = df.duplicated(K, keep="last")
    dq.check(df, dup, table=t, name="site_code unique (kept last)", dimension="uniqueness", action="fix",
             threshold=0.05)
    df = df.loc[~dup].copy()
    pc = normalise_postcode(df["postcode"])
    dq.check(df, pc.isna(), table=t, name="site postcode valid", dimension="validity", action="flag",
             threshold=0.0, key=K, warn_only=True, detail="distance falls back to the extract's own figure")
    df["postcode"] = pc
    used = set(clinics["site_code"].dropna().astype(str).str.upper())
    missing = sorted(used - set(df[K]))
    dq.metric(table=t, name="every clinic site has a postcode row", value=float(len(missing)), low=0, high=0,
              dimension="completeness", severity="WARN", detail=f"missing: {', '.join(missing[:10])}" if missing else "")
    return df[["site_code", "site_name", "postcode"]]


def add_geography(patients: pd.DataFrame, clinics: pd.DataFrame, sites: pd.DataFrame | None,
                  lookup: pd.DataFrame | None, dq: DQLog, fill_deprivation: bool = True):
    """Look up patient and site postcodes. Adds latitude/longitude/lsoa_code to patients and
    site_postcode/site_latitude/site_longitude to clinics; fills a missing deprivation decile from the
    patient's postcode. Without a lookup the columns are added empty and nothing changes."""
    p, c = patients.copy(), clinics.copy()
    p["deprivation_source"] = np.where(p["deprivation_decile"].notna(), "extract", None)
    for col in ("latitude", "longitude"):
        p[col] = np.nan
        c[f"site_{col}"] = np.nan
    p["lsoa_code"] = None
    c["site_postcode"] = None
    if lookup is None or lookup.empty:
        _deprivation_gate(p, dq)
        return p, c
    lk = lookup.set_index("postcode")

    has_pc = p["postcode"].notna()
    hit = p["postcode"].map(lk["latitude"]).notna()
    dq.check(p, has_pc & ~hit, table="clean.patients", name="patient postcode found in postcode lookup",
             dimension="consistency", action="flag", threshold=0.05, key="patient_id",
             detail="not found: distance falls back to the extract's own figure")
    p["latitude"] = p["postcode"].map(lk["latitude"])
    p["longitude"] = p["postcode"].map(lk["longitude"])
    p["lsoa_code"] = p["postcode"].map(lk["lsoa_code"])
    if fill_deprivation:
        imd = p["postcode"].map(lk["imd_decile"])
        fill = p["deprivation_decile"].isna() & imd.notna()
        dq.check(p, fill, table="clean.patients", name="deprivation_decile filled from postcode",
                 dimension="completeness", action="fix", threshold=1.0, key="patient_id", warn_only=True)
        p["deprivation_decile"] = p["deprivation_decile"].astype("Int64").where(~fill, imd.astype("Int64"))
        p.loc[fill, "deprivation_source"] = "postcode"

    _deprivation_gate(p, dq)
    if sites is not None and len(sites):
        s = sites.set_index("site_code")
        sc = c["site_code"].astype(str).str.upper()
        c["site_postcode"] = sc.map(s["postcode"])
        c["site_latitude"] = c["site_postcode"].map(lk["latitude"])
        c["site_longitude"] = c["site_postcode"].map(lk["longitude"])
        dq.check(c, c["site_latitude"].isna(), table="clean.clinics", name="clinic site located from postcode",
                 dimension="consistency", action="flag", threshold=0.0, key="clinic_code", warn_only=True,
                 detail="not located: distance for this clinic falls back to the extract's own figure")
    return p, c


def _deprivation_gate(p: pd.DataFrame, dq: DQLog) -> None:
    """After any postcode fill: warn above 5% blank, stop the run above 25% (a broken extract)."""
    blank = p["deprivation_decile"].isna()
    dq.check(p, blank, table="clean.patients", name="deprivation_decile known (after postcode fill)",
             dimension="completeness", action="flag", threshold=0.05, key="patient_id", warn_only=True,
             detail="the model treats a blank decile as unknown")
    dq.check(p, blank, table="clean.patients", name="deprivation_decile blank on more than 25% of patients",
             dimension="completeness", action="flag", threshold=0.25, key=None)


# --------------------------------------------------------------------------- arrivals (optional)
LATE_CLOCK_MINUTES = 30   # an "on time" code with a check-in this late is probably miscoded


def add_arrivals(appts: pd.DataFrame, raw: pd.DataFrame | None, dq: DQLog, datetime_formats: list[str],
                 clinics: pd.DataFrame) -> pd.DataFrame:
    """Join check-in (arrival) and called-in (seen) times onto appointments and work out minutes late.

    The attendance code stays the official record; the clock is used for the minutes-late history
    feature and for checks that the two agree. Without an arrivals feed the columns stay empty.
    """
    a = appts.copy()
    a["arrival_datetime"] = pd.NaT
    a["seen_datetime"] = pd.NaT
    a["minutes_late"] = np.nan
    if raw is None or raw.empty:
        return a
    t, K = "clean.arrivals", "appointment_id"
    df = raw.copy()
    df["appointment_id"] = df["appointment_id"].fillna("").astype(str).str.strip()
    arr = parse_dates(df["arrival_datetime"], datetime_formats)
    seen = parse_dates(df["seen_datetime"].fillna(""), datetime_formats)
    df = dq.check(df.assign(_arr=arr, _seen=seen), arr.isna(), table=t, name="arrival_datetime parseable",
                  dimension="validity", threshold=0.02, key=K)
    dup = df.duplicated(K, keep="last")
    dq.check(df, dup, table=t, name="one arrival per appointment (kept last)", dimension="uniqueness",
             action="fix", threshold=0.02)
    df = df.loc[~dup]
    known = df[K].isin(set(a["appointment_id"]))
    df = dq.check(df, ~known, table=t, name="arrival matches an appointment", dimension="integrity",
                  threshold=0.02, key=K)
    dq.check(df, df["_seen"].notna() & (df["_seen"] < df["_arr"]), table=t,
             name="seen_datetime not before arrival", dimension="consistency", action="flag",
             threshold=0.02, key=K, warn_only=True, detail="clock error or miscoded visit")

    a = a.drop(columns=["arrival_datetime", "seen_datetime"]).merge(
        df[[K, "_arr", "_seen"]].rename(columns={"_arr": "arrival_datetime", "_seen": "seen_datetime"}),
        on=K, how="left")
    a["minutes_late"] = ((a["arrival_datetime"] - a["appointment_datetime"]).dt.total_seconds() / 60).round(1)

    code, mins = a["attendance_code"].astype(str), a["minutes_late"]
    face = a["consultation_medium"].astype(str).str.lower().str.startswith("face")
    dq.check(a, code.eq("5") & (mins > LATE_CLOCK_MINUTES), table="clean.appointments",
             name=f"code 5 (on time) but checked in over {LATE_CLOCK_MINUTES} min late", dimension="consistency",
             action="flag", threshold=0.01, key=K, warn_only=True, detail="the code is kept; check the PAS entry")
    dq.check(a, code.eq("7") & (mins <= 0), table="clean.appointments",
             name="code 7 (late, not seen) but checked in on time", dimension="consistency", action="flag",
             threshold=0.01, key=K, warn_only=True, detail="the code is kept; check the PAS entry")
    dq.check(a, code.eq("6") & face & mins.isna(), table="clean.appointments",
             name="code 6 (late, seen) with no check-in record", dimension="completeness", action="flag",
             threshold=0.01, key=K, warn_only=True)
    return a
