"""Outlier test suite: runs each pack in outlier_datasets/ and checks every answer-key row.

    python run_validation.py                      # all packs, current model
    python run_validation.py --packs 03 --keep    # one pack, keep its database for inspection

Each pack is loaded into its own SQLite database (never the training warehouse). Pack 03 is run
twice: first without --force (the gate must stop it), then with --force so every fault reaches
the audit tables. Every answer-key row gets PASS or FAIL with the evidence used.
"""
from __future__ import annotations

import json
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from dna.db import Warehouse
from dna.pipeline import Config, DataQualityError
from dna.pipeline import run as etl

ROOT = Path(__file__).resolve().parents[3]


@dataclass
class Ctx:
    pack: str
    db: str
    wh: Warehouse
    status: str
    gate_stopped: bool | None = None
    t: dict = field(default_factory=dict)
    scored: pd.DataFrame | None = None
    drift: dict | None = None
    incidents: pd.DataFrame | None = None
    errors: list = field(default_factory=list)

    def get(self, layer, name):
        key = f"{layer}.{name}"
        if key not in self.t:
            try:
                self.t[key] = self.wh.read(layer, name)
            except Exception as e:  # table missing in older schema
                self.errors.append(f"{key}: {e}")
                self.t[key] = pd.DataFrame()
        return self.t[key]

    # helpers ----------------------------------------------------------------
    def rejected(self, rid, table=None, check=None):
        r = self.get("audit", "dq_rejects")
        if r.empty:
            return pd.DataFrame()
        m = r["record_key"].astype(str).str.strip() == str(rid).strip()
        if table:
            m &= r["table_name"] == table
        if check:
            m &= r["check_name"].str.contains(check, case=False, regex=True)
        return r[m]

    def dq(self, pattern):
        d = self.get("audit", "dq_results")
        return d[d["check_name"].str.contains(pattern, case=False, regex=True)] if len(d) else d

    def patient(self, pid):
        p = self.get("clean", "patients")
        return p[p["patient_id"] == pid.strip()]

    def appt(self, aid):
        a = self.get("clean", "appointments")
        return a[a["appointment_id"] == aid]


# --------------------------------------------------------------------------- loading + scoring
def load_pack(pack_dir: Path, db_path: Path, force: bool) -> tuple[str, bool | None]:
    if db_path.exists():
        db_path.unlink()
    cfg = Config(source_dir=str(pack_dir), mapping_path=str(ROOT / "mappings/synthetic.json"),
                 db_url=f"sqlite:///{db_path}", report_dir=str(db_path.parent / "reports"), force=force)
    try:
        audit = etl(cfg, log=lambda *_: None)
        return audit["status"], None
    except DataQualityError:
        return "STOPPED", True
    except Exception as e:  # crash = the pipeline could not cope with the data at all
        return f"CRASHED: {type(e).__name__}: {str(e)[:200]}", None


def score_mart(wh: Warehouse, model_dir: Path) -> pd.DataFrame:
    import joblib

    from dna.model import data as dd
    from dna.model import explain
    f = wh.read("mart", "dna_features")
    if f.empty:
        return f
    b = joblib.load(model_dir / "model.joblib")
    t = dd.prepare(f)
    try:  # Phase-5 scorer adds out-of-range flags; fall back to the raw path
        from dna.scoring import score_features
        return score_features(b, t)
    except ImportError:
        sv = explain.shap_values(b["model"], t, b["numeric"], b["categorical"], b["categories"])
        risk = 1 / (1 + np.exp(-sv.sum(axis=1)))
        rs = explain.top_reasons(t, sv.drop(columns="_base"))
        out = t.join(rs.drop(columns="appointment_id"))
        out["risk_score"] = risk
        out["risk_band"] = np.where(risk >= b["threshold_high"], "High",
                                    np.where(risk >= b["threshold_medium"], "Medium", "Low"))
        return out


# --------------------------------------------------------------------------- checks
def _ok(cond, evidence):
    return bool(cond), evidence


def _scored_rows(ctx, aid=None, pid=None):
    s = ctx.scored
    if s is None or s.empty:
        return pd.DataFrame()
    return s[s["appointment_id"] == aid] if aid else s[s["patient_id"] == pid]


def chk_patient_scored(ctx, r):
    p = ctx.patient(r.record_id)
    s = _scored_rows(ctx, pid=r.record_id.strip())
    if p.empty:
        return _ok(False, "patient not in clean.patients")
    if s.empty:
        return _ok(False, "patient loaded but no scored appointments")
    fin = np.isfinite(s["risk_score"]).all() and s["risk_score"].between(0, 1).all()
    return _ok(fin, f"{len(s)} appointments scored, risk {s.risk_score.min():.3f}–{s.risk_score.max():.3f}")


def chk_appt_scored(ctx, r):
    a = ctx.appt(r.record_id)
    if a.empty:
        return _ok(False, "appointment not in clean.appointments")
    s = _scored_rows(ctx, aid=r.record_id)
    if s.empty:  # cancelled appointments are not scored
        return _ok(a.outcome_group.iloc[0] in ("cancelled", "booked"), f"loaded; outcome {a.outcome_group.iloc[0]}")
    ok = np.isfinite(s.risk_score.iloc[0])
    extra = ""
    if "out_of_range" in s:
        extra = f"; out-of-range flag: {s.out_of_range.iloc[0] or 'none'}"
    return _ok(ok, f"risk {s.risk_score.iloc[0]:.3f}{extra}")


def chk_midnight(ctx, r):
    ok, ev = chk_appt_scored(ctx, r)
    d = ctx.dq("00:00|midnight")
    flagged = len(d) and int(d.rows_failed.sum()) > 0
    return _ok(ok and flagged, ev + ("; flagged as likely default time" if flagged else "; NOT flagged as a default time"))


def chk_serial(ctx, r):
    s = _scored_rows(ctx, pid=r.record_id)
    if s.empty:
        return _ok(False, "no scores")
    last = s.sort_values("appointment_datetime").iloc[-1]
    ok = last.risk_band == "High" and last.prior_dna_rate > 0.8 and "previous missed" in str(last.reason_text)
    return _ok(ok, f"last appt band {last.risk_band}, risk {last.risk_score:.2f}, prior rate {last.prior_dna_rate:.2f}, "
                   f"reasons: {last.reason_text}")


def chk_frequent(ctx, r):
    s = _scored_rows(ctx, pid=r.record_id)
    if s.empty:
        return _ok(False, "no scores")
    last = s.sort_values("appointment_datetime").iloc[-1]
    return _ok(last.risk_band == "Low" and last.prior_appointments >= 50,
               f"last appt band {last.risk_band}, risk {last.risk_score:.3f}, prior appts {last.prior_appointments}")


def chk_slot(ctx, r):
    a = ctx.appt(r.record_id)
    if a.empty:
        return _ok(False, "not loaded")
    c = ctx.get("clean", "clinics").set_index("clinic_code")
    sm = int(c.loc[a.clinic_code.iloc[0], "slot_minutes"])
    cd = ctx.get("mart", "clinic_daily")
    day = str(a.appointment_datetime.iloc[0])[:10]
    row = cd[(cd.clinic_code == a.clinic_code.iloc[0]) & (cd.clinic_date.astype(str).str[:10] == day)]
    return _ok(sm in (5, 120) and len(row), f"slot_minutes {sm}; clinic_daily row present: {bool(len(row))}")


# --- pack 2 (drift)
def chk_drift(kind):
    def f(ctx, r):
        d = ctx.drift
        if not d:
            return _ok(False, "no drift check available")
        if kind == "unseen":
            code = re.search(r"code (\d+)", r.detail).group(1)
            u = d.get("unseen_categories", {})
            ok = code in u.get("treatment_function_code", []) and "RXX04" in u.get("site_code", [])
            return _ok(ok, f"unseen: {u}")
        if kind == "dna_rate":
            g = d["calibration_gap_points"]
            return _ok(abs(g) > 5 and d["verdict"] == "RETRAIN", f"calibration gap {g:+.1f} pts; verdict {d['verdict']}")
        if kind == "medium":
            v = d["psi"].get("consultation_medium", 0)
            return _ok(v > 0.25, f"PSI consultation_medium {v:.2f}")
        if kind == "reminder":
            ref, cur = d["reminder_share_ref"], d["reminder_share_new"]
            return _ok(cur < ref - 0.1, f"reminder delivered share {ref:.0%} → {cur:.0%}")
        if kind == "case_mix":
            a, dep = d["psi"].get("age_at_appointment", 0), d["psi"].get("deprivation_decile", 0)
            return _ok(max(a, dep) > 0.25 and d.get("fairness_recomputed"), f"PSI age {a:.2f}, deprivation {dep:.2f}; "
                                                                           f"fairness recomputed: {d.get('fairness_recomputed')}")
    return f


# --- pack 4 (incidents)
def chk_incident(kind):
    def f(ctx, r):
        inc = ctx.get("mart", "daily_incidents")
        cd = ctx.get("mart", "clinic_daily")
        cd = cd.assign(d=cd.clinic_date.astype(str).str[:10]) if len(cd) else cd
        has = lambda t, d=None, c=None: len(inc) and len(inc[(inc.incident_type == t) &  # noqa: E731
                                                              ((d is None) | inc.incident_date.astype(str).str[:10].isin([d] if isinstance(d, str) else d or [])) &
                                                              ((c is None) | (inc.clinic_code == c))])
        if kind == "snow":
            feats = ctx.get("mart", "dna_features")
            day = feats[feats.appointment_datetime.astype(str).str[:10] == "2026-11-24"]
            excl = "exclude_from_training" in feats and day["exclude_from_training"].astype(int).eq(1).all()
            return _ok(bool(has("dna_spike", "2026-11-24")) and excl,
                       f"incident logged: {bool(has('dna_spike', '2026-11-24'))}; day excluded from training: {excl}")
        if kind == "outage":
            d = ctx.dq("missing outcome|attendance_status present")
            day_flag = d.detail.fillna("").str.contains("2026-10-14").any() if len(d) else False
            a = ctx.get("clean", "appointments")
            not_in = not len(a[(a.appointment_datetime.astype(str).str[:10] == "2026-10-14") & a.outcome_group.isin(["attended", "dna"])
                               & False])
            return _ok(day_flag and bool(has("missing_outcomes", "2026-10-14")),
                       f"DQ names the day: {day_flag}; incident logged: {bool(has('missing_outcomes', '2026-10-14'))}")
        if kind == "strike":
            days = ["2026-09-21", "2026-09-22", "2026-09-23"]
            z = cd[cd.d.isin(days)]
            return _ok(len(z) and z.dna.astype(int).sum() == 0 and bool(has("provider_cancellations", days)),
                       f"DNAs on strike days {int(z.dna.astype(int).sum()) if len(z) else 'n/a'}; incident logged: {bool(has('provider_cancellations', days))}")
        if kind == "closed":
            z = cd[(cd.clinic_code == "CARD02") & cd.d.str.startswith("2026-10")]
            seen = int(z.attended.astype(int).sum() + z.dna.astype(int).sum()) if len(z) else -1
            return _ok(seen == 0 and bool(has("clinic_closed", None, "CARD02")),
                       f"CARD02 Oct attended+DNA {seen}; incident logged: {bool(has('clinic_closed', None, 'CARD02'))}")
        if kind == "surge":
            return _ok(bool(has("booking_surge", "2026-08-19", "DERM01")), f"incident logged: {bool(has('booking_surge', '2026-08-19', 'DERM01'))}")
        if kind == "3am":
            d = ctx.dq("send time|night")
            warn = len(d) and int(d.rows_failed.sum()) > 0
            f_ = ctx.get("mart", "dna_features")
            return _ok(warn, f"send-time WARN: {bool(warn)}")
    return f


# --- pack 3 (faults)
def p_field(col, expect):
    def f(ctx, r):
        p = ctx.patient(r.record_id)
        if p.empty:
            return _ok(expect == "rejected" and len(ctx.rejected(r.record_id)), f"patient not loaded; rejected: {bool(len(ctx.rejected(r.record_id)))}")
        v = p[col].iloc[0]
        if expect == "null":
            return _ok(pd.isna(v) or v in ("", None), f"{col} = {v!r}")
        if callable(expect):
            return _ok(expect(v), f"{col} = {v!r}")
        return _ok(str(v) == str(expect), f"{col} = {v!r}")
    return f


def flagged_or_rejected(pattern, table=None):
    def f(ctx, r):
        rej = ctx.rejected(r.record_id, table=table, check=pattern)
        return _ok(len(rej) > 0, f"logged in audit: {rej.check_name.tolist()[:3] if len(rej) else 'no'}")
    return f


def appt_rejected(ctx, r):
    rej = ctx.rejected(r.record_id, table="clean.appointments")
    a = ctx.appt(r.record_id)
    kept_bad = (not a.empty) and (a.outcome_group.iloc[0] in ("attended", "dna"))
    return _ok(len(rej) > 0 and a.empty,
               f"rejected by: {rej.check_name.tolist()[:2] if len(rej) else 'nothing'}; in clean: {not a.empty}"
               + ("; STILL IN MODEL POPULATION" if kept_bad else ""))


def gate_stops(ctx, r):
    flagged = flagged_or_rejected(".")(ctx, r)
    return _ok(bool(ctx.gate_stopped) and flagged[0], f"gate stopped run without --force: {ctx.gate_stopped}; {flagged[1]}")


def chk_time_parsed_or_rejected(ctx, r):
    a = ctx.appt(r.record_id)
    if a.empty:
        return _ok(len(ctx.rejected(r.record_id)) > 0, "rejected")
    t = str(a.appointment_datetime.iloc[0])[11:16]
    return _ok(t == "09:30", f"stored time {t}")


def chk_lower_clinic(ctx, r):
    a = ctx.appt(r.record_id)
    return _ok((not a.empty and a.clinic_code.iloc[0] == "GSUR01") or len(ctx.rejected(r.record_id)),
               f"clinic_code {a.clinic_code.iloc[0] if not a.empty else 'n/a (rejected)'}")


def chk_ws_id(ctx, r):
    pid = r.record_id.strip()
    p = ctx.patient(pid)
    a = ctx.get("clean", "appointments")
    n = int((a.patient_id == pid).sum()) if len(a) else 0
    return _ok(len(p) == 1 and n > 0, f"patient found after trim: {len(p) == 1}; appointments joined: {n}")


def chk_reminder_after(ctx, r):
    f = ctx.get("mart", "dna_features")
    row = f[f.appointment_id == r.record_id]
    rej = ctx.rejected(r.record_id, table="clean.reminders")
    if row.empty:
        return _ok(len(rej) > 0, "appointment not in features")
    return _ok(int(row.reminder_delivered.iloc[0]) == 0, f"reminder_delivered = {row.reminder_delivered.iloc[0]}")


def chk_day_twice(ctx, r):
    d = ctx.dq("exact duplicate")
    a = ctx.get("clean", "appointments")
    return _ok(a.appointment_id.is_unique and len(d) and d.rows_failed.astype(int).sum() >= 32,
               f"duplicates removed: {int(d.rows_failed.astype(int).sum()) if len(d) else 0}; IDs unique: {a.appointment_id.is_unique}")


def chk_conflict(ctx, r):
    a = ctx.appt(r.record_id)
    rej = ctx.rejected(r.record_id, table="clean.appointments")
    return _ok(a.empty and len(rej) >= 2, f"in clean: {not a.empty}; rejected copies: {len(rej)}")


CHECKS = {
    # pack 1
    "very_old": chk_patient_scored, "newborn": chk_patient_scored, "extreme_distance": chk_patient_scored,
    "zero_distance": chk_patient_scored, "serial_non_attender": chk_serial, "hyper_frequent_attender": chk_frequent,
    "same_day_booking": chk_appt_scored, "very_long_lead": chk_appt_scored, "weekend": chk_appt_scored,
    "out_of_hours": chk_appt_scored, "bank_holiday": chk_appt_scored, "midnight": chk_midnight,
    "extreme_slot_length": chk_slot,
    # pack 2
    "unseen_category": chk_drift("unseen"), "dna_rate_shift": chk_drift("dna_rate"), "medium_shift": chk_drift("medium"),
    "reminder_coverage_drop": chk_drift("reminder"), "case_mix_shift": chk_drift("case_mix"),
    # pack 4
    "snow_day": chk_incident("snow"), "it_outage_no_outcomes": chk_incident("outage"),
    "industrial_action": chk_incident("strike"), "clinic_closed_for_month": chk_incident("closed"),
    "booking_surge": chk_incident("surge"), "reminders_sent_at_3am": chk_incident("3am"),
    # pack 3: patients
    "nhs_spaces": p_field("nhs_number", "9992416297"), "nhs_hyphens": p_field("nhs_number", "9998286093"),
    "excel_scientific_notation": p_field("nhs_number", "null"), "nhs_all_zeros": p_field("nhs_number", "null"),
    "nhs_9_digits": p_field("nhs_number", "null"),
    "sentinel_dob": p_field("date_of_birth", "null"),
    "iso_with_timezone": p_field("date_of_birth", lambda v: pd.isna(v) or str(v)[:10] == "1984-07-23"),
    "decile_out_of_range": flagged_or_rejected("decile"), "decile_non_integer": flagged_or_rejected("decile"),
    "negative_distance": p_field("distance_km", "null"), "comma_decimal": p_field("distance_km", "null"),
    "unmapped_flag": gate_stops, "invalid_ethnic_code": p_field("ethnic_category", lambda v: pd.isna(v) or v == "Z"),
    "ethnic_free_text": p_field("ethnic_category", "Z"), "unmapped_sex": gate_stops,
    "non_geographic_postcode": p_field("postcode", "null"), "postcode_with_junk": p_field("postcode", "null"),
    "whitespace_padded_id": chk_ws_id, "mostly_empty_row": flagged_or_rejected("identif|empty"),
    "nhs_on_two_patients": flagged_or_rejected("two|more than one|shared"),
    "non_breaking_space": p_field("postcode", "ZZ23 0NR"),
    # pack 3: appointments
    "impossible_date": appt_rejected, "sentinel_future_date": appt_rejected,
    "sentinel_past_date": appt_rejected, "invalid_time": appt_rejected, "free_text_time": chk_time_parsed_or_rejected,
    "unknown_cds_code": appt_rejected, "not_yet_happened_code": appt_rejected, "not_known_code": appt_rejected,
    "free_text_status": appt_rejected, "invalid_first_attendance": appt_rejected,
    "ambiguous_medium": flagged_or_rejected("medium"), "cancel_before_booking": flagged_or_rejected("cancel"),
    "cancel_on_attended": flagged_or_rejected("cancel"), "invalid_timestamp": appt_rejected,
    "lowercase_clinic_code": chk_lower_clinic, "nhs_mismatch_with_master": flagged_or_rejected("nhs_number matches"),
    "missing_booking_date": appt_rejected, "missing_patient_id": appt_rejected,
    "conflicting_duplicate_id": chk_conflict, "day_delivered_twice": chk_day_twice,
    "outcome_before_event": appt_rejected,
    # pack 3: reminders
    "orphan_reminder": flagged_or_rejected("appointment exists", "clean.reminders"),
    "reminder_after_appointment": chk_reminder_after,
    "unknown_channel": flagged_or_rejected("channel", "clean.reminders"),
    "unknown_delivery_status": flagged_or_rejected("status", "clean.reminders"),
}
# us_date_format appears in both files
US_DATE = {"patients": p_field("date_of_birth", "null"), "appointments": appt_rejected}


def run_pack(pack_dir: Path, work: Path, model_dir: Path, log=print) -> tuple[pd.DataFrame, Ctx]:
    name = pack_dir.name
    db = work / f"{name}.db"
    gate = None
    if name.startswith("03"):
        status, gate = load_pack(pack_dir, db, force=False)
        gate = status == "STOPPED"
        log(f"  {name}: run without --force → {status}")
    status, _ = load_pack(pack_dir, db, force=True)
    log(f"  {name}: run with --force → {status}")
    wh = Warehouse(f"sqlite:///{db}")
    ctx = Ctx(name, str(db), wh, status, gate)
    if not status.startswith("CRASHED"):
        try:
            ctx.scored = score_mart(wh, model_dir)
        except Exception as e:
            ctx.errors.append(f"scoring: {type(e).__name__}: {e}")
        try:
            from dna.model.drift import drift_check
            ctx.drift = drift_check(f"sqlite:///{db}", model_dir)
        except ImportError:
            pass
        except Exception as e:
            ctx.errors.append(f"drift: {type(e).__name__}: {e}")
    key = pd.read_csv(pack_dir / "answer_key.csv")
    try:
        trained_on = [Path(x.split("///")[-1]).stem for x in
                      json.loads((model_dir / "metadata.json").read_text()).get("extra_dbs", [])]
    except Exception:
        trained_on = []
    if name[:2] in trained_on and name.startswith("02"):
        log(f"    model was trained on {name}: its drift expectations do not apply to this model")
        return pd.DataFrame([{"pack": name, "file": r.file, "record_id": str(r.record_id).strip(),
                              "outlier_type": r.outlier_type, "expected": r.expected_behaviour, "result": "N/A",
                              "evidence": "model was trained on this pack, so it is no longer unseen data; "
                                          "test drift with a model trained without it"} for _, r in key.iterrows()]), ctx
    rows = []
    for _, r in key.iterrows():
        fn = US_DATE[r.file] if r.outlier_type == "us_date_format" else CHECKS.get(r.outlier_type)
        if status.startswith("CRASHED"):
            ok, ev = False, status
        elif fn is None:
            ok, ev = False, "no check defined"
        else:
            try:
                ok, ev = fn(ctx, r)
            except Exception as e:
                ok, ev = False, f"check error: {type(e).__name__}: {e}"
        rows.append({"pack": name, "file": r.file, "record_id": str(r.record_id).strip(), "outlier_type": r.outlier_type,
                     "expected": r.expected_behaviour, "result": "PASS" if ok else "FAIL", "evidence": ev})
    return pd.DataFrame(rows), ctx


def run_suite(packs_dir: Path, work: Path, model_dir: Path, only: list[str] | None = None, log=print) -> pd.DataFrame:
    work.mkdir(parents=True, exist_ok=True)
    out = []
    for p in sorted(x for x in packs_dir.iterdir() if x.is_dir() and (x / "answer_key.csv").exists()):
        if only and p.name[:2] not in only:
            continue
        res, ctx = run_pack(p, work, model_dir, log)
        if ctx.errors:
            log("    errors: " + " | ".join(ctx.errors)[:600])
        na = int((res.result == "N/A").sum())
        log(f"    {int((res.result == 'PASS').sum())}/{len(res) - na} PASS" + (f" ({na} not applicable)" if na else ""))
        out.append(res)
    return pd.concat(out, ignore_index=True)
