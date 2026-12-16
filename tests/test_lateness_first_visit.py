"""Late arrivals (codes 6 and 7, check-in times) and first-time patients."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dna.features import history_features  # noqa: E402
from dna.model.explain import reason_text  # noqa: E402


def _history():
    t0 = pd.Timestamp("2026-01-05 09:00")
    rows = [  # code, minutes late
        ("5", 0), ("6", 25), ("7", 40), ("3", np.nan), ("5", -10), ("7", 35)]
    a = pd.DataFrame({
        "patient_id": "P1", "appointment_datetime": [t0 + pd.Timedelta(days=30 * i) for i in range(len(rows))],
        "attendance_code": [r[0] for r in rows], "minutes_late": [r[1] for r in rows]})
    a["is_dna"] = a["attendance_code"].isin(["3", "7"]).astype(int)
    a["is_attended"] = a["attendance_code"].isin(["5", "6"]).astype(int)
    a["cancelled_by"] = None
    return a


def test_late_history_counts_only_before_cutoff():
    a = _history()
    t = pd.DataFrame({"appointment_id": ["X"], "patient_id": ["P1"],
                      "prediction_cutoff": [a["appointment_datetime"].iloc[5] - pd.Timedelta(days=7)]})
    h = history_features(a, t).iloc[0]
    # five earlier visits: one late-seen (6), one turned away (7); the last code 7 is after the cutoff
    assert h["prior_late_seen"] == 1 and h["prior_turned_away"] == 1
    assert h["prior_dnas"] == 2                       # code 7 counts as a missed appointment, like the target
    # minutes late over visits with a check-in time: 0, 25, 40, early (counts as 0) -> 65 / 4
    assert h["prior_avg_minutes_late"] == round(65 / 4, 1)


def test_no_arrivals_feed_leaves_minutes_blank():
    a = _history().drop(columns="minutes_late")
    t = pd.DataFrame({"appointment_id": ["X"], "patient_id": ["P1"],
                      "prediction_cutoff": [pd.Timestamp("2027-01-01")]})
    h = history_features(a, t).iloc[0]
    assert pd.isna(h["prior_avg_minutes_late"]) and h["prior_turned_away"] == 2


def test_first_visit_history_and_reason():
    a = _history().iloc[:0]
    t = pd.DataFrame({"appointment_id": ["N"], "patient_id": ["NEW"], "prediction_cutoff": [pd.Timestamp("2026-06-01")]})
    h = history_features(a, t).iloc[0]
    assert h["prior_appointments"] == 0 and h["prior_dnas"] == 0 and h["prior_dna_rate"] == 0.075
    assert pd.isna(h["days_since_last_appointment"])
    r = pd.Series({"prior_dnas": 0, "prior_patient_cancellations": 0, "prior_appointments": 0,
                   "days_since_last_appointment": np.nan})
    assert reason_text("history", r) == "first appointment – no attendance history"


def test_lateness_reasons():
    assert reason_text("lateness", pd.Series({"prior_turned_away": 2, "prior_late_seen": 1})) == \
        "turned away for arriving late twice"
    assert reason_text("lateness", pd.Series({"prior_turned_away": 0, "prior_late_seen": 1})) == \
        "arrived late once before"
    assert reason_text("lateness", pd.Series({"prior_turned_away": 0, "prior_late_seen": 0,
                                              "prior_avg_minutes_late": 12.4})) == "usually arrives about 12 min late"
    r = pd.Series({"prior_dnas": 3, "prior_appointments": 5, "prior_turned_away": 2, "prior_patient_cancellations": 0})
    assert reason_text("history", r) == "3 previous missed appointments (60% of past visits, 2 turned away for lateness)"


def test_arrivals_pipeline_flags_clock_contradictions(tmp_path):
    from dna.db import Warehouse
    from dna.generate_synthetic import generate
    from dna.pipeline import Config, run
    raw = tmp_path / "raw"
    generate(raw, n_appointments=3_000, seed=8, upcoming_days=0)
    a = pd.read_csv(raw / "appointments_raw.csv", dtype=str)
    iso = a["appointment_date"].str.match(r"^\d{4}-\d{2}-\d{2}$") & a["appointment_time"].str.match(r"^\d{2}:\d{2}$")
    seen = a[a["attendance_status"].isin(["5", "6", "7"]) & iso].drop_duplicates("appointment_id").head(40).copy()
    start = pd.to_datetime(seen["appointment_date"] + " " + seen["appointment_time"])
    late = np.r_[np.full(10, 45), np.full(30, 0)]          # first 10 checked in 45 min late
    codes = seen["attendance_status"].to_numpy()
    arr = pd.DataFrame({"appointment_id": seen["appointment_id"],
                        "arrival_datetime": (start + pd.to_timedelta(late, unit="min")).dt.strftime("%Y-%m-%d %H:%M:%S"),
                        "seen_datetime": (start + pd.to_timedelta(late + 5, unit="min")).dt.strftime("%Y-%m-%d %H:%M:%S")})
    arr.to_csv(raw / "arrivals_raw.csv", index=False)
    db = f"sqlite:///{tmp_path / 'wh.db'}"
    run(Config(source_dir=str(raw), mapping_path=str(ROOT / "mappings/synthetic.json"), db_url=db,
               report_dir=str(tmp_path / "rep")), log=lambda *_: None)
    wh = Warehouse(db)
    ap = wh.read("clean", "appointments")
    assert pd.to_numeric(ap["minutes_late"]).notna().sum() == 40
    dq = wh.read("audit", "dq_results")
    row = dq[dq["check_name"].str.startswith("code 5 (on time) but checked in")]
    assert int(row["rows_failed"].iloc[0]) == int((codes[:10] == "5").sum())
    f = wh.read("mart", "dna_features")
    assert {"prior_late_seen", "prior_turned_away", "prior_avg_minutes_late"} <= set(f.columns)
