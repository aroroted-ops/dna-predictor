"""Run with:  python -m pytest -q"""
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dna import features, nhs_number, transform  # noqa: E402
from dna.dq import DQLog  # noqa: E402
from dna.generate_synthetic import generate  # noqa: E402
from dna.pipeline import Config, run  # noqa: E402


# ---------------------------------------------------------------- unit tests
def test_nhs_number_checksum():
    assert nhs_number.is_valid("9434765919")          # NHS Digital published example
    assert not nhs_number.is_valid("9434765918")
    assert not nhs_number.is_valid("12345")
    nums = nhs_number.generate_test_numbers(500, np.random.default_rng(0))
    assert len(set(nums)) == 500 and all(nhs_number.is_valid(n) and n.startswith("999") for n in nums)


def test_parse_dates_mixed_formats():
    s = pd.Series(["2025-03-01", "01/03/2025", "", "rubbish"])
    out = transform.parse_dates(s, ["%Y-%m-%d", "%d/%m/%Y"])
    assert out.iloc[0] == out.iloc[1] == pd.Timestamp("2025-03-01")
    assert out.iloc[2:].isna().all()


def test_dq_reject_quarantines_rows():
    dq = DQLog("t")
    df = pd.DataFrame({"id": ["a", "b", "c"], "v": [1, None, 3]})
    kept = dq.check(df, df["v"].isna(), table="x", name="v present", dimension="completeness", key="id",
                    threshold=0.5)
    assert list(kept["id"]) == ["a", "c"]
    assert dq.rejects_df()["record_key"].tolist() == ["b"]
    assert dq.results[0]["status"] == "WARN"


def test_dq_fail_over_threshold():
    dq = DQLog("t")
    df = pd.DataFrame({"id": list("abcd")})
    dq.check(df, pd.Series([True, True, False, False]), table="x", name="n", dimension="validity",
             key="id", threshold=0.1)
    assert len(dq.failures()) == 1


def test_history_features_do_not_leak():
    """Appointments on/after the prediction cutoff must not count as history."""
    appts = pd.DataFrame({
        "patient_id": ["P1"] * 4,
        "appointment_id": ["A1", "A2", "A3", "A4"],
        "appointment_datetime": pd.to_datetime(["2025-01-01 09:00", "2025-02-01 09:00",
                                                "2025-03-05 09:00", "2025-03-10 09:00"]),
        "is_dna": [1, 0, 1, 0],
        "is_attended": [0, 1, 0, 1],
        "cancelled_by": [None] * 4,
    })
    targets = appts[["appointment_id", "patient_id"]].copy()
    targets["prediction_cutoff"] = appts["appointment_datetime"].dt.normalize() - pd.Timedelta(days=7)
    h = features.history_features(appts, targets).set_index("appointment_id")
    assert h.loc["A1", "prior_appointments"] == 0
    assert h.loc["A2", "prior_dnas"] == 1
    # A4 cutoff is 3 March: A3 (5 March) is after the cutoff, so only A1 + A2 count
    assert h.loc["A4", "prior_appointments"] == 2 and h.loc["A4", "prior_dnas"] == 1


# ---------------------------------------------------------------- end to end
@pytest.fixture(scope="module")
def small_run(tmp_path_factory):
    d = tmp_path_factory.mktemp("e2e")
    generate(d / "raw", n_appointments=8_000, seed=7)
    db = d / "wh.db"
    audit = run(Config(source_dir=str(d / "raw"), mapping_path=str(ROOT / "mappings/synthetic.json"),
                       db_url=f"sqlite:///{db}", report_dir=str(d / "reports")), log=lambda *_: None)
    return audit, sqlite3.connect(db), d


def test_e2e_succeeds(small_run):
    audit, con, d = small_run
    assert audit["status"] == "SUCCESS"
    assert list((d / "reports").glob("dq_report_*.md"))


def test_e2e_clean_is_unique_and_valid(small_run):
    _, con, _ = small_run
    a = pd.read_sql("select * from clean_appointments", con)
    assert a["appointment_id"].is_unique
    assert set(a["attendance_code"]) <= {"0", "2", "3", "4", "5", "6", "7"}
    assert (pd.to_datetime(a["booking_date"]) <= pd.to_datetime(a["appointment_datetime"])).all()
    p = pd.read_sql("select * from clean_patients", con)
    assert p["patient_id"].is_unique
    assert p["nhs_number"].dropna().map(nhs_number.is_valid).all()


def test_e2e_mart_ready_for_modelling(small_run):
    _, con, _ = small_run
    f = pd.read_sql("select * from mart_dna_features", con)
    assert 0.03 < f["target_dna"].mean() < 0.15
    assert set(f["dataset_split"]) == {"train", "valid", "test"}
    tr, te = f[f.dataset_split == "train"], f[f.dataset_split == "test"]
    assert pd.to_datetime(tr["appointment_datetime"]).max() < pd.to_datetime(te["appointment_datetime"]).min()
    assert set(features.MODEL_FEATURES) <= set(f.columns)
    assert not set(features.CONTEXT_ONLY) & set(features.MODEL_FEATURES)


def test_e2e_rejects_logged(small_run):
    _, con, _ = small_run
    r = pd.read_sql("select * from audit_dq_rejects", con)
    assert len(r) > 0 and r["raw_record"].notna().all()


def test_missing_required_column_gives_clear_error(tmp_path):
    from dna.extract import MappingError, extract, load_mapping
    generate(tmp_path, n_appointments=500, seed=1)
    a = pd.read_csv(tmp_path / "appointments_raw.csv", dtype=str).drop(columns=["booking_date"])
    a.to_csv(tmp_path / "appointments_raw.csv", index=False)
    with pytest.raises(MappingError, match="booking_date"):
        extract(tmp_path, load_mapping(ROOT / "mappings/synthetic.json"), "b1")
