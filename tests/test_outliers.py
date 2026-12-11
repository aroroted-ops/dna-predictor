"""Outlier packs as regression tests: every answer-key item must pass. Run with:  python -m pytest -q

Packs 01, 03 and 04 are run against a model trained only on the main warehouse (pack 02 is drift
data that the production model may have been trained on, so it is checked with its own test).
"""
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dna import incidents  # noqa: E402
from dna.generate_synthetic import generate  # noqa: E402
from dna.model.run import ModelConfig  # noqa: E402
from dna.model.run import run as train  # noqa: E402
from dna.pipeline import Config  # noqa: E402
from dna.pipeline import run as etl  # noqa: E402
from dna.transform import normalise_nhs, nhs_ok, parse_dates, parse_times  # noqa: E402
from dna.validation.outlier_suite import run_suite  # noqa: E402

PACKS = ROOT / "outlier_datasets"


@pytest.fixture(scope="module")
def model_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("om")
    generate(d / "raw", n_appointments=20_000, seed=9)
    db = f"sqlite:///{d / 'wh.db'}"
    etl(Config(source_dir=str(d / "raw"), mapping_path=str(ROOT / "mappings/synthetic.json"), db_url=db,
               report_dir=str(d / "rep")), log=lambda *_: None)
    res = train(ModelConfig(db_url=db, model_dir=str(d / "models"), report_dir=str(d / "rep/model"),
                            grid={"num_leaves": [15], "min_child_samples": [100], "learning_rate": [0.05]},
                            run_ablation=False), log=lambda *_: None)
    return Path(res["model_dir"]), d


@pytest.mark.skipif(not PACKS.exists(), reason="outlier_datasets/ not present")
def test_outlier_packs_all_pass(model_dir, monkeypatch):
    md, d = model_dir
    monkeypatch.chdir(d)  # drift reports and reference data stay in the temp folder
    res = run_suite(PACKS, d / "val", md, only=["01", "03", "04"], log=lambda *_: None)
    bad = res[res.result != "PASS"]
    assert bad.empty, bad[["pack", "record_id", "outlier_type", "evidence"]].to_string()


def test_parsers_reject_silent_errors():
    t = parse_times(pd.Series(["25:15", "9.30am", "14:05", "abc"])).tolist()
    assert pd.isna(t[0]) and t[1] == pd.Timedelta("09:30:00") and t[2] == pd.Timedelta("14:05:00") and pd.isna(t[3])
    assert normalise_nhs(pd.Series(["999 241 6297"])).iloc[0] == "9992416297"
    assert not nhs_ok("0000000000")  # passes modulus 11 but is a placeholder
    d = parse_dates(pd.Series(["07/23/1984", "1984-07-23T00:00:00Z"]), ["%Y-%m-%d", "%d/%m/%Y"])
    assert pd.isna(d.iloc[0]) and d.iloc[1] == pd.Timestamp("1984-07-23")


def test_incident_detection_has_no_false_alarms_on_normal_days():
    days = pd.bdate_range("2026-01-05", periods=60)
    rows = []
    for i, day in enumerate(days):
        for j in range(100):
            rows.append({"appointment_id": f"A{i}-{j}", "clinic_code": f"C{j % 10}",
                         "appointment_datetime": day + pd.Timedelta(hours=9), "outcome_group": "dna" if j % 13 == 0 else "attended",
                         "is_dna": int(j % 13 == 0), "cancelled_by": None})
    a = pd.DataFrame(rows)
    assert incidents.detect(a).empty
    snow = a["appointment_datetime"].dt.normalize() == days[30]
    a.loc[snow & (a.index % 2 == 0), ["outcome_group", "is_dna"]] = ["dna", 1]
    inc = incidents.detect(a)
    assert list(inc.incident_type) == ["dna_spike"] and inc.incident_date.iloc[0] == days[30]
    ex = incidents.exclusion_flags(a, inc)
    assert ex.loc[snow.to_numpy(), "exclude_from_training"].eq(1).all() and ex["exclude_from_training"].sum() == snow.sum()
