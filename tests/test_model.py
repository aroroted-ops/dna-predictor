"""Phase 3 tests. Run with:  python -m pytest -q"""
import sqlite3
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dna.generate_synthetic import generate  # noqa: E402
from dna.model import data as dd  # noqa: E402
from dna.model import explain, fairness  # noqa: E402
from dna.model.run import ModelConfig, run  # noqa: E402
from dna.pipeline import Config  # noqa: E402
from dna.pipeline import run as etl  # noqa: E402


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    d = tmp_path_factory.mktemp("model")
    generate(d / "raw", n_appointments=20_000, seed=11)
    db = f"sqlite:///{d / 'wh.db'}"
    etl(Config(source_dir=str(d / "raw"), mapping_path=str(ROOT / "mappings/synthetic.json"), db_url=db,
               report_dir=str(d / "reports")), log=lambda *_: None)
    res = run(ModelConfig(db_url=db, model_dir=str(d / "models"), report_dir=str(d / "reports/model"),
                          grid={"num_leaves": [15], "min_child_samples": [100], "learning_rate": [0.05]},
                          run_ablation=False, truth_path=str(d / "truth/appointments_truth.csv")),
              log=lambda *_: None)
    return res, sqlite3.connect(d / "wh.db"), db


def test_model_beats_random_and_is_calibrated(trained):
    res, _, _ = trained
    assert res["test"]["roc_auc"] > 0.58
    assert abs(res["test"]["mean_predicted"] - res["test"]["dna_rate"]) < 0.02


def test_ethnicity_and_reminders_never_features(trained):
    res, _, _ = trained
    bundle = joblib.load(Path(res["model_dir"]) / "model.joblib")
    feats = bundle["numeric"] + bundle["categorical"]
    assert "ethnic_category" not in feats and "reminder_delivered" not in feats and "sex" not in feats


def test_shap_values_add_up_to_prediction(trained):
    res, _, db = trained
    bundle = joblib.load(Path(res["model_dir"]) / "model.joblib")
    df = dd.load(db).head(500)
    sv = explain.shap_values(bundle["model"], df, bundle["numeric"], bundle["categorical"], bundle["categories"])
    p_shap = 1 / (1 + np.exp(-sv.sum(axis=1)))
    from dna.model.train import predict_lgb
    p = predict_lgb(bundle["model"], df, bundle["numeric"], bundle["categorical"], bundle["categories"])
    assert np.allclose(p_shap, p, atol=1e-6)


def test_predictions_written_with_reasons(trained):
    res, con, _ = trained
    p = pd.read_sql("select * from mart_dna_predictions", con)
    f = pd.read_sql("select count(*) n from mart_dna_features", con)
    assert len(p) == f["n"].iloc[0]
    assert p["risk_score"].between(0, 1).all()
    assert set(p["risk_band"]) == {"High", "Medium", "Low"}
    high = p[p["risk_band"] == "High"]
    assert high["reason_1"].notna().mean() > 0.95
    assert not p["reason_text"].str.contains("age group|deprivation decile", case=False).any()


def test_fairness_and_audit_tables(trained):
    _, con, _ = trained
    f = pd.read_sql("select * from mart_fairness_metrics", con)
    assert {"age_band", "deprivation_quintile", "sex_group", "ethnic_group"} <= set(f["dimension"])
    assert f["calib_ratio"].notna().all()
    runs = pd.read_sql("select * from audit_model_runs", con)
    assert len(runs) == 1 and runs["test_roc_auc"].iloc[0] > 0.5


def test_report_files(trained):
    res, _, _ = trained
    rdir = Path(res["report"]).parent
    for f in ["model_report.md", "capacity_curve.png", "calibration.png", "shap_importance.png",
              "shap_drivers.png", "fairness.png", "fairness_metrics.csv"]:
        assert (rdir / f).exists(), f


def test_reason_text_examples():
    r = pd.Series({"prior_dnas": 3, "prior_appointments": 7, "prior_patient_cancellations": 0,
                   "days_since_last_appointment": 40, "lead_time_days": 70})
    assert explain.reason_text("history", r) == "3 previous missed appointments (43% of past visits)"
    assert explain.reason_text("lead_time", r) == "booked 10 weeks ahead"


def test_fairness_wilson_and_status():
    lo, hi = fairness.wilson(20, 100)
    assert 0.13 < lo < 0.2 < hi < 0.29
    df = pd.DataFrame({"target_dna": [1, 0] * 400, "g": ["a"] * 400 + ["b"] * 400})
    p = np.r_[np.where(np.arange(400) % 2 == 0, 0.9, 0.1), np.full(400, 0.5)]
    t = fairness.group_metrics(df, p, 0.6, "g", min_n=50, min_pos=10).set_index("group")
    assert t.loc["a", "recall"] == 1.0 and t.loc["b", "recall"] == 0.0
    assert t.loc["b", "status"].startswith("REVIEW")
