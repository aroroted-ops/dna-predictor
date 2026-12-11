"""Phase 4 tests: scoring API, staff actions, reminders. Run with:  python -m pytest -q"""
import sqlite3
import sys
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dna import features  # noqa: E402
from dna.generate_synthetic import generate  # noqa: E402
from dna.model.run import ModelConfig  # noqa: E402
from dna.model.run import run as train  # noqa: E402
from dna.pipeline import Config  # noqa: E402
from dna.pipeline import run as etl  # noqa: E402
from dna.reminders import load_templates  # noqa: E402


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    d = tmp_path_factory.mktemp("api")
    generate(d / "raw", n_appointments=20_000, seed=5)
    db = f"sqlite:///{d / 'wh.db'}"
    etl(Config(source_dir=str(d / "raw"), mapping_path=str(ROOT / "mappings/synthetic.json"), db_url=db,
               report_dir=str(d / "rep")), log=lambda *_: None)
    res = train(ModelConfig(db_url=db, model_dir=str(d / "models"), report_dir=str(d / "rep/model"),
                            grid={"num_leaves": [15], "min_child_samples": [100], "learning_rate": [0.05]},
                            run_ablation=False), log=lambda *_: None)
    from dna.api.app import create_app
    return TestClient(create_app(db, res["model_dir"])), sqlite3.connect(d / "wh.db")


def first(client, band):
    rows = client.get("/api/clinic-list").json()["appointments"]
    return next(r for r in rows if r["risk_band"] == band)


def test_booked_appointments_are_loaded_and_not_trained_on(env):
    _, con = env
    a = pd.read_sql("select outcome_group, attendance_code, count(*) n from clean_appointments group by 1, 2", con)
    booked = a[a.outcome_group == "booked"]
    assert len(booked) == 1 and booked.attendance_code.iloc[0] == "0" and booked.n.iloc[0] > 100
    f = pd.read_sql("select count(*) n from mart_dna_features f join clean_appointments a using (appointment_id) "
                    "where a.outcome_group = 'booked'", con)
    assert f.n.iloc[0] == 0


def test_health_and_meta(env):
    c, _ = env
    assert c.get("/api/health").json()["status"] == "ok"
    m = c.get("/api/meta").json()
    assert m["default_date"] > m["as_of"] and m["notify_mode"] == "simulated"
    assert "ethnic_category" not in m["features"]


def test_clinic_list(env):
    c, _ = env
    r = c.get("/api/clinic-list").json()
    s = r["summary"]
    assert s["appointments"] == len(r["appointments"]) > 0
    assert abs(sum(x["expected_dnas"] for x in r["clinics"]) - s["expected_dnas"]) <= 0.05 * len(r["clinics"]) + 0.1
    a = r["appointments"][0]
    for k in ("risk_score", "risk_band", "suggested_action", "reason_text", "nhs_masked"):
        assert k in a
    assert a["nhs_masked"].startswith("***") or a["nhs_masked"] == "not recorded"
    assert all(x["risk_band"] == "High" for x in c.get("/api/clinic-list?band=High").json()["appointments"])


def test_slot_offer_needs_cancellation_first(env):
    c, _ = env
    aid = first(c, "Low")["appointment_id"]
    assert c.post(f"/api/appointments/{aid}/actions", json={"action_type": "slot_offered"}).status_code == 409
    assert c.post(f"/api/appointments/{aid}/actions", json={"action_type": "call_rebooked"}).status_code == 200
    assert c.post(f"/api/appointments/{aid}/actions", json={"action_type": "slot_offered"}).status_code == 200
    assert c.post(f"/api/appointments/{aid}/actions", json={"action_type": "delete_patient"}).status_code == 422


def test_reminders_simulated_and_never_mention_risk(env):
    c, con = env
    rows = [r for r in c.get("/api/clinic-list").json()["appointments"] if r["has_mobile"] == 1][:3]
    r = c.post("/api/reminders/send", json={"appointment_ids": [x["appointment_id"] for x in rows]}).json()
    assert r["provider"] == "simulated" and r["sent"] >= 1
    log = pd.read_sql("select * from app_reminder_log", con)
    assert log["recipient_masked"].str.startswith("07700").all()  # Ofcom drama range only
    banned = ("risk", "predict", "score", "likely to miss", "flag")
    for t in load_templates().values():
        assert not any(b in t["body"].lower() for b in banned)
    assert not log["message_preview"].str.lower().str.contains("|".join(banned)).any()


def test_no_mobile_is_not_sent(env):
    c, con = env
    rows = [r for r in c.get("/api/clinic-list").json()["appointments"] if r["has_mobile"] == 0]
    if not rows:
        pytest.skip("no patient without a mobile on this day")
    r = c.post("/api/reminders/send", json={"appointment_ids": [rows[0]["appointment_id"]]}).json()
    assert r["results"][0]["status"] == "no-mobile" and r["sent"] == 0


def test_score_adhoc_booking(env):
    c, con = env
    pid = pd.read_sql("select patient_id from clean_patients limit 1", con).patient_id.iloc[0]
    clinic = pd.read_sql("select clinic_code from clean_clinics limit 1", con).clinic_code.iloc[0]
    body = {"patient_id": pid, "clinic_code": clinic, "appointment_datetime": "2026-07-10T09:30",
            "booking_date": "2026-05-01"}
    r = c.post("/api/score", json=body).json()
    assert 0 < r["risk_score"] < 1 and r["lead_time_days"] == 70
    assert c.post("/api/score", json={**body, "patient_id": "NOPE"}).status_code == 404
    assert c.post("/api/score", json={**body, "booking_date": "2026-08-01"}).status_code == 422


def test_scores_match_model_scoring_path(env):
    """The API must produce the same score as the training-time scoring code for the same features."""
    c, _ = env
    scorer = c.app.state.scorer
    day = scorer.next_working_day()
    s1 = scorer.score_day(day).set_index("appointment_id")["risk_score"]
    s2 = scorer.score(scorer.booked(day)).set_index("appointment_id")["risk_score"]
    assert (s1 == s2).all()


def test_batch_scoring_persists(env):
    c, con = env
    r = c.post("/api/score/batch?days=5").json()
    n = pd.read_sql("select count(*) n from app_upcoming_scores", con).n.iloc[0]
    assert r["scored"] == n > 0


def test_api_key(env, monkeypatch):
    c, _ = env
    monkeypatch.setenv("DNA_API_KEY", "secret")
    assert c.get("/api/meta").status_code == 401
    assert c.get("/api/meta", headers={"X-API-Key": "secret"}).status_code == 200
    assert c.get("/api/health").status_code == 200


def test_history_ties_are_order_independent():
    appts = pd.DataFrame({"patient_id": ["P"] * 3, "appointment_id": ["A", "B", "C"],
                          "appointment_datetime": pd.to_datetime(["2025-01-01 09:00", "2025-01-01 09:00",
                                                                  "2025-03-01 09:00"]),
                          "is_dna": [1, 0, 0], "is_attended": [0, 1, 1], "cancelled_by": [None] * 3})
    out = []
    for order in ([0, 1, 2], [1, 0, 2]):
        a = appts.iloc[order]
        t = a[["appointment_id", "patient_id"]].assign(
            prediction_cutoff=a["appointment_datetime"].dt.normalize() - pd.Timedelta(days=7))
        out.append(features.history_features(a, t).set_index("appointment_id").loc["C", "prior_appointments"])
    assert out == [2, 2]
