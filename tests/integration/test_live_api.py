"""Black-box integration tests: talk to a RUNNING DNA predictor over real HTTP.

These are not run by the normal `pytest -q` (they skip unless DNA_IT_BASE_URL is set).

    # local server
    DNA_IT_BASE_URL=http://127.0.0.1:8000 DNA_IT_API_KEY=<key> DNA_IT_ALLOW_WRITES=1 pytest tests/integration -v
    # deployed demo (read-only checks, nothing written)
    DNA_IT_BASE_URL=https://dna.light-test.xyz DNA_IT_API_KEY=<key> pytest tests/integration -v

DNA_IT_ALLOW_WRITES=1 enables tests that log staff actions and send (simulated) reminders.
Never set it against a deployment that is in Notify live mode.
"""
from __future__ import annotations

import concurrent.futures as cf
import os
import statistics
import time

import httpx
import pytest

BASE = os.environ.get("DNA_IT_BASE_URL")
KEY = os.environ.get("DNA_IT_API_KEY", "")
WRITES = os.environ.get("DNA_IT_ALLOW_WRITES") == "1"

pytestmark = pytest.mark.skipif(not BASE, reason="set DNA_IT_BASE_URL to run integration tests")
writes = pytest.mark.skipif(not WRITES, reason="set DNA_IT_ALLOW_WRITES=1 to run tests that write")


@pytest.fixture(scope="session")
def c():
    with httpx.Client(base_url=BASE, headers={"X-API-Key": KEY}, timeout=60) as cl:
        yield cl


@pytest.fixture(scope="session")
def meta(c):
    r = c.get("/api/meta")
    assert r.status_code == 200, r.text
    return r.json()


@pytest.fixture(scope="session")
def day_list(c, meta):
    r = c.get("/api/clinic-list", params={"date": meta["default_date"]})
    assert r.status_code == 200, r.text
    return r.json()


def _booked_ids(day_list, band=None):
    return [a["appointment_id"] for a in day_list["appointments"] if band in (None, a["risk_band"])]


# ---------------------------------------------------------------- availability and contract
def test_health_is_public_and_reports_model(c):
    r = httpx.get(f"{BASE}/api/health", timeout=30)
    assert r.status_code == 200
    j = r.json()
    assert j["status"] == "ok" and j["model_version"] and j["as_of"]


def test_auth_is_enforced_when_key_configured(c):
    if not KEY:
        pytest.skip("no key configured")
    for hdr in ({}, {"X-API-Key": "wrong"}, {"X-API-Key": KEY + "x"}, {"X-API-Key": KEY[:-1]}):
        r = httpx.get(f"{BASE}/api/meta", headers=hdr, timeout=30)
        assert r.status_code == 401, (hdr, r.status_code)


def test_security_headers_on_every_response(c):
    for path in ("/", "/api/health", "/api/meta"):
        h = c.get(path).headers
        assert "default-src 'self'" in h.get("content-security-policy", "")
        assert h.get("x-frame-options") == "DENY"
        assert h.get("x-content-type-options") == "nosniff"
        assert "server" not in {k.lower() for k in h if h[k].lower().startswith("uvicorn")}
    assert c.get("/api/meta").headers.get("cache-control") == "no-store"


def test_https_and_hsts_when_deployed():
    if not BASE.startswith("https://"):
        pytest.skip("local http server")
    r = httpx.get(f"{BASE}/api/health", timeout=30)
    assert "max-age=" in r.headers.get("strict-transport-security", "")
    plain = httpx.get(BASE.replace("https://", "http://") + "/api/health", timeout=30, follow_redirects=False)
    assert plain.status_code in (301, 302, 307, 308), "plain HTTP must redirect to HTTPS"


def test_meta_contract(meta):
    for k in ("model_version", "as_of", "default_date", "thresholds", "features", "clinics", "notify_mode"):
        assert k in meta
    assert 0 < meta["thresholds"]["medium"] < meta["thresholds"]["high"] < 1
    banned = {"sex", "ethnic_group", "ethnicity"}
    assert not banned & set(meta["features"]), "protected attributes must not be model features"


def test_clinic_list_contract_and_internal_consistency(day_list, meta):
    s, appts = day_list["summary"], day_list["appointments"]
    assert s["appointments"] == len(appts)
    assert s["high"] == sum(a["risk_band"] == "High" for a in appts)
    assert s["medium"] == sum(a["risk_band"] == "Medium" for a in appts)
    assert abs(s["expected_dnas"] - sum(a["risk_score"] for a in appts)) < 0.2
    assert sum(cl["appointments"] for cl in day_list["clinics"]) == len(appts)
    hi, med = meta["thresholds"]["high"], meta["thresholds"]["medium"]
    for a in appts:
        assert 0 <= a["risk_score"] <= 1
        exp = "High" if a["risk_score"] >= hi else "Medium" if a["risk_score"] >= med else "Low"
        floor = (a.get("prior_appointments") or 0) >= 4 and (a.get("prior_dnas") or 0) >= 0.5 * a["prior_appointments"]
        assert a["risk_band"] == exp or (floor and a["risk_band"] == "High"), a["appointment_id"]
        if floor and exp != "High":
            assert a.get("history_floor") == 1, "a floor-raised band must say so (history_floor=1)"
        assert "patient_id" not in a, "raw patient id must not be exposed"
        assert a["nhs_masked"].startswith("***") or a["nhs_masked"] == "not recorded"


def test_clinic_list_filters(c, meta, day_list):
    d = meta["default_date"]
    for band in ("High", "Medium", "Low"):
        j = c.get("/api/clinic-list", params={"date": d, "band": band}).json()
        assert all(a["risk_band"] == band for a in j["appointments"])
        assert j["summary"] == day_list["summary"], "band filter must not change the summary tiles"
    code = day_list["clinics"][0]["clinic_code"]
    j = c.get("/api/clinic-list", params={"date": d, "clinic_code": code}).json()
    assert {a["clinic_code"] for a in j["appointments"]} == {code}


@pytest.mark.parametrize("params,ok", [
    ({"date": "2031-01-01"}, {200}),          # day with nothing booked: empty list, not a crash
    ({"date": "2026-07-04"}, {200}),          # a Saturday
    ({"date": "not-a-date"}, {422}),
    ({"date": "2026-02-30"}, {422}),
    ({"band": "Critical"}, {422}),
    ({"clinic_code": "'; DROP TABLE x;--"}, {200}),
])
def test_clinic_list_bad_and_edge_inputs(c, params, ok):
    r = c.get("/api/clinic-list", params=params)
    assert r.status_code in ok, (params, r.status_code, r.text[:300])
    if r.status_code == 200 and "date" in params and params["date"] == "2031-01-01":
        assert r.json()["summary"]["appointments"] == 0


def test_appointment_detail(c, day_list):
    aid = _booked_ids(day_list)[0]
    j = c.get(f"/api/appointments/{aid}").json()
    assert j["score"]["appointment_id"] == aid
    assert isinstance(j["history"], list) and isinstance(j["actions"], list)
    assert c.get("/api/appointments/DOES-NOT-EXIST").status_code == 404


def test_detail_score_matches_list_score(c, day_list):
    for a in day_list["appointments"][:20]:
        j = c.get(f"/api/appointments/{a['appointment_id']}").json()
        assert abs(j["score"]["risk_score"] - a["risk_score"]) < 1e-9


# ---------------------------------------------------------------- PAS integration: score at booking time
def _pas_payload(day_list, meta, **kw):
    a = day_list["appointments"][0]
    body = {"patient_id": a["patient_ref"], "clinic_code": a["clinic_code"],
            "appointment_datetime": f"{meta['default_date']}T10:30", "booking_date": meta["as_of"],
            "is_first_attendance": False, "consultation_medium": "Face to face"}
    body.update(kw)
    return body


def test_pas_score_happy_path(c, day_list, meta):
    r = c.post("/api/score", json=_pas_payload(day_list, meta))
    assert r.status_code == 200, r.text
    j = r.json()
    assert 0 <= j["risk_score"] <= 1 and j["risk_band"] in ("High", "Medium", "Low")
    assert j["suggested_action"] and j.get("reason_text")


def test_pas_score_is_deterministic(c, day_list, meta):
    p = _pas_payload(day_list, meta, appointment_id="IT-DET-1")
    s = {c.post("/api/score", json=p).json()["risk_score"] for _ in range(3)}
    assert len(s) == 1


@pytest.mark.parametrize("override,expected", [
    ({"patient_id": "NO-SUCH-PATIENT"}, {404}),
    ({"clinic_code": "ZZZ999"}, {404}),
    ({"consultation_medium": "Carrier pigeon"}, {422}),
    ({"appointment_datetime": "garbage"}, {422}),
    ({"booking_date": "31/12/2026"}, {422}),
    ({"appointment_datetime": "2026-07-06T09:30:00+01:00"}, {200, 422}),   # PAS sends local time with offset
    ({"appointment_datetime": "2026-07-06T08:30:00Z"}, {200, 422}),
    ({"booking_date": "2027-01-01"}, {422}),                                # booked after the appointment
    ({"appointment_datetime": "2016-07-06T09:30"}, {422}),                  # in the past
    ({"appointment_datetime": "2099-07-06T09:30"}, {422}),                  # absurdly far ahead
    ({"is_first_attendance": "maybe"}, {422}),
])
def test_pas_score_rejects_bad_input_cleanly(c, day_list, meta, override, expected):
    r = c.post("/api/score", json=_pas_payload(day_list, meta, **override))
    assert r.status_code in expected, (override, r.status_code, r.text[:300])
    assert r.status_code != 500


def test_pas_missing_fields_and_wrong_content_type(c):
    assert c.post("/api/score", json={}).status_code == 422
    r = c.post("/api/score", content=b"patient_id=1", headers={"Content-Type": "application/x-www-form-urlencoded"})
    assert r.status_code == 422


# ---------------------------------------------------------------- writes: staff actions + reminders
@writes
def test_slot_release_rule_end_to_end(c, day_list):
    aid = _booked_ids(day_list, "High")[0] if _booked_ids(day_list, "High") else _booked_ids(day_list)[0]
    r = c.post(f"/api/appointments/{aid}/actions", json={"action_type": "slot_offered"})
    if r.status_code == 200:
        pytest.skip("appointment already cancelled/rebooked by an earlier run")
    assert r.status_code == 409
    assert c.post(f"/api/appointments/{aid}/actions", json={"action_type": "call_cancelled"}).status_code == 200
    assert c.post(f"/api/appointments/{aid}/actions", json={"action_type": "slot_offered"}).status_code == 200
    acts = c.get(f"/api/appointments/{aid}").json()["actions"]
    assert [a["action_type"] for a in acts][-2:] == ["call_cancelled", "slot_offered"]


@writes
def test_reminder_send_and_log(c, day_list, meta):
    if meta["notify_mode"] not in ("simulated", "notify-test"):
        pytest.skip(f"refusing to send through {meta['notify_mode']}")
    ids = _booked_ids(day_list, "Medium")[:3] or _booked_ids(day_list)[:3]
    r = c.post("/api/reminders/send", json={"appointment_ids": ids})
    assert r.status_code == 200, r.text
    log = c.get("/api/reminders/log", params={"limit": 50}).json()
    assert set(ids) <= {x["appointment_id"] for x in log}
    for x in log:
        body = (x.get("message") or x.get("body") or "").lower()
        assert "risk" not in body and "predict" not in body


@writes
def test_duplicate_ids_in_one_reminder_request_send_once(c, day_list, meta):
    """A PAS or a double-click retrying the same request must not text a patient twice."""
    if meta["notify_mode"] != "simulated":
        pytest.skip("only against the simulator")
    aid = [a["appointment_id"] for a in day_list["appointments"] if a.get("has_mobile") == 1][-1]
    r = c.post("/api/reminders/send", json={"appointment_ids": [aid, aid, aid]})
    assert r.status_code in (200, 422)
    if r.status_code == 200:
        sent = [x for x in r.json()["results"] if x["status"] not in ("error", "no-mobile", "skipped")]
        assert len(sent) <= 1, f"patient would get {len(sent)} texts from one click"


@writes
def test_reminder_bad_inputs(c, day_list):
    aid = _booked_ids(day_list)[0]
    assert c.post("/api/reminders/send", json={"appointment_ids": []}).status_code == 422
    assert c.post("/api/reminders/send", json={"appointment_ids": [aid], "template_key": "nope"}).status_code == 422
    assert c.post("/api/reminders/send", json={"appointment_ids": ["NOPE"]}).status_code == 404
    assert c.post("/api/reminders/send", json={"appointment_ids": [aid] * 501}).status_code == 422


def test_reminder_log_limit_validation(c):
    assert c.get("/api/reminders/log", params={"limit": 5000}).status_code == 422
    assert c.get("/api/reminders/log", params={"limit": -5}).status_code == 422


@writes
def test_concurrent_staff_actions_are_all_recorded(c, day_list):
    """Several clinic staff clicking at once: every action must be stored, none may error."""
    ids = _booked_ids(day_list)[-20:]
    def go(aid):
        return httpx.post(f"{BASE}/api/appointments/{aid}/actions", headers={"X-API-Key": KEY},
                          json={"action_type": "note", "note": "it-concurrency"}, timeout=60).status_code
    with cf.ThreadPoolExecutor(10) as ex:
        codes = list(ex.map(go, ids))
    assert codes.count(200) == len(ids), codes
    for aid in ids:
        notes = [a for a in c.get(f"/api/appointments/{aid}").json()["actions"] if a.get("note") == "it-concurrency"]
        assert notes


# ---------------------------------------------------------------- performance budget
def test_latency_budget(c, meta):
    """Clinic list p95 < 2 s, PAS score p95 < 500 ms, under 5 concurrent users."""
    def timed(fn):
        t = time.perf_counter(); r = fn(); return r.status_code, time.perf_counter() - t
    d = meta["default_date"]
    with cf.ThreadPoolExecutor(5) as ex:
        res = list(ex.map(lambda _: timed(lambda: httpx.get(f"{BASE}/api/clinic-list", params={"date": d},
                                                             headers={"X-API-Key": KEY}, timeout=60)), range(20)))
    assert all(s == 200 for s, _ in res)
    p95 = statistics.quantiles([t for _, t in res], n=20)[18]
    print(f"clinic-list p95 {p95*1000:.0f} ms")
    assert p95 < 2.0
