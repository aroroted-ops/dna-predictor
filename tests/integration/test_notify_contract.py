"""Contract tests for the GOV.UK Notify integration, using the REAL official client
(notifications-python-client) with Notify's HTTP API replaced by a local fake. Nothing is sent.

Checks what Notify will actually receive: endpoint, auth, body shape, placeholders, and how each
Notify error response is handled.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pandas as pd
import pytest

pytest.importorskip("notifications_python_client")
import requests  # noqa: E402  (the official client uses requests)

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from dna import reminders as R  # noqa: E402

# Notify keys are "<name>-<service uuid>-<secret uuid>"
FAKE_KEY = "dna_test-" + "11111111-2222-3333-4444-555555555555" + "-" + "66666666-7777-8888-9999-000000000000"
TEMPLATE_ID = "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"


class FakeWarehouse:
    def __init__(self):
        self.rows = []

    def write(self, df, layer, name):
        self.rows += df.to_dict("records")
        return len(df)


class FakeResponse:
    def __init__(self, status, body):
        self.status_code, self._body = status, body
        self.text = json.dumps(body)
        self.headers = {"Content-Type": "application/json"}

    def json(self):
        return self._body

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.exceptions.HTTPError(response=self)


@pytest.fixture
def notify(monkeypatch):
    calls = []
    state = {"status": 201, "body": None}

    def fake_request(self, method, url, **kw):
        calls.append({"method": method, "url": url, "headers": kw.get("headers", {}),
                      "json": json.loads(kw["data"]) if kw.get("data") else kw.get("json")})
        body = state["body"] or {"id": "notif-123", "reference": calls[-1]["json"].get("reference"),
                                 "content": {"body": "x"}, "template": {"id": TEMPLATE_ID}}
        return FakeResponse(state["status"], body)

    monkeypatch.setattr(requests.Session, "request", fake_request)
    monkeypatch.setattr(requests, "request", lambda method, url, **kw: fake_request(None, method, url, **kw))
    monkeypatch.setenv("DNA_NOTIFY_TEMPLATE_EXTRA_REMINDER", TEMPLATE_ID)
    monkeypatch.setenv("DNA_NOTIFY_TEMPLATE_STANDARD_REMINDER", TEMPLATE_ID)
    client = R.GovUkNotifyClient(FAKE_KEY)
    return client, calls, state


APPT = pd.Series({"appointment_id": "APT0000001", "appointment_datetime": pd.Timestamp("2026-07-06 09:30"),
                  "clinic_name": "Cardiology OPD", "site_name": "Royal Infirmary"})
PATIENT = pd.Series({"patient_id": "PAT0000001", "has_mobile": 1})


def test_templates_placeholders_match_personalisation():
    svc = R.ReminderService(FakeWarehouse(), client=R.SimulatedNotifyClient())
    keys = set(svc.personalisation(APPT))
    for k, t in R.load_templates().items():
        used = set(re.findall(r"\(\((\w+)\)\)", t["body"]))
        assert used <= keys, f"{k}: Notify will reject, missing personalisation {used - keys}"
        assert len(R.render(t["body"], svc.personalisation(APPT))) <= 459, f"{k}: over 3 SMS fragments"
        assert not re.search(r"risk|predict|score|algorithm", t["body"], re.I)


def test_request_sent_to_notify_has_correct_shape(notify):
    client, calls, _ = notify
    wh = FakeWarehouse()
    out = R.ReminderService(wh, client=client).send(APPT, PATIENT, "extra_reminder", "it")
    assert out["status"] == "created" and out["provider_reference"] == "notif-123"
    c = calls[-1]
    assert c["method"].upper() == "POST"
    assert c["url"].endswith("/v2/notifications/sms")
    assert c["headers"]["Authorization"].startswith("Bearer ")
    body = c["json"]
    assert body["template_id"] == TEMPLATE_ID
    assert re.fullmatch(r"07700900\d{3}", body["phone_number"]), "must stay in Ofcom drama range in demos"
    assert body["reference"].startswith("APT0000001-")
    assert set(body["personalisation"]) == {"clinic_name", "site_name", "appointment_date", "appointment_time",
                                            "rebook_phone"}
    assert wh.rows[-1]["recipient_masked"] != body["phone_number"], "full number must not be logged"


@pytest.mark.parametrize("status,errors", [
    (400, [{"error": "ValidationError", "message": "phone_number Not a UK mobile number"}]),
    (400, [{"error": "BadRequestError", "message": "Can't send to this recipient using a team-only API key"}]),
    (403, [{"error": "AuthError", "message": "Invalid token: API key not found"}]),
    (429, [{"error": "RateLimitError", "message": "Exceeded rate limit for key type LIVE of 3000 requests per 60 seconds"}]),
    (429, [{"error": "TooManyRequestsError", "message": "Exceeded send limits (250000) for today"}]),
    (500, [{"error": "Exception", "message": "Internal server error"}]),
])
def test_notify_errors_are_logged_not_raised(notify, status, errors):
    client, calls, state = notify
    state.update(status=status, body={"status_code": status, "errors": errors})
    wh = FakeWarehouse()
    out = R.ReminderService(wh, client=client).send(APPT, PATIENT, "extra_reminder", "it")
    assert out["status"] == "error"
    assert errors[0]["message"].split(":")[0][:20] in (out["error"] or ""), out["error"]
    assert wh.rows and wh.rows[-1]["status"] == "error"


def test_missing_template_id_is_an_error_not_a_send(notify, monkeypatch):
    client, calls, _ = notify
    monkeypatch.delenv("DNA_NOTIFY_TEMPLATE_EXTRA_REMINDER")
    n = len(calls)
    out = R.ReminderService(FakeWarehouse(), client=client).send(APPT, PATIENT, "extra_reminder")
    assert out["status"] == "error" and len(calls) == n


def test_no_mobile_never_calls_notify(notify):
    client, calls, _ = notify
    n = len(calls)
    out = R.ReminderService(FakeWarehouse(), client=client).send(APPT, pd.Series({"patient_id": "P", "has_mobile": 0}),
                                                                 "extra_reminder")
    assert out["status"] == "no-mobile" and len(calls) == n


def test_retry_of_same_reminder_is_idempotent(notify):
    """Notify does not de-duplicate. If our side retries (timeout, double click, PAS retry),
    the reference should be stable so a duplicate can be detected and skipped."""
    client, calls, _ = notify
    svc = R.ReminderService(FakeWarehouse(), client=client)
    svc.send(APPT, PATIENT, "extra_reminder")
    svc.send(APPT, PATIENT, "extra_reminder")
    refs = [c["json"]["reference"] for c in calls[-2:]]
    assert len(calls) == 1 or refs[0] == refs[1], f"two texts sent with different references {refs}"


def test_delivery_status_is_followed_up():
    """A 'created' status is not delivery. Something must poll get_notification_by_id or
    receive Notify's delivery-receipt callback and update app.reminder_log."""
    src = (ROOT / "src").rglob("*.py")
    text = "\n".join(p.read_text(encoding="utf-8") for p in src)
    polled = re.search(r"\w\.status\(\s*\w", text)  # a caller of GovUkNotifyClient.status(...)
    callback = re.search(r"@app\.post\([^)]*(callback|receipt|delivery)", text)
    assert polled or callback, "no delivery-status update path: reminder_log stays at 'created' forever"
