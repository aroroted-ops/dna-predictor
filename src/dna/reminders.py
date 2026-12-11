"""Reminder module: simulated now, GOV.UK Notify later, with no code changes elsewhere.

    DNA_NOTIFY_MODE=simulated   (default) nothing leaves the machine; realistic statuses are logged
    DNA_NOTIFY_MODE=notify      real sends through GOV.UK Notify; needs DNA_NOTIFY_API_KEY and
                                template IDs in config/notify_templates.json

Start with a Notify *test* API key: every message comes back "delivered" and
nothing is actually sent. Move to a "team and guest list" key for real phones
in a pilot, and to a live key only once the trust's information governance
has signed off.

Patient-facing wording never mentions risk scores or predictions. The
message is the same as any patient would get; only who gets an extra one
changes.
"""
from __future__ import annotations

import hashlib
import json
import os
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
TEMPLATES_FILE = ROOT / "config" / "notify_templates.json"


def load_templates(path: Path = TEMPLATES_FILE) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))["templates"]


def render(body: str, personalisation: dict) -> str:
    """Notify uses ((placeholder)) syntax. This renders the same thing locally for previews."""
    for k, v in personalisation.items():
        body = body.replace(f"(({k}))", str(v))
    return body


@dataclass
class SendResult:
    provider: str
    provider_reference: str | None
    status: str
    error: str | None = None


class NotifyClient(Protocol):
    name: str

    def send_sms(self, phone: str, template_id: str, personalisation: dict, reference: str) -> SendResult: ...


class SimulatedNotifyClient:
    """Behaves like Notify, but nothing is sent. Outcome is deterministic per reference (repeatable demos)."""
    name = "simulated"

    def send_sms(self, phone, template_id, personalisation, reference) -> SendResult:
        h = int(hashlib.sha256(reference.encode()).hexdigest(), 16) % 100
        status = "delivered" if h < 95 else ("temporary-failure" if h < 97 else "permanent-failure")
        return SendResult(self.name, str(uuid.uuid4()), status)


class GovUkNotifyClient:
    """Thin wrapper on the official client (`pip install notifications-python-client`)."""
    name = "govuk-notify"

    def __init__(self, api_key: str):
        from notifications_python_client.notifications import NotificationsAPIClient
        self.client = NotificationsAPIClient(api_key)

    def send_sms(self, phone, template_id, personalisation, reference) -> SendResult:
        try:
            r = self.client.send_sms_notification(phone_number=phone, template_id=template_id,
                                                  personalisation=personalisation, reference=reference)
            return SendResult(self.name, r.get("id"), "created")
        except Exception as e:  # HTTPError from the client carries Notify's message
            return SendResult(self.name, None, "error", str(e)[:500])

    def status(self, notification_id: str) -> str:
        return self.client.get_notification_by_id(notification_id).get("status", "unknown")


def client_from_env() -> NotifyClient:
    mode = os.environ.get("DNA_NOTIFY_MODE", "simulated").lower()
    if mode == "notify":
        key = os.environ.get("DNA_NOTIFY_API_KEY")
        if not key:
            raise RuntimeError("DNA_NOTIFY_MODE=notify needs DNA_NOTIFY_API_KEY")
        return GovUkNotifyClient(key)
    return SimulatedNotifyClient()


# ---------------------------------------------------------------- contact details
def contact_for(patient: pd.Series) -> str | None:
    """Mobile number for a patient.

    Synthetic data has no phone numbers, so a fake number is made in Ofcom's range reserved for
    drama (07700 900000–900999), which can never reach a real person. For a trust, replace this
    with a lookup of the PAS contact field, and respect any SMS opt-out flag.
    """
    if pd.isna(patient.get("has_mobile")) or int(patient["has_mobile"]) == 0:
        return None
    n = int(hashlib.sha256(str(patient["patient_id"]).encode()).hexdigest(), 16) % 1000
    return f"07700900{n:03d}"


def mask_phone(p: str | None) -> str | None:
    return None if not p else p[:5] + " ***" + p[-3:]


# ---------------------------------------------------------------- service
class ReminderService:
    def __init__(self, warehouse, client: NotifyClient | None = None, templates: dict | None = None):
        self.wh = warehouse
        self.client = client or client_from_env()
        self.templates = templates or load_templates()
        self.rebook_phone = os.environ.get("DNA_REBOOK_PHONE", "0300 000 0000")

    def personalisation(self, appt: pd.Series) -> dict:
        dt = pd.Timestamp(appt["appointment_datetime"])
        return {"clinic_name": appt["clinic_name"], "site_name": appt["site_name"],
                "appointment_date": f"{dt:%A} {dt.day} {dt:%B %Y}", "appointment_time": f"{dt:%H:%M}",
                "rebook_phone": self.rebook_phone}

    def send(self, appt: pd.Series, patient: pd.Series, template_key: str, requested_by: str = "system") -> dict:
        if template_key not in self.templates:
            raise ValueError(f"Unknown template '{template_key}'. Options: {list(self.templates)}")
        tpl = self.templates[template_key]
        rid = uuid.uuid4().hex[:16]
        phone = contact_for(patient)
        pers = self.personalisation(appt)
        preview = render(tpl["body"], pers)
        if phone is None:
            res = SendResult(self.client.name, None, "no-mobile", "No mobile number on record: phone or send a letter")
        else:
            template_id = os.environ.get(f"DNA_NOTIFY_TEMPLATE_{template_key.upper()}") or tpl.get("notify_template_id")
            if self.client.name != "simulated" and not template_id:
                res = SendResult(self.client.name, None, "error", f"No Notify template id configured for {template_key}")
            else:
                res = self.client.send_sms(phone, template_id or "simulated", pers,
                                           reference=f"{appt['appointment_id']}-{rid}")
        row = {"reminder_id": rid, "appointment_id": appt["appointment_id"], "channel": "sms",
               "template_key": template_key, "recipient_masked": mask_phone(phone), "provider": res.provider,
               "provider_reference": res.provider_reference, "status": res.status, "message_preview": preview,
               "requested_by": requested_by, "requested_at": pd.Timestamp.now().floor("s"), "error": res.error}
        self.wh.write(pd.DataFrame([row]), "app", "reminder_log")
        return {k: (str(v) if isinstance(v, pd.Timestamp) else v) for k, v in row.items()}
