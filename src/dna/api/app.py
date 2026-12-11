"""FastAPI service: scores upcoming appointments, records staff actions, sends reminders.

Run:  python run_app.py            then open http://127.0.0.1:8000  (API docs at /docs)

Security
    DNA_API_KEY   if set, every /api call except /api/health needs the header `X-API-Key`
                  (compared in constant time).
    DNA_ENV=production
                  refuses to start without a DNA_API_KEY of at least 24 characters, turns off
                  the interactive API docs (/docs) unless DNA_ENABLE_DOCS=1, and sends HSTS.
    Always on     security headers (CSP with no inline script, no framing, nosniff, no referrer),
                  no-store caching on /api, and one JSON access-log line per request on stdout
                  (method, path, status, time; no request bodies, so no patient data).
A real deployment also sits behind the trust's single sign-on (NHS CIS2 / Entra ID) and HTTPS.
"""
from __future__ import annotations

import hmac
import json
import logging
import os
import sys
import time
import uuid
from datetime import date as Date
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from dna.reminders import ReminderService
from dna.scoring import Scorer, mask_nhs

STATIC = Path(__file__).parent / "static"

ACTION_TYPES = {
    "call_confirmed": "Called: patient confirmed",
    "call_no_answer": "Called: no answer",
    "call_changed_medium": "Called: switched to phone/video",
    "call_rebooked": "Called: rebooked to another date",
    "call_cancelled": "Called: patient cancelled",
    "slot_offered": "Slot offered to waiting list",
    "reminder_sent": "Extra reminder sent",
    "note": "Note",
}
# a slot may only be offered to someone else once the booked patient has given it up
SLOT_RELEASE_REQUIRES = {"call_rebooked", "call_cancelled"}


class ActionIn(BaseModel):
    action_type: Literal[tuple(ACTION_TYPES)]  # type: ignore[valid-type]
    note: str | None = Field(None, max_length=1000)
    performed_by: str = Field("demo.user", max_length=100)


class ReminderIn(BaseModel):
    appointment_ids: list[str] = Field(..., min_length=1, max_length=500)
    template_key: str = "extra_reminder"
    requested_by: str = Field("demo.user", max_length=100)


class NewAppointmentIn(BaseModel):
    """Score a booking that is not yet in the warehouse (e.g. called from the PAS at booking time)."""
    appointment_id: str = Field(default_factory=lambda: "ADHOC-" + uuid.uuid4().hex[:8])
    patient_id: str
    clinic_code: str
    appointment_datetime: str = Field(..., examples=["2026-07-06T09:30"])
    booking_date: str = Field(..., examples=["2026-05-20"])
    is_first_attendance: bool = False
    consultation_medium: Literal["Face to face", "Telephone", "Video"] = "Face to face"


def _records(df: pd.DataFrame) -> list[dict]:
    df = df.copy()
    for c in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[c]):
            df[c] = df[c].dt.strftime("%Y-%m-%dT%H:%M")
    return df.replace({np.nan: None}).to_dict(orient="records")


SECURITY_HEADERS = {
    "Content-Security-Policy": "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
                               "img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'; "
                               "base-uri 'none'; form-action 'self'",
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
    "Permissions-Policy": "camera=(), microphone=(), geolocation=(), payment=()",
    "Cross-Origin-Opener-Policy": "same-origin",
}
DOCS_CSP = ("default-src 'self'; script-src 'self' https://cdn.jsdelivr.net 'unsafe-inline'; "
            "style-src 'self' https://cdn.jsdelivr.net 'unsafe-inline'; img-src 'self' data: https://fastapi.tiangolo.com; "
            "frame-ancestors 'none'")

access_log = logging.getLogger("dna.access")
if not access_log.handlers:
    _h = logging.StreamHandler(sys.stdout)
    _h.setFormatter(logging.Formatter("%(message)s"))
    access_log.addHandler(_h)
    access_log.setLevel(logging.INFO)
    access_log.propagate = False


def _production() -> bool:
    return os.environ.get("DNA_ENV", "").lower() == "production"


def create_app(db_url: str | None = None, model_path: str | None = None) -> FastAPI:
    if _production() and len(os.environ.get("DNA_API_KEY", "")) < 24:
        raise RuntimeError("DNA_ENV=production needs DNA_API_KEY set to at least 24 characters")
    db_url = db_url or os.environ.get("DNA_DB_URL", "sqlite:///data/dna_warehouse.db")
    scorer = Scorer(db_url, model_path)
    reminders = ReminderService(scorer.wh)
    docs = not _production() or os.environ.get("DNA_ENABLE_DOCS") == "1"
    app = FastAPI(title="DNA risk service", version="0.6.0",
                  description="Scores upcoming outpatient appointments for risk of non-attendance. "
                              "Synthetic data. For supportive contact only.",
                  docs_url="/docs" if docs else None, redoc_url=None, openapi_url="/openapi.json" if docs else None)
    app.state.scorer = scorer
    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.middleware("http")
    async def security_and_logging(request: Request, call_next):
        t0 = time.perf_counter()
        response = await call_next(request)
        path = request.url.path
        for k, v in SECURITY_HEADERS.items():
            response.headers.setdefault(k, v)
        if path in ("/docs", "/openapi.json"):
            response.headers["Content-Security-Policy"] = DOCS_CSP
        if path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"
        if _production():
            response.headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"
        access_log.info(json.dumps({"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "method": request.method, "path": path,
                                    "status": response.status_code,
                                    "ms": round((time.perf_counter() - t0) * 1000, 1)}))
        return response

    def api_key(x_api_key: str | None = Header(default=None)):
        expected = os.environ.get("DNA_API_KEY")
        if expected and not hmac.compare_digest((x_api_key or "").encode(), expected.encode()):
            raise HTTPException(401, "Missing or wrong X-API-Key")

    def actions_df(ids=None) -> pd.DataFrame:
        a = scorer.wh.read("app", "actions")
        return a[a["appointment_id"].isin(ids)] if ids is not None else a

    def reminders_df(ids=None) -> pd.DataFrame:
        r = scorer.wh.read("app", "reminder_log")
        return r[r["appointment_id"].isin(ids)] if ids is not None else r

    def appointment_row(appointment_id: str) -> pd.Series:
        a = scorer.appts
        m = a["appointment_id"] == appointment_id
        if not m.any():
            raise HTTPException(404, f"Appointment {appointment_id} not found")
        return a.loc[m].iloc[0]

    # ------------------------------------------------------------------ pages
    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(STATIC / "index.html")

    # ------------------------------------------------------------------ info
    @app.get("/api/health")
    def health():
        return {"status": "ok", "model_version": scorer.version, "as_of": str(scorer.as_of.date())}

    @app.get("/api/meta", dependencies=[Depends(api_key)])
    def meta():
        b = scorer.bundle
        c = scorer.clinics
        upcoming = scorer.appts.loc[scorer.appts["outcome_group"] == "booked", "appointment_datetime"].dt.normalize()
        return {
            "model_version": scorer.version, "as_of": str(scorer.as_of.date()),
            "default_date": str(scorer.next_working_day().date()),
            "upcoming_dates": sorted({str(d.date()) for d in upcoming}),
            "thresholds": {"high": b["threshold_high"], "medium": b["threshold_medium"]},
            "features": b["numeric"] + b["categorical"],
            "notify_mode": reminders.client.name,
            "sites": sorted(c["site_name"].dropna().unique().tolist()),
            "clinics": _records(c[["clinic_code", "clinic_name", "specialty_name", "site_name"]]),
            "action_types": ACTION_TYPES,
            "templates": {k: v["label"] for k, v in reminders.templates.items()},
        }

    # ------------------------------------------------------------------ 9. scoring
    @app.get("/api/clinic-list", dependencies=[Depends(api_key)])
    def clinic_list(date: Date | None = None, clinic_code: str | None = None, site_name: str | None = None,
                    band: Literal["High", "Medium", "Low"] | None = None):
        day = pd.Timestamp(date) if date else scorer.next_working_day()
        s = scorer.score_day(day)
        if clinic_code:
            s = s[s["clinic_code"] == clinic_code]
        if site_name:
            s = s[s["site_name"] == site_name]
        summary_src = s
        if band:
            s = s[s["risk_band"] == band]
        ids = s["appointment_id"].tolist()
        acts = actions_df(ids).sort_values("performed_at")
        last = acts.groupby("appointment_id").last()
        rem = reminders_df(ids).groupby("appointment_id").size()
        nhs = scorer.patients.set_index("patient_id")["nhs_number"]
        s = s.assign(
            nhs_masked=s["patient_id"].map(nhs).map(mask_nhs),
            status=s["appointment_id"].map(last["action_type"]).map(ACTION_TYPES),
            status_code=s["appointment_id"].map(last["action_type"]),
            reminders_sent=s["appointment_id"].map(rem).fillna(0).astype(int),
        )
        by_clinic = summary_src.groupby(["clinic_code", "clinic_name", "site_name"], as_index=False).agg(
            appointments=("appointment_id", "size"), high=("risk_band", lambda x: int((x == "High").sum())),
            medium=("risk_band", lambda x: int((x == "Medium").sum())), expected_dnas=("risk_score", "sum"))
        by_clinic["expected_dnas"] = by_clinic["expected_dnas"].round(1)
        return {
            "date": str(day.date()), "as_of": str(scorer.as_of.date()), "model_version": scorer.version,
            "summary": {
                "appointments": int(len(summary_src)),
                "high": int((summary_src["risk_band"] == "High").sum()),
                "medium": int((summary_src["risk_band"] == "Medium").sum()),
                "expected_dnas": round(float(summary_src["risk_score"].sum()), 1),
                "minutes_at_risk": int(round((summary_src["risk_score"] * summary_src["slot_minutes"]).sum())),
                "actioned": int(s.loc[s["risk_band"] != "Low", "status_code"].notna().sum()),
            },
            "clinics": _records(by_clinic),
            "appointments": _records(s.drop(columns=["patient_id"]).assign(patient_ref=s["patient_id"])),
        }

    @app.post("/api/score", dependencies=[Depends(api_key)])
    def score_new(appt: NewAppointmentIn):
        if appt.patient_id not in set(scorer.patients["patient_id"]):
            raise HTTPException(404, f"Unknown patient {appt.patient_id}")
        if appt.clinic_code not in set(scorer.clinics["clinic_code"]):
            raise HTTPException(404, f"Unknown clinic {appt.clinic_code}")
        t = pd.DataFrame([{**appt.model_dump(), "is_first_attendance": int(appt.is_first_attendance),
                           "appointment_datetime": pd.Timestamp(appt.appointment_datetime),
                           "booking_date": pd.Timestamp(appt.booking_date)}])
        if t["booking_date"].iloc[0] > t["appointment_datetime"].iloc[0]:
            raise HTTPException(422, "booking_date is after appointment_datetime")
        return _records(scorer.score(t))[0]

    @app.post("/api/score/batch", dependencies=[Depends(api_key)])
    def score_batch(days: int = Query(7, ge=1, le=60)):
        s = scorer.score_window(days, persist=True)
        return {"as_of": str(scorer.as_of.date()), "scored": len(s),
                "by_band": s["risk_band"].value_counts().to_dict() if len(s) else {}}

    @app.post("/api/reload", dependencies=[Depends(api_key)])
    def reload():
        scorer.reload()
        return {"as_of": str(scorer.as_of.date())}

    # ------------------------------------------------------------------ detail + actions
    @app.get("/api/appointments/{appointment_id}", dependencies=[Depends(api_key)])
    def appointment_detail(appointment_id: str):
        row = appointment_row(appointment_id)
        scored = _records(scorer.score(pd.DataFrame([row])))[0] if row["outcome_group"] == "booked" else None
        hist = scorer.appts[(scorer.appts["patient_id"] == row["patient_id"]) &
                            (scorer.appts["appointment_datetime"] < scorer.as_of)]
        hist = hist.sort_values("appointment_datetime", ascending=False).head(10)
        clin = scorer.clinics.set_index("clinic_code")["clinic_name"]
        return {
            "appointment_id": appointment_id, "score": scored,
            "history": _records(hist.assign(clinic_name=hist["clinic_code"].map(clin))[
                ["appointment_datetime", "clinic_name", "outcome_group", "consultation_medium"]]),
            "actions": _records(actions_df([appointment_id]).sort_values("performed_at")),
            "reminders": _records(reminders_df([appointment_id]).sort_values("requested_at")),
        }

    @app.post("/api/appointments/{appointment_id}/actions", dependencies=[Depends(api_key)])
    def add_action(appointment_id: str, body: ActionIn):
        row = appointment_row(appointment_id)
        if row["outcome_group"] != "booked":
            raise HTTPException(409, "Actions can only be logged against upcoming (booked) appointments")
        if body.action_type == "slot_offered":
            done = set(actions_df([appointment_id])["action_type"])
            if not done & SLOT_RELEASE_REQUIRES:
                raise HTTPException(409, "A slot can only be offered to someone else after the patient has "
                                         "cancelled or rebooked. Log the call outcome first.")
        risk = scorer.score(pd.DataFrame([row]))["risk_score"].iloc[0]
        rec = {"action_id": uuid.uuid4().hex[:16], "appointment_id": appointment_id,
               "action_type": body.action_type, "note": body.note, "performed_by": body.performed_by,
               "performed_at": pd.Timestamp.now().floor("s"), "risk_score_at_action": float(risk),
               "model_version": scorer.version}
        scorer.wh.write(pd.DataFrame([rec]), "app", "actions")
        return {**rec, "performed_at": str(rec["performed_at"]), "label": ACTION_TYPES[body.action_type]}

    # ------------------------------------------------------------------ 11. reminders
    @app.post("/api/reminders/send", dependencies=[Depends(api_key)])
    def send_reminders(body: ReminderIn):
        if body.template_key not in reminders.templates:
            raise HTTPException(422, f"Unknown template. Options: {list(reminders.templates)}")
        a = scorer.appts.set_index("appointment_id")
        missing = [i for i in body.appointment_ids if i not in a.index]
        if missing:
            raise HTTPException(404, f"Unknown appointments: {missing[:5]}")
        clin = scorer.clinics.set_index("clinic_code")
        pats = scorer.patients.set_index("patient_id")
        results = []
        for aid in body.appointment_ids:
            row = a.loc[aid]
            if row["outcome_group"] != "booked":
                results.append({"appointment_id": aid, "status": "skipped", "error": "Not an upcoming appointment"})
                continue
            appt = pd.Series({"appointment_id": aid, "appointment_datetime": row["appointment_datetime"],
                              "clinic_name": clin.loc[row["clinic_code"], "clinic_name"],
                              "site_name": clin.loc[row["clinic_code"], "site_name"]})
            patient = pats.loc[row["patient_id"]].copy()
            patient["patient_id"] = row["patient_id"]
            res = reminders.send(appt, patient, body.template_key, body.requested_by)
            if res["status"] not in ("error", "no-mobile"):
                scorer.wh.write(pd.DataFrame([{
                    "action_id": uuid.uuid4().hex[:16], "appointment_id": aid, "action_type": "reminder_sent",
                    "note": f"{body.template_key} via {res['provider']}", "performed_by": body.requested_by,
                    "performed_at": pd.Timestamp.now().floor("s"), "risk_score_at_action": None,
                    "model_version": scorer.version}]), "app", "actions")
            results.append(res)
        return {"provider": reminders.client.name, "sent": sum(r["status"] not in ("error", "no-mobile", "skipped")
                                                               for r in results), "results": results}

    @app.get("/api/reminders/log", dependencies=[Depends(api_key)])
    def reminder_log(limit: int = Query(100, le=1000)):
        r = reminders_df().sort_values("requested_at", ascending=False).head(limit)
        return _records(r)

    return app
