# DNA Predictor: engineering test and integration report

**Date:** 15 December 2026
**Code tested:** `dna-predictor` working copy (files dated 10–13 Dec 2026), Python 3.13, pinned `requirements-runtime.txt`
**Live demo checked:** https://dna.light-test.xyz (model `dna-lgbm-20261213-044145`), read-only, no API key used
**Everything uses synthetic data.**

## Verdict

The core pipeline, model and security controls are solid: every documented number reproduces, PostgreSQL produces a value-for-value identical warehouse to SQLite, and the existing 55 tests pass. Integration testing over real HTTP found **3 high and 6 medium defects**. They sit at the edges where other systems connect: empty days, a dropped database connection, PAS input formats, and repeated text messages.

I fixed 8 of them in a copy of the code and re-ran everything: all 55 original tests still pass, and the integration suite went from 10–12 failures to 3. The remaining 3 need a design decision (see "Open items"). **The patch has not been applied to your files**; it's in `_qa/fixes.patch` for you to review.

| | Before fixes | After fixes |
|---|---|---|
| Unit tests (existing) | 55 / 55 pass | 55 / 55 pass |
| Integration, PostgreSQL server | 23 pass, 11 fail | 43 pass, 3 fail |
| Integration, SQLite server | 35 pass, 12 fail | 43 pass, 3 fail |
| First request after DB connection drop | HTTP 500 | HTTP 200 |
| Single PAS score (`POST /api/score`) | 632 ms | 71 ms |

## What was tested

| Area | How | Result |
|---|---|---|
| Build from scratch | `run_pipeline.py all`, `run_model.py train`, `run_app.py score` | Pass. 176,071 feature rows, DNA rate 7.52%, 889 quarantined, as documented |
| Existing test suite | `pytest` with coverage | 55/55 pass, 80% line coverage |
| Static security | bandit, pip-audit, ruff | bandit 0 issues; pip-audit 0 known vulnerabilities; ruff 35 lint warnings (no security issues; SQL built only from allow-listed table names) |
| **PostgreSQL (Neon target)** | Full ETL, train and score on PostgreSQL 16, then compare every table with SQLite | Pass. All 13 clean/mart/ref tables identical value for value; model AUC identical (0.6497); re-runs idempotent |
| **Neon connection loss** | Killed the server's DB connections mid-run (what Neon does when compute suspends) | **Fail → fixed** (H2) |
| **PAS integration** (`POST /api/score`) | 13 contract cases: happy path, unknown patient/clinic, bad dates, time-zone offsets, past/future, wrong types | **4 cases returned 500 → fixed** (M1) |
| **GOV.UK Notify** | The real `notifications-python-client` with Notify's HTTP API faked: request shape, auth, placeholders, 6 Notify error types | Pass on shape and all errors; **2 design gaps** (H3, M3) |
| Clinic-list screen API | Contract, internal consistency, filters, edge dates, injection string | **Fails on empty days → fixed** (H1); tile bug → fixed (L1) |
| Staff actions | Slot-release rule end to end; 10 concurrent users writing | Pass on SQLite and PostgreSQL |
| Performance | 20 clinic-list requests, 5 at a time, 2-core machine | p95 3.2–4.5 s against a 2 s budget (M4, open) |
| **Power BI export** | Regenerated export; scanned every CSV for NHS numbers, postcodes, phones, patient IDs | No direct identifiers. Re-identification risk noted (M5) |
| **SQL Server** | Generated DDL parsed as T-SQL; key sizes checked | 44 statements parse; all keys within SQL Server's 900-byte limit. **Not run against a live server** (no SQL Server available here) |
| Live demo (Render) | Health, auth, headers, HTTPS, docs exposure, path probes | Pass. 401 without key, `/docs` and `/openapi.json` hidden, HSTS and CSP present, `.env` not served |
| Secrets | `.env` in `.gitignore` and `.dockerignore`; git history | Pass. Never committed |

## Findings

### High

**H1. Clinic list crashes on any day with nothing booked (fixed).**
`GET /api/clinic-list?date=2026-07-04` (a Saturday) returns HTTP 500, as does any bank holiday or date past the 28-day booking window. `Scorer.score()` returns a DataFrame with no columns when there is nothing to score, and `clinic_list` then fails with `KeyError: 'appointment_id'`. Staff picking a weekend in the date filter get a broken screen.
*Fix:* the empty result keeps its columns (`SCORE_COLUMNS` in `scoring.py`). Both dates now return an empty list.

**H2. First request after the database drops idle connections fails (fixed).**
Neon suspends idle compute and closes connections. The engine has no `pool_pre_ping`, so the next request that touches the database (the clinic list reads `app.actions`) gets `OperationalError: server closed the connection unexpectedly` and a 500. Reproduced by terminating the server's connections: request 1 failed, request 2 recovered. Under load, each dead pooled connection fails one request. **This very likely affects the Render + Neon demo** after any quiet period, which is how a funder would first open it.
*Fix:* `create_engine(..., pool_pre_ping=True, pool_recycle=300)` for every non-SQLite database. Verified: 3/3 requests succeed after the drop.

**H3. One patient can be texted several times (partly fixed).**
`POST /api/reminders/send` with the same appointment ID three times sent three texts (`sent=3, ['delivered','delivered','delivered']`). Separately, every send gets a fresh random Notify `reference`, and Notify does not de-duplicate, so a timeout retry, double click or PAS retry texts the patient again.
*Fixed:* duplicate IDs within one request are collapsed.
*Still open:* duplicates across requests. Recommended: before sending, skip if `app.reminder_log` already has a non-error send for the same appointment and template in the last 24 hours, and return `status: "already-sent"`.

### Medium

**M1. PAS input errors return 500 instead of 422 (fixed).**
`appointment_datetime: "garbage"`, `booking_date: "31/12/2026"`, and any time with an offset (`2026-07-06T09:30:00+01:00`, `...Z`) crashed the endpoint. Offsets are what many PAS and integration engines send. `2099-07-06` was accepted and scored a 114-year-old patient booked 3,809 weeks ahead (flagged in `out_of_range`, but still returned as a normal score).
*Fix:* `_parse_local()` turns bad dates into a clear 422, converts offsets to UK local time, and rejects appointments more than 730 days ahead.

**M2. Server errors are invisible in the access log (fixed).**
When an endpoint raised, the exception passed through the logging middleware, so no access-log line was written (5 tracebacks, 0 logged 500s), and some clients saw a connection reset rather than a response. Azure Log Analytics or Render's logs would show no errors.
*Fix:* the middleware catches the exception, logs it with a traceback, and returns a JSON 500 that is logged like any other request.

**M3. Notify delivery is never confirmed (open).**
A successful Notify call is logged as `created` and never updated. `GovUkNotifyClient.status()` exists but nothing calls it, and there is no delivery-receipt callback endpoint. The Power BI "reminder delivered" figures would stay empty with real Notify.
*Recommended:* add `POST /api/notify/callback` (Notify's delivery receipts, authenticated with a bearer token), or a 15-minute job that polls `status()` for rows still `created`.

**M4. Clinic list is slow under concurrent use (open).**
One request takes 0.7–0.9 s; with 5 users at once, p95 is 3.2 s after the fixes (4.5 s before). The endpoint re-scores the whole day on every request, and pandas work is CPU-bound, so one process can't run requests in parallel.
*Recommended:* serve the list from `app.upcoming_scores`, which the nightly batch already fills, and re-score only appointments booked since; run 2+ uvicorn workers in production.

**M5. Power BI appointment table can single out patients (open, governance).**
`fact_appointment.csv` has no NHS number, name, postcode or phone (verified), but each row has appointment date, hour, clinic, age band, sex group and ethnic group. On age band, ethnicity, deprivation, site and clinic alone, 3.3% of rows sit in groups of fewer than 5 appointments. With real data, anyone with the dashboard could work out a colleague's or neighbour's attendance. Fine for the synthetic demo; for a pilot, drop ethnic group and sex from the row-level table (keep them in `fact_fairness`), or apply small-number suppression as `fact_area` already does. Worth a line in the DPIA.

**M6. Single PAS score was slow and would scale with trust size (fixed).**
Scoring one booking took 632 ms, of which the model was 27 ms: the rest recomputed every patient's history across the whole 207,000-row warehouse. A real trust with several years of data would see multi-second waits at the moment of booking.
*Fix:* history is computed only for the patients and clinics being scored. 71 ms, and output was checked identical, column for column, on 7,300 appointments.

### Low

- **L1 (fixed).** The "actioned" summary tile was computed from the band-filtered rows while every other tile uses the full day, so it changed when staff filtered by band.
- **L2 (fixed).** `GET /api/reminders/log?limit=-5` was accepted (returned all but the last 5 rows). Now must be 1–1000.
- **L3 (open).** `performed_by` on staff actions is whatever the client sends, so the audit trail can be spoofed. Known and expected until single sign-on; take the user from the SSO token at pilot.
- **L4 (open).** Tests leave 45 SQLite connections unclosed (`ResourceWarning`). Call `engine.dispose()` in test teardown.
- **L5 (open).** ruff: 3 unused variables (`preview.py:60`, `outlier_suite.py:236`, `:255`), 13 `zip()` without `strict=`, 1 mutable default (`metrics.py:58`).
- **L6 (open).** Untested code: `model/compare.py` 0%, `dashboard/preview.py` 0%, `dashboard/export.py` 31%, `value/roi.py` 54%, `model/fairness.py` 67%. The ROI engine is what funders see; it deserves direct tests.
- **L7 (open).** README says calling the top 10% reaches 23% of DNAs; a fresh synthetic-only build gives 20.7% (AUC 0.6497 vs 0.648). Worth re-stating which model each figure comes from.

## Open items needing your decision

1. Cross-request reminder de-duplication window (H3): 24 hours suggested.
2. Notify delivery status: callback endpoint or polling job (M3).
3. Clinic list served from the nightly scores table (M4).
4. Row-level demographics in the Power BI export (M5): an information governance call.
5. Run the pipeline once against a real SQL Server before any trust pilot. Static checks pass, but it has never run live.

## Files

| File | What it is |
|---|---|
| `_qa/TEST_REPORT.md` | This report |
| `_qa/fixes.patch` | The 8 fixes, as a diff of `src/` (not applied). Apply with `git apply _qa/fixes.patch` after review |
| `tests/integration/test_live_api.py` | 36 black-box HTTP tests. Skipped by the normal `pytest -q`; run against any server with `DNA_IT_BASE_URL` |
| `tests/integration/test_notify_contract.py` | 12 Notify contract tests using the real client; nothing is sent |
| `_qa/logs/` | Raw output of every run in this report |

Run the integration tests:
```powershell
# local server, including tests that write (simulated reminders only)
$env:DNA_IT_BASE_URL="http://127.0.0.1:8000"; $env:DNA_IT_API_KEY="<key>"; $env:DNA_IT_ALLOW_WRITES="1"
python -m pytest tests/integration -v
# live demo, read-only
$env:DNA_IT_BASE_URL="https://dna.light-test.xyz"; $env:DNA_IT_API_KEY="<key>"; Remove-Item Env:DNA_IT_ALLOW_WRITES
python -m pytest tests/integration/test_live_api.py -v
```
The write tests refuse to send reminders unless the server reports Notify mode `simulated`.
