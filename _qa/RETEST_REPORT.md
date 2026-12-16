# DNA Predictor: re-test report

**Date:** 15 December 2026 (second run, 03:41)
**Code tested:** working copy with uncommitted changes since commit `6e5d7af`: the lateness and first-visit work (10 source files, 2 mappings, `tests/test_lateness_first_visit.py`), plus the `late_patients` and `first_time_patients` datasets
**Compared with:** the first run earlier today (`_qa/TEST_REPORT.md`)
**Live demo:** https://dna.light-test.xyz, read-only, still on model `dna-lgbm-20261213-044145` (new code not deployed yet)

## Verdict

The new lateness and first-visit work is **good and ready to ship**. It loads both new datasets cleanly, catches every planted data contradiction, matches the answer keys, migrates an existing database without losing staff actions, and reproduces the results in the project docs.

Re-testing found **2 new issues** (one medium, one low) and confirmed that **none of this morning's fixes has been applied yet**: the same high-priority bugs are still in the code. `_qa/fixes-v2.patch` brings this morning's 8 fixes forward onto the new code (they apply cleanly) and adds the 2 new ones.

| | New code as it is | New code + fixes-v2.patch |
|---|---|---|
| Unit tests | 60 / 60 pass | 60 / 60 pass |
| Integration, PostgreSQL | 33 pass, 14 fail | 43 pass, 3 fail |
| Integration, SQLite | 34 pass, 13 fail | 44 pass, 3 fail |
| Same model from SQLite and PostgreSQL | No (AUC 0.6486 vs 0.6475) | Yes (0.6486 both) |
| First request after a dropped DB connection | HTTP 500 | HTTP 200 |

The 3 remaining failures are the open design items from this morning: retries can text twice, Notify delivery is never confirmed, and the clinic list is slow under concurrent use.

## The new work: what was checked

| Check | Result |
|---|---|
| Fresh build with the new code | Pass. Same counts as before (176,071 feature rows, 7.52% DNA rate, 889 quarantined) |
| `prior_avg_minutes_late` with no arrivals feed | Correctly left out of training ("no data in training") rather than given an empty column |
| Late-patient dataset ETL | Pass. 10,474 check-ins loaded; 12,642 feature rows; DNA rate 10.20%, as documented |
| Planted contradictions | All caught at exactly the documented counts: 12 code-5-but-45-min-late, 8 code-7-but-early, 10 code-6-with-no-check-in (all WARN, code kept) |
| Code 6 / code 7 targets | Code 6 is always target 0, code 7 always 1 (528 rows), matching the 15 December decision |
| `prior_turned_away` vs answer key | Equal on 99.3% of rows. The other 93 are turn-aways within the 7-day prediction cutoff, so the leak guard is working |
| `minutes_late` vs answer key | Every late arrival matches exactly. The key records early arrivals as 0; the pipeline keeps the negative minutes and clips them only when averaging. Consistent by design |
| First-time-patient dataset ETL | Pass with no arrivals file (optional source). 6,000 feature rows, DNA rate 8.95% |
| Pooled production training | Pass. All three lateness features used |
| Held-out late-arrival rows (1,895) | AUC **0.675** (doc: 0.683, which also pools the outlier packs); top-10% reach 32.4% (doc: 31.9%); predicted 11.4% vs actual 11.2% |
| Calibration by times turned away | Never 8.2% vs 8.4% actual; once 27.8% vs 24.7%; twice or more 45.2% vs 45.2% |
| Held-out first-time rows (899) | AUC **0.640** (doc: 0.640); reach 20.3% (doc: 19.0%); predicted 8.6% vs actual 8.8% |
| **Schema migration on an existing PostgreSQL warehouse** (the Neon case) | Pass. The new ETL added all 6 new columns to the old tables; all 80 logged staff actions kept |
| New code with an old model | Pass. Scores normally; only the history floor moves a handful of patients up a band. Safe to deploy the code before retraining |
| Speed | The new history features add about 9% to scoring time (single score 549 → 599 ms before the speed fix) |
| Static checks | bandit 0 issues; no new lint problems in the changed files |
| Live demo (read-only) | Pass: health, 401 without a key, docs hidden, HSTS and CSP present |

## New findings

**N1 (medium). Model training is not reproducible across databases (fixed in patch).**
The feature tables in SQLite and PostgreSQL are identical value for value, yet the two trained models differed (AUC 0.6486 vs 0.6475). The cause: `Warehouse.read()` is `SELECT *` with no `ORDER BY`. After the ETL re-ran into existing PostgreSQL tables, rows came back in a different order, and LightGBM's result depends on row order. This morning they matched only because both tables had just been created. In practice, retraining from Neon could give a slightly different model from the one you validated, and you couldn't reproduce a deployed model exactly for an audit or the clinical safety case.
*Fix:* `model/data.py` sorts by source and appointment ID after loading. Verified: both databases now give AUC 0.6486, PR-AUC 0.1324, identical down to the last digit.

**N2 (low). The history floor isn't visible to the screen or calling systems (fixed in patch).**
The floor correctly raises a patient who missed at least half of 4 or more visits to High. But `score_features` sets a `history_floor` flag that `Scorer.score()` then drops, so the API shows "High, 11.3%" while the High threshold is 12.5%, with nothing saying why. A PAS or integration engine applying its own threshold would disagree with the screen.
*Fix:* `history_floor` (0/1) is now returned with every score. My integration test was updated to understand the rule.

**N3 (low, tuning). The floor's trigger is loose for its purpose.**
The floor is meant for extreme histories that trees can't extrapolate to (such as 42 missed out of 43). In practice, 142 of the 156 patients it raised had exactly 2 missed out of 4. Their true risk (from the generator) is 11.4%, the same as other patients just under the line and below the 16.5% average of model-High patients. It's harmless (0.09% of appointments, so call capacity barely changes), but it spends some calls on medium-risk patients. Consider requiring 6 or more past appointments, or applying the floor only when the model score is far below the history rate.

**N4 (low, demo). Render cold start.**
The first request after idle got no response for about 25 seconds; later ones took 0.2–0.5 s. That suggests the instance sleeps when idle (Render's free instance type does this). A funder opening the link cold waits, and combined with the Neon connection bug (H2 below) the first click could then also fail. A paid instance, or a scheduled ping before demos, avoids it.

## Status of this morning's findings

None of the fixes from the first run is in the code yet. All 8 apply cleanly onto the new code and are included in `fixes-v2.patch`.

| ID | Finding | In current code | In fixes-v2.patch |
|---|---|---|---|
| H1 | Clinic list crashes on days with nothing booked | Still fails | Fixed (column list now includes the new fields) |
| H2 | First request after Neon drops connections fails | Still fails | Fixed |
| H3 | Duplicate IDs in one request text a patient several times | Still fails | Fixed |
| H3b | Retries across requests text again | Open | Open (needs a 24-hour check against `app.reminder_log`) |
| M1 | Bad dates and time-zone offsets from a PAS give 500 | Still fails | Fixed |
| M2 | Server errors missing from the access log | Still fails | Fixed |
| M3 | Notify delivery status never updated | Open | Open |
| M4 | Clinic list slow with several users (p95 4.6–4.9 s against a 2 s budget) | Open | Open (serve from the nightly scores) |
| M5 | Row-level demographics in the Power BI export | Open | Open (governance decision) |
| M6 | Single PAS score slow | 599 ms | Fixed (history filtered to the patients and clinics being scored) |
| L1 | "Actioned" tile changes with the band filter | Still fails | Fixed |
| L2 | Negative reminder-log limit accepted | Still fails | Fixed |

## What to do next

1. Review and apply `_qa/fixes-v2.patch` (`git apply _qa/fixes-v2.patch`). It supersedes `fixes.patch`; use one or the other, not both.
2. Retrain the production model after applying it, so its training is reproducible.
3. Commit, then deploy to Render. The new code works with the old model, so the order isn't critical, but H1 and H2 are what a funder would hit first.
4. Decide on the open items: cross-request reminder de-duplication, Notify delivery receipts, a faster clinic list, and the Power BI demographics.

## Files

| File | What it is |
|---|---|
| `_qa/RETEST_REPORT.md` | This report |
| `_qa/fixes-v2.patch` | All 10 fixes against the current code (not applied) |
| `tests/integration/test_live_api.py` | Updated: understands the history floor and checks `history_floor` is returned |
| `_qa/logs2/` | Raw output of every run in this report |
