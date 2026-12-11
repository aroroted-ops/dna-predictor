# Outlier validation and retraining (December 2026)

The four outlier packs in `outlier_datasets/` (seed 2026; the generator is included) were run through the pipeline and model. Every answer-key item is checked automatically:

```powershell
python run_validation.py
```

Each pack loads into its own database in `data/validation/`. The run writes `reports/validation/outlier_report.md`. The same checks also run in `pytest` (`tests/test_outliers.py`).

## Results

| Pack | Before (Phase 4 code) | After |
|---|---|---|
| 01 Extreme values | 20 / 21 | 21 / 21 |
| 02 Distribution drift | 0 / 9 (no drift check) | 9 / 9 with the original-data model* |
| 03 New data faults | 0 / 49 (pipeline crashed on decile "3.5") | 49 / 49 |
| 04 Operational shocks | 0 / 6 (no incident detection) | 6 / 6 |
| **Total** | **20 / 85** | **85 / 85** |

\* The new production model was trained on pack 02's data, so that pack can no longer test drift for it. The suite marks those 9 checks as "not applicable" for that model, giving 76 pass, 0 fail and 9 not applicable. Drift is tested with the original-data model.

## What changed in the pipeline

### Fixes that stop silent errors
These cases used to crash the run or pass through wrongly. They are now caught:
- **Times:** "25:15" used to roll into the next day, and "9.30am" became 00:00. Times are now parsed properly, and invalid ones are rejected.
- **Deciles:** "3.5" used to crash the run. It is now nulled and logged.
- **NHS numbers:**
  - Spaces, hyphens and non-breaking spaces are normalised.
  - Placeholder numbers such as 0000000000 are refused (0000000000 passes modulus 11).
  - An NHS number used for two patients is flagged.
- **Dates:**
  - A timestamp on a date field ("1984-07-23T00:00:00Z") is cut to the date.
  - Placeholder dates such as 1900-01-01 and 2099-12-31 are rejected.
  - A US-format date is caught when it can't be a UK date. A date like 07/04/1984 is still read as 7 April; only a mapping per source can fix that.
- **Consistency:**
  - An outcome recorded in an extract taken before the appointment is rejected.
  - Code 0 ("future") on a past appointment is rejected.
  - Two rows with the same ID, the same extract time and different content are all rejected.
  - A cancellation date before booking, or on an attended appointment, is flagged.
- **Unmapped codes stop the run until someone maps them:** sex, `has_mobile`, consultation medium. An unrecognised `first_attendance` code rejects the row. "Not stated" ethnicity maps to Z.
- **Reminders:** an unknown channel or a non-final status is flagged. A reminder sent after the appointment no longer counts as delivered. Night-time sends raise a warning.
- **Full trace:** every fixed or flagged row is now logged in `audit.dq_rejects`, with an `action` column, so each problem record can be traced and not just counted. Older databases get the new columns automatically.

### New monitoring
- **Incident detection** (`mart.daily_incidents`, plus manual entries in `ref.known_incidents`): DNA spikes (for example snow days), days with missing outcomes (outages), provider-cancelled days (strikes), clinic closures and booking surges. Spike and outage days set `exclude_from_training`, so the model doesn't learn them as patient behaviour.
- **Drift check** (`python run_model.py drift --target-db ...`): PSI per feature, unseen categories, calibration gap, ROC AUC compared with the model's test AUC, and the fairness audit recomputed. It gives a verdict of OK, WATCH or RETRAIN.
- **Out-of-range flag on every score**, for example `lead_time_days=730` or `treatment_function_code=710 (new)`.

## Retraining: accuracy and fairness

All candidates were scored on the same held-out rows: each source's latest 15% of appointments (31,357 rows). These rows were never used for training, early stopping or thresholds. Incident days were excluded. Packs 01 and 03 are tests, not training data, and were not used.

| Model | ROC AUC | Calibration gap | DNAs reached (top 10%) | Groups calibrated | Groups with a clear recall gap |
|---|---|---|---|---|---|
| Current (original data only) | 0.665 | −0.9 pts | 23.8% | 18 / 19 | 5 |
| A. Retrained on original + new data | 0.684 | 0.0 pts | 26.8% | 19 / 19 | 6 |
| B. A + clinic DNA-rate feature | 0.688 | +0.3 pts | 27.0% | 19 / 19 | 7 |
| **C. B + monotone history (production)** | **0.688** | **+0.3 pts** | **26.8%** | **19 / 19** | **7** |
| E. C + equal-opportunity allocation | 0.688 | +0.3 pts | 19.6% at threshold | 19 / 19 | 0 |
| D. Clinic feature, no new data | 0.669 | −0.8 pts | 24.5% | 18 / 19 | 5 |

On the new site (pack 02: younger, more deprived, 21% DNA rate):

| Model | Calibration gap | ROC AUC | Groups calibrated |
|---|---|---|---|
| Current model | −11.6 pts | 0.613 | 0 of 10 |
| Production model (C) | +0.2 pts | 0.623 | 10 of 10, none with a clear recall gap |

On the original site the results are unchanged: ROC AUC 0.648 → 0.649, with 19 of 19 groups calibrated. On the pack 04 site, ROC AUC is 0.655 → 0.640, on only 1,947 test rows. That small drop is within noise, but it should be watched.

### What this means
- **Most of the gain comes from retraining on recent data from the new population.** Run D shows the new feature alone does not fix calibration at a new site.
- **The clinic's own DNA rate over the last 90 days** (`clinic_dna_rate_90d`, leak-free) is what fixes calibration at the new site: −3.5 → 0.0 points.
- **Monotone constraints** cost nothing measurable. They make risk rise steadily with a patient's past DNAs. The serial non-attender now scores 30% (it was 20%).
- **The pooled recall-ratio spread is wider after retraining.** The model now correctly sends more calls to the younger, more deprived, high-DNA site. Within each site, calibration passes for every group.
- **Equal-opportunity mode** (`--equal-opportunity`) removes every clear recall gap. The cost: on the test period, the DNAs reached at the call threshold fall from 26.5% to 19.6%. It is a governance decision for the partner trust, and it is off by default. Thresholds are set per site.
- **Call thresholds are set on the scored site's own data.** Otherwise the high-DNA site would take most of the call capacity: the main site would get 7 High calls a day instead of about 15.

## Test-data fault found
In pack 04, the 60 "booking surge" rows had been given an extract timestamp seven weeks before the appointment while also carrying outcomes. The new consistency check correctly quarantined them, so the surge never reached `clinic_daily`. The generator now stamps them after the surge day (see the comment in `make_outlier_datasets.py`). Regenerated packs 01–03 are identical to the earlier build. Pack 04 differs only in those 60 timestamps.
