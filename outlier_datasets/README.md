# DNA Predictor: outlier test datasets

Four raw-extract packs for stress-testing the pipeline, the model and the dashboard. None of these
records appear in the original 200,000-appointment synthetic set:

- **Period:** 1 Jul – 30 Nov 2026 (the original ends 30 Jun 2026)
- **Patient IDs:** `PAT8000001` and up
- **Appointment IDs:** prefixed `OAP`

All data is fake, and NHS numbers are in the 999 test range.

| Pack | What it tests | Rows (appointments) | Expected result |
|---|---|---|---|
| `01_extreme_values` | Valid extremes: ages 104–110, a newborn, 688 km distances, 0- and 730-day lead times, weekend and 07:00/19:45 slots, 5- and 120-min slots, a 45/45 non-attender | 4,127 | Loads; every row gets a finite score |
| `02_distribution_drift` | 3 unseen specialties and a new site, a younger and more deprived catchment, 45% video, an SMS outage, a 21% DNA rate | 22,000 | Loads; the drift check fires and recommends retraining |
| `03_new_data_faults` | 47 kinds of fault the first dataset didn't have (see `SCENARIO.md`) | 3,033 | Run stops on FAIL; `--force` shows quarantine |
| `04_operational_shocks` | Snow day, IT outage, strike, a closed clinic, a booking surge, a reminder bug | 15,060 | Loads; each event visible in `clinic_daily` |

Each pack has:
- `patients_raw.csv`, `clinics_raw.csv`, `appointments_raw.csv`, `sms_reminders_raw.csv`: same columns as the original
- `answer_key.csv`: every planted outlier, with its ID and the behaviour you should see
- `SCENARIO.md`: what the pack tests and the pass criteria

## Running a pack

Load each pack into its **own** database so it doesn't mix with the training warehouse:

```powershell
python run_pipeline.py etl --source outlier_datasets/01_extreme_values --mapping mappings/synthetic.json --db sqlite:///data/test_01.db
python run_pipeline.py etl --source outlier_datasets/03_new_data_faults --mapping mappings/synthetic.json --db sqlite:///data/test_03.db --force
```

Then compare `audit.dq_rejects` and `audit.dq_results` with `answer_key.csv`. Anything wrong that
reaches `clean.*` unflagged is a gap in the DQ checks.

To regenerate: `python make_outlier_datasets.py --out outlier_datasets --seed 2026`
