# DNA Predictor: missed outpatient appointment risk

A demonstrator that predicts missed outpatient appointments ("did not attend", DNA), explains each prediction and checks it for fairness.

- **Phase 2, data foundation:** synthetic data, ETL, data quality checks and the warehouse schema.
- **Phase 3, prediction model:** a baseline and a LightGBM model, a fairness audit, SHAP reasons and scores written to the warehouse. See [Phase 3](#phase-3-prediction-model).
- **Phase 4, application:** a scoring API, the clinic-list screen and a reminder module (simulated now, GOV.UK Notify later). See [Phase 4](#phase-4-application).
- **Phase 5, dashboard and value case:** a Power BI kit (data, TMDL model with 60 DAX measures and 12 what-if sliders, theme, build guide) and an ROI engine with sourced assumptions. See [Phase 5](#phase-5-dashboard-and-value-case).
- **Outlier validation and retraining:** four stress-test packs, hardened data quality checks, incident detection, a drift check and a retrained model. See [Outlier validation](#outlier-validation-and-retraining) and `docs/outlier_validation.md`.
- **Location:** postcode lookup (ONS Postcode Directory), distance from each patient to the site they are booked at, travel time, deprivation filled from postcode, and a map page for Power BI. See [Location](#location-hospital-and-patient).
- **Phase 6, NHS-ready:** a hardened Docker image with the demo baked in, Azure Container Apps deployment scripts, CI, security scans and the compliance pack (DTAC, DPIA, clinical safety case, security summary). See [Phase 6](#phase-6-docker-azure-and-compliance).

## Phase 2: data foundation

Phase 2 has three parts:

1. **Synthetic data**: 200,000 NHS-shaped outpatient appointments with realistic DNA patterns and real-world data problems.
2. **ETL pipeline**: raw → clean → model-ready tables, with 37 data quality checks, quarantine and audit.
3. **Warehouse schema**: one definition that runs on SQLite (default), SQL Server or PostgreSQL. A trust's own extract drops in by writing one mapping file.

Everything is synthetic. NHS numbers use the reserved `999` test range.

---

## Quick start (about 2 minutes)

You need Python 3.10 or newer.

**Windows (PowerShell)**
```powershell
cd dna-predictor
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python run_pipeline.py all
python run_model.py train
python -m pytest -q
python run_app.py            # then open http://127.0.0.1:8000
```

**macOS / Linux**
```bash
cd dna-predictor
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python run_pipeline.py all
python run_model.py train
python -m pytest -q
python run_app.py            # then open http://127.0.0.1:8000
```

`all` generates the data into `data/raw/`, then loads it into `data/dna_warehouse.db` (SQLite) and writes a data quality report to `reports/`. The same seed (`--seed 42`) always produces the same data.

Expected output:
```
clean.appointments   199,427 rows
mart.dna_features    176,071 rows (DNA rate 7.52%)
mart.clinic_daily     23,406 rows
SUCCESS in ~15s | 889 rows quarantined
```

To look inside the database, open `data/dna_warehouse.db` with [DB Browser for SQLite](https://sqlitebrowser.org/) or DBeaver.

## Commands

| Command | What it does |
|---|---|
| `python run_pipeline.py generate --n 200000 --seed 42` | Writes the synthetic CSV extracts only |
| `python run_pipeline.py etl` | Loads `data/raw/` into the warehouse |
| `python run_pipeline.py all` | Runs both |
| `python run_pipeline.py ddl` | Writes CREATE TABLE scripts for all three databases to `sql/` |
| `--db URL` | Selects the target database (see below) |
| `--source DIR --mapping FILE` | Loads a different set of extracts, such as a trust's |
| `--cost-per-dna 160` | Sets the £ per missed appointment for the cost columns. **This is a placeholder: use the trust's figure** |
| `--force` | Loads even if a check FAILs (the failure is still logged) |

## Using SQL Server instead of SQLite

1. Install SQL Server Developer Edition and "ODBC Driver 18 for SQL Server", then run `pip install pyodbc`.
2. Create an empty database called `DNA`.
3. Run:
```powershell
python run_pipeline.py etl --db "mssql+pyodbc://@localhost/DNA?driver=ODBC+Driver+18+for+SQL+Server&trusted_connection=yes&TrustServerCertificate=yes"
```
The schemas `raw`, `ref`, `clean`, `mart` and `audit` and all tables are created automatically. If a DBA wants to review the script first, it's in `sql/schema_mssql.sql`.

For PostgreSQL, use `--db postgresql+psycopg2://user:pass@localhost:5432/dna`.

> Tested end to end on SQLite. The SQL Server and PostgreSQL scripts are generated from the same definition but haven't been run against a live server yet, so expect possible small fixes on the first run.

## How it works

```
source CSVs ──extract (mapping)──▶ raw.*  (text, as received + batch id)
                                     │  DQ checks: reject → audit.dq_rejects
                                     ▼          fix / flag → audit.dq_results
                                   clean.* (typed, de-duplicated, NHS codes)
                                     │
                                     ▼
                     mart.dna_features  (model training table)
                     mart.clinic_daily  (Power BI: DNAs, minutes, £)
```

**Data quality gate.** Each check records PASS, WARN or FAIL against a threshold. If any check FAILs, nothing is loaded into clean or mart and the run stops, unless you use `--force`. Every rejected row is kept in `audit.dq_rejects` with its original values and the reason.

**Checks include:**
- completeness (required fields)
- uniqueness (exact duplicates; superseded extract versions, where the latest wins)
- validity (NHS number modulus 11, CDS attendance codes, postcode format, date formats, deprivation decile)
- consistency (booking before appointment; NHS number matches the patient master)
- referential integrity (clinic and patient exist)
- plausibility (overall DNA rate 2–25%, median lead time)
- a leakage guard on the feature table

**No leakage.** Features use only what is known 7 days before the appointment, which is when a reminder or phone call would be triggered. A unit test proves that later appointments are never counted. The train/valid/test split is by date.

## Dropping in a real trust's data

1. Copy `mappings/trust_template.json` to `mappings/<trust>.json`.
2. For each field, set the right-hand value to the trust's column name, or `null` for optional fields they don't send.
3. Add any extra codes to `value_maps` (for example, how their PAS writes "Cancelled by hospital").
4. Run `python run_pipeline.py etl --source <their folder> --mapping mappings/<trust>.json --db <their SQL Server>`.

No code changes are needed. If a mapped column is missing, the run stops with a clear message listing the columns the file actually has. If the trust uses codes that the mapping doesn't recognise, the DQ gate stops the run and shows which check failed.

I tested this by renaming the synthetic files to SUS-style column names. The gate correctly stopped on unmapped sex codes. After the mapping was fixed (or with `--force`), the load completed.

## Phase 3: prediction model

```powershell
python run_model.py train          # about 1–2 minutes
```

This one command does the following:
1. **Trains** a logistic regression baseline, then LightGBM. LightGBM uses a small grid search with early stopping on the validation set. The time-based split from Phase 2 means the test set is the latest 15% and is only used for reporting.
2. **Measures accuracy** for a rare outcome:
   - ROC and PR AUC, Brier score and calibration
   - what calling the top 10% achieves: DNAs reached, precision and lift
3. **Audits fairness** by age band, deprivation quintile, sex and ethnic group. Each group is tested for:
   - calibration: predicted ÷ actual DNA rate within 0.8–1.25
   - equal opportunity: the share of the group's DNAs flagged, compared with all patients, within 0.8–1.25, with 95% confidence intervals

   It also runs an **ablation**: with sex, and without age or deprivation.
4. **Explains** every score with exact TreeSHAP and turns it into up to three staff-facing reasons, such as *"3 previous missed appointments (43% of past visits) + booked 10 weeks ahead"*. Age and deprivation are shown only as a neutral "patient and area profile" reason.
5. **Scores** every appointment into `mart.dna_predictions`. Each row gets:
   - a risk score
   - a High/Medium/Low band
   - a suggested action
   - the reasons
   - the actual outcome

   The command also writes `mart.fairness_metrics` and `audit.model_runs`.
6. **Saves** the model to `models/<version>/` (LightGBM text model, `model.joblib`, baseline, `metadata.json`). It writes a report with charts to `reports/model/<version>/model_report.md`.

Options:
- `--flag-share 0.15` changes the call capacity.
- `--exclude sex age_at_appointment deprivation_decile` changes which features are used. The default excludes `sex`.
- `--cost-per-dna 160` and `--intervention-effect 0.25` set the illustrative £ figure. **Both are assumptions.**
- `--no-ablation` makes the run faster.

**Results on the synthetic data:**
- Test ROC AUC 0.648 (baseline 0.647). The ceiling, using the generator's true probabilities, is 0.744.
- Calling the top 10% reaches 23% of DNAs, against 10% at random.
- Calibration error is 0.4 percentage points, and calibration passes for all 19 groups.
- 4 groups have a clear equal-opportunity gap, explained in the report.

See `docs/model_card.md`. These figures describe synthetic data only.

## Phase 4: application

```powershell
python run_app.py                 # clinic list at http://127.0.0.1:8000, API docs at /docs
python run_app.py score --days 7  # nightly batch: score the next 7 days into app.upcoming_scores
```

### Upcoming appointments
The synthetic extract now includes **4 weeks of booked future appointments** (1–28 July 2026) with no outcome yet. The ETL marks a blank outcome on an appointment that is still in the future at extract time as **booked**, using CDS code 0 ("appointment occurs in the future"). Booked appointments are never used for training. A test proves the training features are identical with or without them.

"Today" is the date of the latest extract. For the demo that is **Wednesday 1 July 2026**, so the default list is Thursday 2 July. With a real daily trust feed, it is simply today. You can override it with `DNA_TODAY=YYYY-MM-DD`.

### 9. Scoring API (FastAPI)
| Endpoint | What it does |
|---|---|
| `GET /api/clinic-list?date=&site_name=&clinic_code=&band=` | Scores every booked appointment for that day. Returns the summary, each clinic's expected missed appointments, and each appointment's score, band, reasons, suggested action and latest status |
| `POST /api/score` | Scores a booking that isn't in the warehouse yet, for example called by the PAS at the moment of booking |
| `POST /api/score/batch?days=7` | Nightly batch into `app.upcoming_scores` (also `run_app.py score`) |
| `GET /api/appointments/{id}` | Score, recent history, actions and reminders for one appointment |
| `POST /api/appointments/{id}/actions` | Logs a call outcome or note to `app.actions` |
| `POST /api/reminders/send` | Sends reminders through the reminder module and logs them to `app.reminder_log` |
| `GET /api/meta`, `/api/health`, `POST /api/reload` | Configuration and status, and reloading after an ETL run |

The API builds features with **the same function used in training** (`features.assemble_features`), so training and live scoring can't drift apart. If `DNA_API_KEY` is set, every call needs an `X-API-Key` header. A real deployment would sit behind the trust's single sign-on and HTTPS.

### 10. Clinic-list screen
Open `http://127.0.0.1:8000`. Screenshots are in `docs/screenshots/`.
- **Filters:** date (the next working day by default), site, clinic, risk band and patient search.
- **Summary tiles:** appointments, High (to phone), Medium (to remind), expected missed appointments and clinic minutes at risk, and how many High/Medium appointments have been actioned.
- **Each row:** time, patient reference with a masked NHS number and age band, visit type, risk band (shown as an icon and word as well as colour) with the % chance, up to three reasons, suggested action and status.
- **Actions:**
  - **Log call** outcome: confirmed, no answer, switched to phone/video, rebooked or cancelled
  - **Remind**: sends an extra reminder
  - **Offer slot**: offers the slot to the waiting list. It only becomes available once the patient has cancelled or rebooked, and the API enforces this too
  - **Details**: shows history, actions and the exact reminder text
- **Bulk action:** "Send extra reminder to N Medium-risk patients".

### 11. Reminder module
- **Simulated by default.** Nothing leaves the machine. Statuses mirror Notify's (`delivered`, `temporary-failure`, `permanent-failure`). Phone numbers are generated in Ofcom's drama range (07700 900xxx), so they can never reach a real person.
- **Switching to GOV.UK Notify:**
  1. Run `pip install notifications-python-client`.
  2. Create the two templates in `config/notify_templates.json` in Notify and paste in their template IDs.
  3. Set `DNA_NOTIFY_MODE=notify` and `DNA_NOTIFY_API_KEY=<key>`.

  Start with a **test** key, which marks everything delivered and sends nothing. Use a **team and guest list** key for a pilot, and a live key only after information governance sign-off.
- **Message wording never mentions risk or prediction.** A test checks this. The rebooking number comes from `DNA_REBOOK_PHONE`.
- **Before using real data:** contact details must come from the trust's PAS, and SMS opt-outs must be respected.

## Phase 5: dashboard and value case

```powershell
python run_app.py score --days 14      # upcoming appointments for the operations page
python run_dashboard.py all            # value case + Power BI export + TMDL + previews
python run_dashboard.py tmdl --data-folder "C:\DNA\powerbi\data\"
```

**12. Power BI dashboard (`powerbi/`).** `BUILD_GUIDE.md` covers loading `model.tmdl` in Power BI Desktop's TMDL view and building the six pages:
1. Value case (what-if sliders)
2. Model: predicted vs actual
3. Operations
4. Clinics and incidents
5. Fairness
6. Scenarios

`preview_value.png` and `preview_model.png` show the two headline pages, drawn from the same numbers. The export is pseudonymised: rows are keyed by appointment ID, with no NHS number, name, contact details or postcode. On the operations page, the staff actions are simulated until a pilot runs, and are flagged as such.

**13. Return on investment (`src/dna/value/roi.py`, `config/value_assumptions.csv`).**

How it's measured:
- Value is calculated only on held-out predictions (17 March to 30 June 2026).
- Recommended policy: every High- and Medium-risk patient gets an extra text, and High-risk patients are phoned only where the call pays for itself on top of the text.
- Outputs go to `reports/value/` and `roi_scenarios` in Power BI. The DAX measures reproduce the Python numbers exactly; this was checked at the default settings.

Results for a typical trust (52,700 missed appointments a year):

| | Missed appointments prevented a year | Net benefit a year | Return on running cost | Payback | 3-year NPV |
|---|---|---|---|---|---|
| Central case | 2,758 | £161k | 138% | 2.2 months | £422k |
| Conservative case | – | £30k | – | – | £38k |

Every single assumption at its conservative value still leaves a positive NPV. Break-even pricing is about £250 per 1,000 appointments a year. The written value case for funders is a separate shared doc, "DNA Predictor: value case and return on investment".

## Outlier validation and retraining

```powershell
python run_validation.py                                   # all 4 packs, checks every answer-key row
python run_model.py drift --target-db sqlite:///data/validation/02_distribution_drift.db
```

To reproduce the production model, which is trained on the original data plus the new-site and shock-period packs:
```powershell
python run_pipeline.py etl --source outlier_datasets/02_distribution_drift --db sqlite:///data/packs/02.db --force
python run_pipeline.py etl --source outlier_datasets/04_operational_shocks --db sqlite:///data/packs/04.db --force
python run_model.py compare --model models/<original-data model> --extra-db sqlite:///data/packs/02.db --extra-db sqlite:///data/packs/04.db
python run_model.py train --extra-db sqlite:///data/packs/02.db --extra-db sqlite:///data/packs/04.db
```

Validation results:
- Before the fixes, 20 of 85 checks passed. Now all 85 pass with the original-data model.
- The new model reaches 0.688 ROC AUC against 0.665 on the same held-out rows.
- At the new site, calibration is now off by 0.2 points, against 11.6 before.

Options:
- `--equal-opportunity`: per-group call thresholds. This is a governance choice, and it reaches fewer DNAs.
- `--no-monotone`: drops the history monotonicity constraints.

Full details are in `docs/outlier_validation.md`.

## Location: hospital and patient

The pipeline places each patient and each hospital site from their postcodes, then works out the distance **per
appointment** to the site actually booked. A patient seen at two hospitals gets two distances.

```powershell
python run_pipeline.py all     # synthetic: writes sites_raw.csv and postcode_lookup.csv alongside the extracts
```

What a trust supplies (set in the mapping's `geo` section and `sources.sites`; see `mappings/trust_template.json`):

| Input | Required? | Notes |
|---|---|---|
| ONS Postcode Directory CSV | For per-appointment distance | Free from the ONS Open Geography Portal. Kept on trust storage; nothing is sent to an online service. Only the extract's postcodes are read into memory, in 500,000-row chunks |
| Sites file (site code, name, postcode) | For per-appointment distance | One row per hospital site |
| Travel times (postcode district x site: drive and public transport minutes) | Optional | For example from the DfT journey time statistics or the trust's own routing tool. Without it, drive time is estimated |

What it produces:
- `distance_km` per appointment (straight line, postcode centroid to site), with `distance_source` = postcode or
  extract. If either postcode is missing from the lookup, the extract's own distance figure is used.
- `travel_minutes`: the trust's drive time, else an estimate (road distance 1.3 x straight line, 25 km/h for the
  first 8 km, 55 km/h after, 5 minutes to park). `public_transport_minutes` only when the trust supplies it.
- Deprivation decile filled from the postcode when the extract leaves it blank (worked out within each nation from
  the IMD, WIMD, SIMD or NIMDM rank).
- Staff reasons name the site: "lives 22 km from Northside Community Hospital (about 47 min by car)". The details
  panel on the clinic list shows distance and travel time to the booked site.
- Power BI page 7, "Where patients travel from": a map of DNA rate by postcode district and site, and DNA rate by
  distance band (`powerbi/preview_location.png`). Rows with under 10 appointments are left out and DNA counts of 1-7
  are blanked.
- Data quality checks for site postcodes and lookup coverage (WARN when more than 5% of patient postcodes are not found).

On the synthetic data, 99.6% of appointments get a postcode-based distance. Accuracy is unchanged (ROC AUC 0.682 on
the same held-out rows, before and after), because the generator's hidden DNA model only uses distance to the main
site. (The production model has since been replaced; see the next section.)

## Late arrivals and first-time patients

Two extra training datasets live in `data/late_patients` (2,500 patients who often arrive late, with check-in times)
and `data/first_time_patients` (6,000 patients on their first visit). To rebuild the production model:

```powershell
python run_pipeline.py etl --source data/late_patients --db sqlite:///data/packs/late_patients.db
python run_pipeline.py etl --source data/first_time_patients --db sqlite:///data/packs/first_time_patients.db
python run_pipeline.py etl --source outlier_datasets/02_distribution_drift --db sqlite:///data/packs/02.db --force
python run_pipeline.py etl --source outlier_datasets/04_operational_shocks --db sqlite:///data/packs/04.db --force
python run_model.py train --extra-db sqlite:///data/packs/02.db --extra-db sqlite:///data/packs/04.db `
    --extra-db sqlite:///data/packs/late_patients.db --extra-db sqlite:///data/packs/first_time_patients.db
```

What changed:
- **Code 7 ("arrived late, could not be seen") counts as a missed appointment**, in the target and in
  `prior_dnas`, as NHS England's activity return does. Code 6 (late but seen) does not.
- **New optional source `arrivals`** (check-in and called-in times). It gives `minutes_late` and four checks that the
  code matches the clock; on the late-arrival data they caught all 30 planted contradictions (12 + 8 + 10).
- **New features:** `prior_late_seen`, `prior_turned_away`, `prior_avg_minutes_late`. They come from attendance
  codes, so they work for any trust; minutes late needs the arrivals feed.
- **Reasons and action:** "turned away for arriving late twice"; patients turned away before are advised to arrive
  15 minutes early, with travel and parking information. First visits say "first appointment – no attendance history".
- **History floor:** missed at least half of 4+ past appointments = always High.
- **Blank deprivation** is a warning, not a stop, unless more than 25% of patients are blank after the postcode fill.
- **First-time dataset fix:** 151 cancelled bookings had a cancellation date before the booking date (a generator
  bug, caught by the data quality gate). `make_first_time_patients.py` is fixed and `appointments_raw.csv`
  regenerated; nothing else in the dataset changed.

Results on the same held-out rows: late-arrival patients ROC AUC 0.641 to 0.683 and DNAs reached by calling the top
10% from 24% to 32%; first-time patients 0.635 to 0.640 (best possible 0.77, limited by the missing referral pathway);
main data unchanged at 0.649. Production model: `dna-lgbm-20261215-031637`. Details in `docs/model_card.md`.

## Project layout

```
run_pipeline.py              CLI
src/dna/generate_synthetic.py synthetic PAS extracts
src/dna/extract.py           mapping-driven file reader
src/dna/transform.py         raw → clean + DQ checks
src/dna/dq.py                DQ framework, quarantine, report
src/dna/features.py          clean → mart (features, clinic_daily)
src/dna/schema.py            single schema definition → SQLite / SQL Server / PostgreSQL DDL
src/dna/db.py                database layer
src/dna/pipeline.py          orchestration + audit
run_model.py                 Phase 3 CLI
src/dna/model/data.py        load features, feature lists, audit groupings
src/dna/model/train.py       baseline + LightGBM training, capacity threshold
src/dna/model/metrics.py     AUC, PR AUC, calibration, capacity curve
src/dna/model/fairness.py    per-group audit with confidence intervals
src/dna/model/explain.py     TreeSHAP → plain-English reasons
src/dna/model/report.py      charts + markdown tables
src/dna/model/run.py         Phase 3 orchestration
run_app.py                   Phase 4 CLI (serve / nightly score)
src/dna/scoring.py           live scorer for upcoming appointments
src/dna/api/app.py           FastAPI endpoints
src/dna/api/static/index.html clinic-list screen (no build step)
src/dna/reminders.py         reminder module: simulated + GOV.UK Notify clients
config/notify_templates.json reminder templates (Notify ((placeholder)) syntax)
mappings/                    synthetic.json, trust_template.json
sql/                         generated DDL scripts
docs/data_dictionary.md      every table and feature explained
docs/model_card.md           model card (intended use, performance, fairness, limits)
tests/test_pipeline.py       Phase 2 tests
tests/test_model.py          Phase 3 tests (SHAP additivity, no ethnicity/sex in features, fairness maths, outputs)
tests/test_api.py            Phase 4 tests (endpoints, slot-release rule, reminder wording, API key, booked handling)
tests/test_value_dashboard.py  Phase 5 tests (ROI maths, every DAX reference resolves, TMDL structure)
tests/test_outliers.py       outlier packs 01/03/04 must all pass; parser and incident-detector tests
run_validation.py            outlier suite CLI
src/dna/validation/          answer-key checks for every planted outlier
src/dna/incidents.py         snow days, outages, strikes, closures, surges -> mart.daily_incidents
src/dna/model/drift.py       PSI, unseen categories, calibration, fairness -> OK / WATCH / RETRAIN
src/dna/model/compare.py     current model vs retrained candidates on one held-out set
outlier_datasets/            the 4 packs, their answer keys and the generator (seed 2026)
docs/outlier_validation.md   results of the outlier run and retraining
run_dashboard.py             Phase 5 CLI (value, export, tmdl, preview)
src/dna/value/roi.py         value and ROI engine
src/dna/dashboard/           Power BI export, TMDL generator, previews
config/value_assumptions.csv every value assumption with its source
powerbi/                     Power BI kit: data, model.tmdl, measures, theme, build guide, previews
Dockerfile, .dockerignore    3-stage image: dependencies, demo build, hardened runtime
docker-compose.yml           local run with read-only filesystem and dropped capabilities
requirements-runtime.txt     pinned runtime dependencies for the image
build-certs/                 optional proxy CA for builds behind TLS inspection
deploy/azure/                deploy.sh / deploy.ps1 / teardown.* for Azure Container Apps
.github/workflows/ci.yml     tests, scans, image build and smoke test
docs/security/               scan summary, bandit report, image package list
src/dna/geo.py               postcode lookup (ONSPD or slim), per-appointment distance, travel time
tests/test_geo.py            location tests (ONSPD deciles per nation, distance per site, fallback, suppression)
tests/test_lateness_first_visit.py  late-arrival features, check-in checks, first-visit reasons
data/late_patients/, data/first_time_patients/  extra training datasets with their generators and answer keys
tests/test_security.py       Phase 6 tests (production mode, headers, key check, docs off, log content)
src/dna/api/static/app.js, app.css  screen script and styles (no inline script, for a strict CSP)
```

## Phase 6: Docker, Azure and compliance

### Run it in Docker

```bash
docker build -t dna-predictor .                 # ~3 min: generates the synthetic data, runs the ETL, trains, scores
docker run --rm -p 8000:8000 -e DNA_API_KEY=$(openssl rand -hex 24) dna-predictor
# or: DNA_API_KEY=$(openssl rand -hex 24) docker compose up --build   (read-only, all capabilities dropped, data volume)
```
Open http://127.0.0.1:8000 and paste the key when the screen asks. In PowerShell 7:
`$env:DNA_API_KEY = [Convert]::ToHexString([Security.Cryptography.RandomNumberGenerator]::GetBytes(24))`, then
`docker run --rm -p 8000:8000 -e DNA_API_KEY=$env:DNA_API_KEY dna-predictor`.

The image builds its own demo: 200,000 synthetic appointments, the ETL, a model trained on that data alone
(`--no-ablation`; test ROC AUC about 0.65, like the original-data model, not the pooled production model in the model
card), and the nightly scores. Build args: `DEMO_APPOINTMENTS`, `DEMO_SEED`. Behind a TLS-inspecting proxy, put the proxy's
CA certificate in `build-certs/` (used only in a throwaway build stage).

What the container does differently from `python run_app.py`:

| Setting | Container default | Effect |
|---|---|---|
| `DNA_ENV=production` | on | refuses to start without `DNA_API_KEY` (24+ characters), hides `/docs`, sends HSTS |
| `DNA_ENABLE_DOCS=1` | off | turn the interactive API docs back on |
| user | uid 10001 | non-root; setuid bits stripped; works with a read-only root filesystem |
| `/app/data` | writable | the only place the app writes (staff actions, reminder log) |

Security headers, constant-time key checks and an access log without patient data are always on
(`tests/test_security.py`).

### Deploy the demo to Azure (UK South)

You need the Azure CLI and `az login`; Docker is not needed locally, because Azure Container Registry builds the image.

```bash
./deploy/azure/deploy.sh                         # bash / Cloud Shell
ALLOWED_IP=203.0.113.10 ./deploy/azure/deploy.sh # only your IP can reach it
./deploy/azure/teardown.sh                       # delete everything
```
```powershell
.\deploy\azure\deploy.ps1                         # Windows PowerShell
.\deploy\azure\deploy.ps1 -AllowedIp 203.0.113.10
.\deploy\azure\teardown.ps1
```
It creates one resource group with a container registry (admin user off), a managed identity that can only pull
from it, a Log Analytics workspace (30 days), and a Container Apps environment and app. The app is HTTPS only, has 1
replica, scales to zero, and holds its API key as a secret. It prints the URL and key at the end. Rough cost while
idle: about £4 a month for the registry. **The scripts have not been run against a live subscription from this
workspace**: every `az` flag was checked against Azure CLI 2.94.1, but run it once yourself and keep the output.
Staff actions are stored in SQLite inside the container, so they reset when the app restarts or scales to zero.
That is fine for a demo; the pilot uses the trust's SQL Server.

### Security checks

`docs/security/scan_summary.md`: bandit 0 open findings, pip-audit 0 known vulnerabilities across all 34 Python
packages in the image, and a container hardening check. `.github/workflows/ci.yml` runs tests, bandit, pip-audit,
an image build, a smoke test and a trivy image scan on every push.

### Compliance pack

The draft compliance pack is a Claude doc, "DNA Predictor: NHS compliance pack (draft)", with five tabs: Overview
(regulatory position and the 12 actions before real data), DTAC answers (refreshed version 2 form), DPIA, Clinical
safety case (DCB0129 outline with an 11-hazard log), and Security summary. A Clinical Safety Officer, the trust's
DPO and the trust's SIRO must review it before any use with real data.
