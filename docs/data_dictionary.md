# Data dictionary

All data in this project is synthetic. NHS numbers use the reserved 999 test range, and postcodes use the fake `ZZ` area.

## Source extracts (what a trust sends)

These are the pipeline's canonical names. A trust's own column names are mapped onto them in `mappings/<trust>.json`.

### patients
| Field | Required | Notes |
|---|---|---|
| local_patient_id | yes | PAS local identifier, used as the join key |
| nhs_number | preferred | Validated with the modulus 11 check; invalid values are nulled |
| date_of_birth | yes | Used for age at appointment |
| sex | yes | Mapped to M / F / U |
| postcode | preferred | Normalised to `AA9 9AA`; the district is kept |
| deprivation_decile | preferred | 1 = most deprived. IMD (England) or SIMD (Scotland). If blank, filled from the postcode lookup (`deprivation_source` = postcode) |
| ethnic_category | optional | NHS ethnic category code. **Used for fairness auditing only, never as a model input.** |
| has_mobile | optional | Whether SMS reminders are possible |
| distance_km | optional | Fallback only. When the postcode lookup and site postcodes are supplied, distance is worked out per appointment instead (see Location) |

### clinics
clinic_code, clinic_name, treatment_function_code (3-digit NHS code), specialty_name, site_code, site_name, slot_minutes

### sites (optional source)
site_code, site_name, postcode: one row per hospital site. Needed for per-appointment distance.

### Postcode lookup and travel times (reference files, set in the mapping's `geo` section)
- `postcode_lookup`: the ONS Postcode Directory CSV (columns `pcds`, `lat`, `long`, `ctry`, `imd`, `lsoa21`), or a
  slim file with `postcode`, `latitude`, `longitude`, optional `lsoa_code`, `imd_decile`. Kept on trust storage; only
  postcodes in the extract are read into memory. Deprivation deciles are worked out within each nation from the
  index rank. Postcodes with no grid reference (99.999999) count as not found.
- `travel_times` (optional): `postcode_district`, `site_code`, `drive_minutes`, `public_transport_minutes`.

### arrivals (optional source)
appointment_id, arrival_datetime (check-in), seen_datetime (called in; blank if turned away). From a check-in kiosk
or reception system. `minutes_late` = check-in minus slot start. Checks (WARN, the attendance code is kept as the
official record): code 5 but checked in over 30 minutes late; code 7 but checked in on time; code 6 with no check-in
record; seen before check-in.

### appointments
| Field | Notes |
|---|---|
| appointment_id | Unique; if an appointment appears in several extracts, the latest `extract_timestamp` wins |
| local_patient_id, nhs_number, clinic_code | Must exist in patients and clinics (otherwise quarantined) |
| appointment_date, appointment_time, booking_date | Several date formats accepted. Booking after appointment is quarantined |
| attendance_status | CDS "Attended or did not attend": 5 attended, 6 late but seen, 7 late and not seen, 3 DNA, 2 patient cancelled, 4 provider cancelled |
| first_attendance | 1 first, 2 follow-up |
| consultation_medium | Face to face / Telephone / Video |
| cancellation_date, extract_timestamp | |

### reminders (optional source)
appointment_id, sent_datetime, channel, delivery_status

## Warehouse layers

| Layer | Tables | Purpose |
|---|---|---|
| raw | patients, clinics, appointments, reminders | Exact copy of the source as text, plus `load_batch_id`, `source_file`, `loaded_at` |
| ref | attendance_codes | CDS attendance codes and whether each counts as a DNA |
| clean | patients, clinics, appointments, reminders | Typed, de-duplicated, standardised and validated |
| mart | dna_features | One row per appointment with a known outcome. This is the model training table |
| mart | clinic_daily | Clinic × day volumes, DNAs, minutes lost and estimated cost, for Power BI |
| audit | pipeline_runs, dq_results, dq_rejects | Run history, every check result, and quarantined rows with the reason |

## DNA definition
`target_dna = 1` when attendance code is **3** (did not attend) or **7** (arrived late, not seen). Cancelled appointments (2, 4) are not in the model population, but patient cancellations are counted as history.

## mart.dna_features: model inputs
Every feature is knowable at the **prediction cutoff**, which is 7 days before the appointment.

| Feature | Description |
|---|---|
| age_at_appointment, age_band | Age on the appointment date |
| sex, deprivation_decile, has_mobile | From the patient record |
| prior_late_seen, prior_turned_away | Earlier visits coded 6 (late, seen) and 7 (late, not seen) before the cutoff. Code 7 is also counted in prior_dnas, like the target |
| prior_avg_minutes_late | Mean minutes late over earlier visits with a check-in time (early = 0). Blank without the arrivals feed |
| distance_km | Straight-line km from the patient's postcode to the site of the clinic booked (per appointment). Falls back to the extract's figure when either postcode is not in the lookup |
| treatment_function_code, site_code, slot_minutes | From the clinic |
| is_first_attendance, consultation_medium, lead_time_days | From the booking |
| day_of_week (0 = Mon), hour_of_day, month | From the appointment slot |
| prior_appointments, prior_dnas, prior_patient_cancellations | The patient's history **before the cutoff** |
| prior_dna_rate | (prior_dnas + 2 × 0.075) / (prior_appointments + 2). Smoothed so that a first-ever appointment isn't 0% or 100% |
| days_since_last_appointment | Null if no previous attended or DNA appointment |

Context-only columns, which are **not** model inputs: `clinic_code`, `reminder_delivered` (an intervention that happens after the cutoff), `ethnic_category` (kept for fairness checks), `distance_source` (postcode or extract), `travel_minutes` (trust-supplied drive time, else an estimate: road distance 1.3 x straight line, 25 km/h for the first 8 km, 55 km/h after, plus 5 minutes to park), `public_transport_minutes` (trust-supplied only) and `postcode_district` (for the map page).

## Location
- `clean.patients` gains `latitude`, `longitude` (the postcode centroid, as sensitive as the postcode itself), `lsoa_code` and `deprivation_source`.
- `clean.sites` holds each site's postcode; `clean.clinics` gains `site_postcode`, `site_latitude`, `site_longitude`.
- `ref.travel_times` holds the optional trust journey times, so live scoring uses them too.
- Deprivation: a blank decile in the extract is a WARN (expected for patients new to the area); after the postcode fill, more than 5% blank is a WARN and more than 25% stops the run.
- Data quality checks: site postcode valid, every clinic site has a postcode, patient postcode found in the lookup (WARN above 5% not found), deprivation filled from postcode, clinic site located.
- Power BI `fact_area`: postcode district x site, at least 10 appointments per row, DNA counts of 1-7 blanked.

`dataset_split` is time-based (train is the earliest 70%, valid the next 15%, test the latest 15%), so the model is always tested on later data than it learned from.

## Synthetic data: geography
The generator places three sites around a fictional centre (real latitude/longitude so maps draw, but invented `ZZ`
postcodes that do not exist in the UK). Each patient's home sits at their extract `distance_km` from City General,
in a random direction, and their postcode district (ZZ1-ZZ30) matches where they live. It writes `sites_raw.csv` and
`postcode_lookup.csv` (slim format, about 0.5% of postcodes deliberately left out). The hidden DNA model uses the
distance to City General, so on synthetic data the per-appointment distance cannot add accuracy; its value is for
real trusts, where patients do travel to different sites.

## Synthetic data: built-in DNA drivers
The generator links DNA risk to the following, so the model in Phase 3 has real signal to find:
- a hidden per-patient tendency, which shows up as history (prior DNAs)
- age (16–29 highest)
- deprivation
- lead time
- specialty
- Monday/Friday and early/late slots
- telephone appointments (lower risk)
- delivered reminders (lower risk)
- distance
- December/August

The overall DNA rate is calibrated to about 7.5%.

## Cost assumption
`dna_cost_gbp` uses **£160 per missed appointment** by default. This is a placeholder. Replace it with the partner trust's own outpatient reference cost using `--cost-per-dna`.
