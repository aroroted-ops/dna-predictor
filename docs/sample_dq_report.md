# Data quality report

Run `20261209-192742-4f055e` | status **SUCCESS** | mapping `synthetic` | rows raw 377,924 → clean 375,283 | quarantined 889 | 13s

Checks run: 37 | PASS 22 | WARN 15 | FAIL 0

| Table | Check | Dimension | Action | Rows checked | Failed | Rate | Threshold | Status | Detail |
|---|---|---|---|---:|---:|---:|---:|---|---|
| clean.clinics | clinic_code present | completeness | reject | 45 | 0 | 0.000% | 1.0% | PASS |  |
| clean.clinics | clinic_code unique (kept last) | uniqueness | fix | 45 | 0 | 0.000% | 5.0% | PASS |  |
| clean.clinics | treatment_function_code is 3 digits | validity | reject | 45 | 0 | 0.000% | 1.0% | PASS |  |
| clean.clinics | slot_minutes 1–240 (defaulted to 15) | validity | fix | 45 | 0 | 0.000% | 20.0% | PASS |  |
| clean.patients | local_patient_id present | completeness | reject | 60,120 | 0 | 0.000% | 1.0% | PASS |  |
| clean.patients | exact duplicate rows removed | uniqueness | fix | 60,120 | 120 | 0.200% | 2.0% | WARN |  |
| clean.patients | local_patient_id unique (kept last) | uniqueness | fix | 60,000 | 0 | 0.000% | 2.0% | PASS |  |
| clean.patients | nhs_number present | completeness | flag | 60,000 | 176 | 0.293% | 5.0% | WARN |  |
| clean.patients | nhs_number passes modulus 11 (nulled) | validity | fix | 60,000 | 113 | 0.188% | 1.0% | WARN |  |
| clean.patients | date_of_birth present and parseable | completeness | flag | 60,000 | 71 | 0.118% | 2.0% | WARN |  |
| clean.patients | date_of_birth plausible (nulled) | validity | fix | 60,000 | 14 | 0.023% | 1.0% | WARN |  |
| clean.patients | sex code recognised (else U) | validity | fix | 60,000 | 0 | 0.000% | 2.0% | PASS |  |
| clean.patients | postcode format valid (nulled) | validity | fix | 60,000 | 0 | 0.000% | 5.0% | PASS |  |
| clean.patients | deprivation_decile 1–10 | validity | flag | 60,000 | 572 | 0.953% | 5.0% | WARN |  |
| clean.patients | ethnic_category valid NHS code (nulled) | validity | fix | 60,000 | 0 | 0.000% | 5.0% | PASS |  |
| clean.appointments | appointment_id present | completeness | reject | 201,400 | 0 | 0.000% | 1.0% | PASS |  |
| clean.appointments | exact duplicate rows removed | uniqueness | fix | 201,400 | 800 | 0.397% | 2.0% | WARN |  |
| clean.appointments | superseded extract versions removed (kept latest) | uniqueness | fix | 200,600 | 600 | 0.299% | 5.0% | WARN |  |
| clean.appointments | appointment_date parseable | validity | reject | 200,000 | 0 | 0.000% | 1.0% | PASS |  |
| clean.appointments | booking_date parseable | validity | reject | 200,000 | 0 | 0.000% | 1.0% | PASS |  |
| clean.appointments | booking_date on or before appointment_date | consistency | reject | 200,000 | 126 | 0.063% | 1.0% | WARN |  |
| clean.appointments | attendance_status present | completeness | reject | 199,874 | 204 | 0.102% | 1.0% | WARN |  |
| clean.appointments | attendance_status valid CDS code | validity | reject | 199,670 | 40 | 0.020% | 1.0% | WARN |  |
| clean.appointments | clinic_code exists in clinics | integrity | reject | 199,630 | 98 | 0.049% | 1.0% | WARN |  |
| clean.appointments | patient exists in patients | integrity | reject | 199,532 | 105 | 0.053% | 1.0% | WARN |  |
| clean.appointments | nhs_number matches patient master | consistency | flag | 199,427 | 0 | 0.000% | 1.0% | PASS |  |
| clean.appointments | first_attendance recognised (else follow-up) | validity | fix | 199,427 | 0 | 0.000% | 2.0% | PASS |  |
| clean.appointments | consultation_medium recognised (else Unknown) | validity | fix | 199,427 | 0 | 0.000% | 5.0% | PASS |  |
| clean.appointments | cancelled appointments have a date | completeness | flag | 199,427 | 0 | 0.000% | 5.0% | PASS |  |
| clean.appointments | overall DNA rate plausible | plausibility | flag | 0 | 0 | 0.000% | 0.0% | PASS | value=0.0752, expected 0.02–0.25 |
| clean.appointments | lead time median plausible (days) | plausibility | flag | 0 | 0 | 0.000% | 0.0% | PASS | value=47.0000, expected 3–180 |
| clean.reminders | exact duplicate rows removed | uniqueness | fix | 116,359 | 232 | 0.199% | 2.0% | WARN |  |
| clean.reminders | sent_datetime parseable | validity | reject | 116,127 | 0 | 0.000% | 1.0% | PASS |  |
| clean.reminders | appointment exists | integrity | reject | 116,127 | 316 | 0.272% | 2.0% | WARN |  |
| clean.reminders | sent before appointment | consistency | flag | 115,811 | 0 | 0.000% | 1.0% | PASS |  |
| mart.dna_features | no history after prediction cutoff (leakage guard) | consistency | flag | 0 | 0 | 0.000% | 0.0% | PASS | value=0.0000, expected 0–0 |
| mart.dna_features | every split has rows | completeness | flag | 0 | 0 | 0.000% | 0.0% | PASS | value=3.0000, expected 3–3 |
