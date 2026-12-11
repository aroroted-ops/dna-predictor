# Outlier validation: model `dna-lgbm-20261209-215904`

**76 pass, 0 fail, 9 not applicable (of 85 answer-key checks).**

| Pack | Pass | Fail | N/A |
|---|---:|---:|---:|
| 01_extreme_values | 21 | 0 | 0 |
| 02_distribution_drift | 0 | 0 | 9 |
| 03_new_data_faults | 49 | 0 | 0 |
| 04_operational_shocks | 6 | 0 | 0 |

| Pack | Record | Outlier | Result | Evidence |
|---|---|---|---|---|
| 01 | `PAT8001201` | very_old | PASS | 1 appointments scored, risk 0.036–0.036 |
| 01 | `PAT8001202` | very_old | PASS | 1 appointments scored, risk 0.036–0.036 |
| 01 | `PAT8001203` | very_old | PASS | 1 appointments scored, risk 0.040–0.040 |
| 01 | `PAT8001204` | newborn | PASS | 1 appointments scored, risk 0.086–0.086 |
| 01 | `PAT8001205` | extreme_distance | PASS | 1 appointments scored, risk 0.041–0.041 |
| 01 | `PAT8001206` | extreme_distance | PASS | 1 appointments scored, risk 0.058–0.058 |
| 01 | `PAT8001207` | zero_distance | PASS | 1 appointments scored, risk 0.061–0.061 |
| 01 | `PAT8001209` | serial_non_attender | PASS | last appt band High, risk 0.30, prior rate 0.94, reasons: 42 previous missed appointments (98% of past visits) + Dermatology clinic + follow-up (face to face) |
| 01 | `PAT8001210` | hyper_frequent_attender | PASS | last appt band Low, risk 0.037, prior appts 54 |
| 01 | `OAP00004116` | same_day_booking | PASS | risk 0.066; out-of-range flag: lead_time_days=0 |
| 01 | `OAP00004117` | same_day_booking | PASS | risk 0.115; out-of-range flag: lead_time_days=0 |
| 01 | `OAP00004118` | very_long_lead | PASS | risk 0.086; out-of-range flag: lead_time_days=540 |
| 01 | `OAP00004119` | very_long_lead | PASS | risk 0.114; out-of-range flag: lead_time_days=730 |
| 01 | `OAP00004120` | weekend | PASS | risk 0.098; out-of-range flag: day_of_week=5 |
| 01 | `OAP00004121` | weekend | PASS | risk 0.172; out-of-range flag: day_of_week=6 |
| 01 | `OAP00004122` | out_of_hours | PASS | risk 0.076; out-of-range flag: hour_of_day=7 |
| 01 | `OAP00004123` | out_of_hours | PASS | risk 0.044; out-of-range flag: hour_of_day=19 |
| 01 | `OAP00004124` | bank_holiday | PASS | risk 0.087; out-of-range flag: nan |
| 01 | `OAP00004125` | midnight | PASS | risk 0.075; out-of-range flag: hour_of_day=0; flagged as likely default time |
| 01 | `OAP00004126` | extreme_slot_length | PASS | slot_minutes 5; clinic_daily row present: True |
| 01 | `OAP00004127` | extreme_slot_length | PASS | slot_minutes 120; clinic_daily row present: True |
| 02 | `MHAD01` | unseen_category | N/A | model was trained on this pack, so it is no longer unseen data; test drift with a model trained without it |
| 02 | `MHAD02` | unseen_category | N/A | model was trained on this pack, so it is no longer unseen data; test drift with a model trained without it |
| 02 | `PHYS01` | unseen_category | N/A | model was trained on this pack, so it is no longer unseen data; test drift with a model trained without it |
| 02 | `PHYS02` | unseen_category | N/A | model was trained on this pack, so it is no longer unseen data; test drift with a model trained without it |
| 02 | `DIAB01` | unseen_category | N/A | model was trained on this pack, so it is no longer unseen data; test drift with a model trained without it |
| 02 | `ALL` | dna_rate_shift | N/A | model was trained on this pack, so it is no longer unseen data; test drift with a model trained without it |
| 02 | `ALL` | medium_shift | N/A | model was trained on this pack, so it is no longer unseen data; test drift with a model trained without it |
| 02 | `ALL` | reminder_coverage_drop | N/A | model was trained on this pack, so it is no longer unseen data; test drift with a model trained without it |
| 02 | `ALL` | case_mix_shift | N/A | model was trained on this pack, so it is no longer unseen data; test drift with a model trained without it |
| 03 | `PAT8000001` | nhs_spaces | PASS | nhs_number = '9992416297' |
| 03 | `PAT8000002` | nhs_hyphens | PASS | nhs_number = '9998286093' |
| 03 | `PAT8000003` | excel_scientific_notation | PASS | nhs_number = nan |
| 03 | `PAT8000004` | nhs_all_zeros | PASS | nhs_number = nan |
| 03 | `PAT8000005` | nhs_9_digits | PASS | nhs_number = nan |
| 03 | `PAT8000006` | us_date_format | PASS | date_of_birth = nan |
| 03 | `PAT8000007` | sentinel_dob | PASS | date_of_birth = nan |
| 03 | `PAT8000008` | iso_with_timezone | PASS | date_of_birth = '1984-07-23 00:00:00' |
| 03 | `PAT8000009` | decile_out_of_range | PASS | logged in audit: ['deprivation_decile is a whole number 1–10 (nulled)'] |
| 03 | `PAT8000010` | decile_out_of_range | PASS | logged in audit: ['deprivation_decile is a whole number 1–10 (nulled)'] |
| 03 | `PAT8000011` | decile_non_integer | PASS | logged in audit: ['deprivation_decile is a whole number 1–10 (nulled)'] |
| 03 | `PAT8000012` | negative_distance | PASS | distance_km = np.float64(nan) |
| 03 | `PAT8000013` | comma_decimal | PASS | distance_km = np.float64(nan) |
| 03 | `PAT8000014` | unmapped_flag | PASS | gate stopped run without --force: True; logged in audit: ['has_mobile value recognised by mapping (nulled)'] |
| 03 | `PAT8000015` | invalid_ethnic_code | PASS | ethnic_category = nan |
| 03 | `PAT8000016` | ethnic_free_text | PASS | ethnic_category = 'Z' |
| 03 | `PAT8000017` | unmapped_sex | PASS | gate stopped run without --force: True; logged in audit: ['sex code recognised by mapping (else U)'] |
| 03 | `PAT8000018` | non_geographic_postcode | PASS | postcode = nan |
| 03 | `PAT8000019` | postcode_with_junk | PASS | postcode = nan |
| 03 | `PAT8000020` | whitespace_padded_id | PASS | patient found after trim: True; appointments joined: 4 |
| 03 | `PAT8000021` | mostly_empty_row | PASS | logged in audit: ['too few identifiers (no DOB, sex or NHS number)'] |
| 03 | `PAT8000022` | nhs_on_two_patients | PASS | logged in audit: ['nhs_number shared by more than one local patient ID'] |
| 03 | `PAT8000024` | non_breaking_space | PASS | postcode = 'ZZ23 0NR' |
| 03 | `OAP00000001` | us_date_format | PASS | rejected by: ['appointment_date parseable']; in clean: False |
| 03 | `OAP00000002` | impossible_date | PASS | rejected by: ['appointment_date parseable']; in clean: False |
| 03 | `OAP00000003` | sentinel_future_date | PASS | rejected by: ['appointment_date plausible (not a placeholder like 1900 or 2099)']; in clean: False |
| 03 | `OAP00000004` | sentinel_past_date | PASS | rejected by: ['appointment_date plausible (not a placeholder like 1900 or 2099)']; in clean: False |
| 03 | `OAP00000005` | invalid_time | PASS | rejected by: ['appointment_time valid (00:00–23:59)']; in clean: False |
| 03 | `OAP00000006` | free_text_time | PASS | stored time 09:30 |
| 03 | `OAP00000007` | unknown_cds_code | PASS | rejected by: ['attendance_status valid CDS code']; in clean: False |
| 03 | `OAP00000008` | not_yet_happened_code | PASS | rejected by: ['code 0 (future) on an appointment that has already happened']; in clean: False |
| 03 | `OAP00000009` | not_known_code | PASS | rejected by: ['attendance_status valid CDS code']; in clean: False |
| 03 | `OAP00000010` | free_text_status | PASS | rejected by: ['attendance_status valid CDS code']; in clean: False |
| 03 | `OAP00000011` | invalid_first_attendance | PASS | rejected by: ['first_attendance code recognised']; in clean: False |
| 03 | `OAP00000012` | ambiguous_medium | PASS | logged in audit: ['consultation_medium recognised by mapping (else Unknown)'] |
| 03 | `OAP00000013` | cancel_before_booking | PASS | logged in audit: ['cancellation_date before booking_date', 'cancellation_date on an attended or DNA appointment (ignored)'] |
| 03 | `OAP00000014` | cancel_on_attended | PASS | logged in audit: ['cancellation_date on an attended or DNA appointment (ignored)'] |
| 03 | `OAP00000015` | invalid_timestamp | PASS | rejected by: ['extract_timestamp parseable']; in clean: False |
| 03 | `OAP00000016` | lowercase_clinic_code | PASS | clinic_code GSUR01 |
| 03 | `OAP00000017` | nhs_mismatch_with_master | PASS | logged in audit: ['nhs_number matches patient master'] |
| 03 | `OAP00000018` | missing_booking_date | PASS | rejected by: ['booking_date present and parseable']; in clean: False |
| 03 | `OAP00000019` | missing_patient_id | PASS | rejected by: ['patient exists in patients']; in clean: False |
| 03 | `OAP00000020` | conflicting_duplicate_id | PASS | in clean: False; rejected copies: 2 |
| 03 | `date=2026-09-14` | day_delivered_twice | PASS | duplicates removed: 32; IDs unique: True |
| 03 | `OAP00000021` | outcome_before_event | PASS | rejected by: ['outcome recorded in an extract taken before the appointment']; in clean: False |
| 03 | `OAP99999999` | orphan_reminder | PASS | logged in audit: ['appointment exists'] |
| 03 | `OAP00000101` | reminder_after_appointment | PASS | appointment not in features |
| 03 | `OAP00000002` | unknown_channel | PASS | logged in audit: ['channel recognised'] |
| 03 | `OAP00000003` | unknown_delivery_status | PASS | logged in audit: ['delivery status is a final status (Delivered / Failed)'] |
| 04 | `date=2026-11-24` | snow_day | PASS | incident logged: True; day excluded from training: True |
| 04 | `date=2026-10-14` | it_outage_no_outcomes | PASS | DQ names the day: True; incident logged: True |
| 04 | `dates=2026-09-21..23` | industrial_action | PASS | DNAs on strike days 0; incident logged: True |
| 04 | `CARD02` | clinic_closed_for_month | PASS | CARD02 Oct attended+DNA 0; incident logged: True |
| 04 | `DERM01 2026-08-19` | booking_surge | PASS | incident logged: True |
| 04 | `2026-10-26..31` | reminders_sent_at_3am | PASS | send-time WARN: True |
