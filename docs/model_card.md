# Model card: DNA (missed appointment) risk model

*THE DISTINCT 5 Ltd, demonstrator. Version `dna-lgbm-20261210-161634` (10 December 2026; replaces `dna-lgbm-20261209-215904`, kept for rollback), trained on synthetic data: the original 2-year warehouse plus the new-site (pack 02) and operational-shock (pack 04) data from Jul–Nov 2026, with incident days excluded. See `docs/outlier_validation.md`.*

## What it does
For each outpatient appointment, 7 days before it is due, the model estimates the probability that the patient will not attend (CDS attendance code 3 or 7). It then gives:
- a **risk band**: High is the top 10% (phone the patient), Medium is the next 15% (extra reminder), Low is the rest (standard reminder)
- up to **three plain-English reasons**, for example "3 previous missed appointments (43% of past visits) + booked 10 weeks ahead"

## Intended use
- **For:** booking and outpatient admin teams, to prioritise supportive contact such as calls, extra reminders, or offering phone, video or a better time.
- **Not for:**
  - denying, delaying or deprioritising care
  - discharging patients
  - overbooking an individual patient's slot
  - any clinical decision

  Any overbooking must be planned at clinic level from total expected DNAs, with clinical agreement.

## Model
| | |
|---|---|
| Algorithm | LightGBM gradient-boosted trees (`num_leaves` 31, `min_child_samples` 200, learning rate 0.03, 153 trees), chosen on validation log loss. Risk is constrained to rise, never fall, with past DNAs and with the clinic's DNA rate |
| Baseline | Logistic regression (kept for comparison and as a fallback) |
| Inputs (20) | Age, deprivation decile, distance, has mobile, specialty, site, slot length, first/follow-up, consultation medium, lead time, day, hour, month, prior appointments, prior DNAs, smoothed prior DNA rate, prior patient cancellations, days since last appointment, **the clinic's own DNA rate over the last 90 days** (new) |
| Not used | Ethnic category (fairness audit only), sex (protected characteristic, no measurable gain), reminder sent (happens after the prediction) |
| Explanations | Exact TreeSHAP from LightGBM (`pred_contrib`). Values add up to the score. Age and deprivation are shown to staff only as a neutral "patient and area profile" reason |
| Call thresholds | Set on the scored site's own validation data (top 10% High, next 15% Medium), so a higher-DNA site does not take another site's call capacity |
| Out-of-range flag | Every score lists any input outside the training range, or any category not seen in training |

## Change on 10 December 2026: distance per appointment
`distance_km` is now worked out for each appointment, from the patient's postcode to the site of the clinic booked,
using the ONS Postcode Directory (or the synthetic stand-in). Before, it was one figure per patient from the extract.
The model was retrained with the same settings. On the same 31,497 held-out rows, ROC AUC is 0.682 for both
versions (0.6823 vs 0.6818), and the calibration gap at each site moved by 0.3 points or less. The tables below are
from the 9 December version and still describe this one within those margins. Accuracy cannot rise on synthetic
data, because the generator's hidden DNA model uses distance to the main site only; at a real trust, where patients
travel to different sites, per-appointment distance is the more accurate input. Reasons now name the site and an
approximate travel time, for example "lives 22 km from Northside Community Hospital (about 47 min by car)".

## Performance
Measured on the same held-out rows for every model: each source's latest 15% of appointments (31,357 rows), never used for training or thresholds.

| Measure | Previous model (original data only) | This model |
|---|---|---|
| ROC AUC, all test rows | 0.665 | 0.688 |
| PR AUC | 0.166 | 0.196 |
| DNAs reached when calling the top 10% | 23.8% | 26.8% |
| Calibration gap at the new site (21% DNA rate) | −11.6 points | +0.2 points |
| ROC AUC at the new site | 0.613 | 0.623 |
| ROC AUC at the original site | 0.648 | 0.649 |
| ROC AUC at the pack 04 site (1,947 rows) | 0.655 | 0.640 (within noise; watch) |

The logistic-regression baseline reaches 0.685. On the original data alone, the best possible ROC AUC (using the generator's true probabilities) is 0.744. **These figures describe synthetic data only. They must be re-established on the partner trust's data before any use.**

## Fairness
- **Calibration** is within 0.8–1.25 for all 19 groups (age band, deprivation quintile, sex, ethnic group) across all test rows. It is also within that band for all 10 reportable groups at the new site, against 0 of 10 before retraining.
- **Equal opportunity** (pooled test): 7 groups have a statistically clear gap in the share of their DNAs that are flagged. This is wider than before, because the model now correctly sends more calls to the younger, more deprived, high-DNA site. At the original site, 4 groups have a clear gap, as before.
- **Mitigation available:** `--equal-opportunity` sets per-group call thresholds (age band × deprivation quintile, per site). In testing it removed every clear recall gap, but the DNAs reached at the call threshold fell from 26.5% to 19.6%.
- **For the partner trust to decide:** proportionate allocation (the default), or equal opportunity.
- **Ablation:**
  - Removing age and deprivation lowers ROC AUC by about 0.01 and narrows, but does not close, the gap.
  - Adding sex changes nothing.

Full tables are in `reports/model/<version>/model_report.md`, `reports/compare/` and `mart.fairness_metrics`.

## Validation against outlier data
- **Original-data model:** all 85 answer-key checks pass across the four outlier packs (`python run_validation.py`). They cover extreme values, drift, 47 new kinds of data fault, and operational shocks.
- **This model:** 76 pass and 0 fail. The 9 drift checks are not applicable, because it was trained on that pack.

## Risks and controls
| Risk | Control (Phase 4 controls in the screen, API and reminders) |
|---|---|
| Score used punitively | Intended-use statement; actions limited to supportive contact; UI wording (Phase 4) |
| Drift (DNA rate or case mix changes) | `run_model.py drift` monthly: PSI, unseen categories, calibration gap, AUC and fairness, with an OK / WATCH / RETRAIN verdict. Reset thresholds monthly |
| Learning from one-off events | Incident detection (snow days, outages, strikes, closures, surges); spike and outage days are excluded from training |
| Stigmatising explanations | Demographic reasons are pooled into a neutral label |
| Data quality | DQ gate with over 50 checks; unmapped codes stop the run; every fixed, flagged or rejected row is traceable in `audit.dq_rejects` |
| Over-trust | Shown as a probability and band, not a verdict; reasons always shown |
| Slot given away wrongly | The screen and API only allow "offer slot" after a logged cancellation or rebooking |
| Patient learns they were "flagged" | Reminder wording is identical for everyone and never mentions risk (tested) |

## Still needed before real use
- Retraining and re-auditing on trust data, with the trust's IG and clinical safety teams (DCB0129/DCB0160 hazard log)
- A DPIA covering the use of age and deprivation
- Agreement with the trust on the equal-opportunity question above
