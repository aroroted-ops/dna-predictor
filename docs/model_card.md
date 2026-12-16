# Model card: DNA (missed appointment) risk model

*THE DISTINCT 5 Ltd, demonstrator. Version `dna-lgbm-20261215-031637` (15 December 2026; replaces `dna-lgbm-20261210-161634`, kept for rollback), trained on synthetic data: the original 2-year warehouse plus the new-site (pack 02) and operational-shock (pack 04) data from Jul–Nov 2026, with incident days excluded. See `docs/outlier_validation.md`.*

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

## Change on 15 December 2026: late arrivals and first-time patients
Trained on the main data, packs 02 and 04, plus two new datasets: 2,500 patients who often arrive late
(`data/late_patients`) and 6,000 patients on their first visit (`data/first_time_patients`).

- **Missed appointment = codes 3 and 7.** "Arrived late and could not be seen" (7) counts as a missed appointment, as
  it already did, and `prior_dnas` counts the same codes. This matches NHS England's activity return, which counts
  patients who gave no warning and those who arrived too late to be seen. Code 6 (late but seen) is not a DNA.
- **New features:** `prior_late_seen` (earlier code 6), `prior_turned_away` (earlier code 7, monotone: never lowers
  risk), and `prior_avg_minutes_late` from the optional check-in feed. A feature with no data in training (a trust
  without the feed) is left out automatically.
- **New reasons and action:** "turned away for arriving late twice", "usually arrives about 12 min late". A
  High or Medium patient who has been turned away before gets "advise arriving 15 min early; give travel and parking
  info" instead of a confirm call. First visits say "first appointment – no attendance history".
- **History floor:** a patient who missed at least half of 4 or more past appointments is always High (the score is
  unchanged). Trees cannot extrapolate past training data, so an extreme history could otherwise land in Medium.
  It raised 0.1% of the main test set.

Same held-out rows, old (10 Dec) vs new (15 Dec) model:

| Rows | n | ROC AUC old | ROC AUC new | DNAs reached, top 10% old | new |
|---|---|---|---|---|---|
| All test rows | 34,291 | 0.679 | 0.682 | 26.3% | 26.5% |
| Main data | 26,410 | 0.649 | 0.649 | 23.3% | 22.7% |
| Late-arrival patients | 1,895 | 0.641 | **0.683** | 24.4% | **31.9%** |
| First-time patients | 899 | 0.635 | 0.640 | 22.8% | 19.0% |
| 02 new site | 3,000 | 0.625 | 0.622 | 18.1% | 17.9% |
| 04 operational shocks | 2,087 | 0.580 | 0.594 | 17.5% | 17.5% |

Training on the late-arrival data without the three new features gave 0.648 on the late rows, so most of that gain
comes from the features. On late-arrival patients the average predicted risk now matches reality (11.8% vs 11.2%,
from 9.1%), and patients who are often turned away score 0.29-0.31 against 0.14-0.16 before (actual 0.39-0.44).

First-time patients remain hard: ROC AUC 0.64 against a best possible 0.77. The missing signal is the referral
pathway (2-week-wait 2.9% DNA, routine 11.2%), which the extract does not carry. Adding referral priority to the
trust extract is the next improvement. Calibration for new patients is within 0.8-1.25 for every age band and
deprivation group except age 80+ (1.29, 38 DNAs, wide interval) and blank deprivation (0.78, patients new to the area;
the postcode lookup fills most of these at a real trust).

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
