# DNA risk model report: `dna-lgbm-20261209-215904`

All results are on **synthetic data**. They show the method works end to end. They are not evidence of performance at a real trust; the model must be retrained and re-audited on the partner trust's data.

## Summary

- **LightGBM test ROC AUC 0.688** (baseline logistic regression 0.685). PR AUC 0.196 against a 8.5% base rate. The baseline is almost as good because the synthetic data was generated from an additive (logistic-style) process, which suits logistic regression. On real data, interactions between factors may give LightGBM a clearer lead. Both are kept, and the choice is re-made on the trust's data.
- Calling the **top 10%** highest-risk appointments reaches **27% of missed appointments**, against 10% if they were chosen at random. In live use the threshold is fixed in advance (set on validation data). On the test period it flagged 16.7% of appointments, reaching 39% of DNAs with 20% precision (2.3× the base rate). The flag rate drifts when the DNA rate changes, so the threshold should be reset monthly.
- Calibration: mean absolute gap between predicted and actual risk is 0.70 percentage points. A 20% risk score means about 20%.
- Fairness: 19 groups audited. **Calibration passes for 19 of 19.** 6 have a statistically clear recall gap (REVIEW) and 3 have a possible gap that is not statistically clear (WATCH). Details below.
- Illustrative value: if a phone call prevents 25% of flagged DNAs (**an assumption**) at £160 each, that is about **£58,795 a year** for this synthetic trust's volume, from about 7,394 calls a year. Phase 5 replaces these assumptions.

## Data and method

- Time-based split: train 146,354, validation 31,363, test 31,357 appointments (test = latest 17 Mar 2026–30 Nov 2026).
- Features are known 7 days before the appointment (no leakage; see Phase 2).
- Excluded from the model: `ethnic_category` (audit only), `reminder_delivered` (happens after the prediction), and `sex` (protected characteristic, negligible gain; see the ablation).
- LightGBM chosen by validation log loss from a 6-candidate grid: `{"num_leaves": 31, "min_child_samples": 200, "learning_rate": 0.03}`, 153 trees.
- Operating point: the validation-set threshold that flags 10% (High) and the next 15% (Medium). This matches clinic capacity rather than a 0.5 cut-off, which would flag almost no one.

## 6–7. Accuracy (test set)

| Model | ROC AUC | PR AUC | Brier | Calib. error | Flagged | DNAs reached | Precision | Lift |
|---|---|---|---|---|---|---|---|---|
| Logistic regression (baseline) | 0.685 | 0.190 | 0.074 | 0.005 | 10.1% | 27.6% | 23.3% | 2.744 |
| LightGBM | 0.688 | 0.196 | 0.074 | 0.007 | 16.7% | 39.2% | 19.9% | 2.340 |

![Capacity curve](capacity_curve.png)

![Calibration](calibration.png)

## 7. Fairness audit (test set, at the operating threshold)

**How to read this.** Groups with higher real DNA rates will be flagged more often. On its own that is expected and not unfair. The two tests applied to each group are:
1. **Calibration**: predicted ÷ actual DNA rate must be within 0.8–1.25. This checks that a score means the same thing for everyone.
2. **Equal opportunity**: the share of the group's DNAs that get flagged, compared with all patients, must be within 0.8–1.25 (the four-fifths convention).

![Fairness](fairness.png)

| Dimension | Group | Appts | DNA rate | Flagged | DNAs found | Attenders flagged | Precision | Calib. | Recall ratio | Status |
|---|---|---|---|---|---|---|---|---|---|---|
| Age | 0-15 | 2,099 | 9.0% | 16.8% | 29.6% | 15.5% | 15.9% | 1.053 | 0.757 | WATCH: recall gap not statistically clear |
| Age | 16-29 | 3,824 | 14.6% | 40.7% | 66.2% | 36.3% | 23.8% | 1.007 | 1.692 | REVIEW: recall gap |
| Age | 30-44 | 4,353 | 10.6% | 28.5% | 50.4% | 25.9% | 18.7% | 1.026 | 1.288 | WATCH: recall gap not statistically clear |
| Age | 45-64 | 8,196 | 8.2% | 16.3% | 38.9% | 14.3% | 19.5% | 1.024 | 0.994 | PASS |
| Age | 65-79 | 7,493 | 5.4% | 4.0% | 11.2% | 3.6% | 15.1% | 1.119 | 0.287 | REVIEW: recall gap |
| Age | 80+ | 5,346 | 7.1% | 8.5% | 20.3% | 7.6% | 16.9% | 0.989 | 0.518 | REVIEW: recall gap |
| Deprivation | Q1 most deprived | 6,724 | 11.7% | 30.8% | 54.8% | 27.6% | 20.9% | 1.007 | 1.398 | REVIEW: recall gap |
| Deprivation | Q2 | 6,259 | 9.8% | 22.6% | 47.6% | 19.9% | 20.6% | 1.040 | 1.216 | PASS |
| Deprivation | Q3 | 6,277 | 7.9% | 14.4% | 31.9% | 12.8% | 17.6% | 1.053 | 0.815 | PASS |
| Deprivation | Q4 | 5,932 | 6.8% | 8.3% | 23.6% | 7.2% | 19.5% | 1.006 | 0.604 | REVIEW: recall gap |
| Deprivation | Q5 least deprived | 5,918 | 5.8% | 6.1% | 18.4% | 5.4% | 17.4% | 1.084 | 0.469 | REVIEW: recall gap |
| Sex | Female | 16,565 | 8.3% | 16.3% | 40.0% | 14.1% | 20.5% | 1.045 | 1.023 | PASS |
| Sex | Male | 14,690 | 8.7% | 17.2% | 38.2% | 15.3% | 19.2% | 1.018 | 0.976 | PASS |
| Ethnic group | Asian | 2,030 | 8.4% | 15.9% | 42.9% | 13.4% | 22.6% | 1.031 | 1.097 | PASS |
| Ethnic group | Black | 819 | 8.1% | 18.9% | 42.4% | 16.9% | 18.1% | 1.126 | 1.084 | PASS |
| Ethnic group | Mixed | 942 | 7.2% | 18.3% | 42.6% | 16.4% | 16.9% | 1.214 | 1.089 | PASS |
| Ethnic group | Not stated | 1,612 | 8.9% | 15.7% | 30.8% | 14.2% | 17.4% | 0.962 | 0.786 | WATCH: recall gap not statistically clear |
| Ethnic group | Other | 615 | 8.8% | 15.1% | 35.2% | 13.2% | 20.4% | 0.946 | 0.899 | PASS |
| Ethnic group | White | 25,339 | 8.5% | 16.8% | 39.3% | 14.7% | 20.0% | 1.030 | 1.004 | PASS |

**Findings needing review.**

- *Age band: 16-29*: recall gap. 66% of this group's DNAs are flagged, against 39% overall (ratio 1.69, 95% CI 1.59–1.79). Real DNA rate 14.6%, calibration 1.01.
- *Age band: 65-79*: recall gap. 11% of this group's DNAs are flagged, against 39% overall (ratio 0.29, 95% CI 0.22–0.38). Real DNA rate 5.4%, calibration 1.12.
- *Age band: 80+*: recall gap. 20% of this group's DNAs are flagged, against 39% overall (ratio 0.52, 95% CI 0.42–0.63). Real DNA rate 7.1%, calibration 0.99.
- *Deprivation quintile: Q1 most deprived*: recall gap. 55% of this group's DNAs are flagged, against 39% overall (ratio 1.40, 95% CI 1.31–1.49). Real DNA rate 11.7%, calibration 1.01.
- *Deprivation quintile: Q4*: recall gap. 24% of this group's DNAs are flagged, against 39% overall (ratio 0.60, 95% CI 0.50–0.72). Real DNA rate 6.8%, calibration 1.01.
- *Deprivation quintile: Q5 least deprived*: recall gap. 18% of this group's DNAs are flagged, against 39% overall (ratio 0.47, 95% CI 0.37–0.58). Real DNA rate 5.8%, calibration 1.08.

*Watch list* (the point estimate is outside the band, but the 95% confidence interval still reaches into it): Age band: 0-15 (ratio 0.76, CI 0.60–0.93, 189 DNAs); Age band: 30-44 (ratio 1.29, CI 1.17–1.40, 460 DNAs); Ethnic group: Not stated (ratio 0.79, CI 0.61–0.99, 143 DNAs).

**Interpretation.** Calibration passes for every group, so the scores are not biased for or against anyone: a 20% score means about 20% whatever the patient's age or area. The recall gaps come from applying one capacity threshold to groups whose real DNA rates differ. Groups that miss more appointments (younger adults, the most deprived areas) get more of the calls, and groups that miss fewer (65–79, least deprived) get fewer. Because the action is supportive (a call or an extra reminder), this directs help to the groups that need it most. That is defensible (proportionate universalism), but it is a choice the partner trust should make on purpose.

**Mitigation options** (a governance decision for the partner trust, not a modelling default):
1. Keep the score for supportive actions only, so being flagged is a benefit and never a penalty. This is the current design.
2. If equal opportunity is required, give each group its own share of the call capacity so each group's DNAs are reached at a similar rate. This trades a few percentage points of overall DNAs reached for parity.
3. Monitor these ratios monthly on live data (`mart.fairness_metrics` feeds the dashboard).

### Ablation: what does each sensitive feature buy?

| Feature set | ROC AUC | PR AUC | DNAs reached (top 10%) | Groups to review | Lowest recall ratio | Highest recall ratio |
|---|---|---|---|---|---|---|
| Production (as configured) | 0.688 | 0.196 | 26.5% | 7 | 0.160 | 2.072 |
| Plus sex | 0.687 | 0.195 | 27.0% | 8 | 0.138 | 2.042 |
| No age, deprivation or sex | 0.677 | 0.187 | 26.3% | 6 | 0.199 | 1.719 |

Adding sex changes ROC AUC by -0.001, so it stays out. Removing age and deprivation changes ROC AUC by -0.011 and DNAs reached by -0.2 points. It narrows the recall spread (1.91 → 1.52) but does not close it, because history features carry much of the same signal. This is a genuine trade-off. The production model keeps age and deprivation for accuracy and relies on supportive-only use plus monitoring. A trust that values parity more can run `python run_model.py train --exclude sex age_at_appointment deprivation_decile`.

## 8. Explanations (SHAP)

SHAP values come from LightGBM's exact TreeSHAP. For each appointment they add up to the model's log-odds score, so every reason shown is a true share of that score, not an approximation.

![Global importance](shap_importance.png)

![Key drivers](shap_drivers.png)

**Staff-facing reasons.** Related features are pooled (for example, past DNAs, past DNA rate and time since last visit become one *history* reason), and the top 3 positive reasons are written in plain English. Age and deprivation contributions are pooled into a neutral *patient and area profile* reason. Staff see actionable factors, not demographic labels; the full SHAP values remain available for audit.

Examples from the test set (High band):

| Risk | Reasons | Suggested action |
|---|---|---|
| 70% | 4 previous missed appointments (100% of past visits) + Adult Mental Illness clinic + patient and area profile | Phone the patient to confirm; offer to rebook or switch to telephone/video |
| 24% | General Medicine clinic + patient and area profile + follow-up (video) | Phone the patient to confirm; offer to rebook or switch to telephone/video |
| 19% | 6 previous missed appointments (29% of past visits) + patient and area profile | Phone the patient to confirm; offer to rebook or switch to telephone/video |
| 16% | 4 previous missed appointments (57% of past visits) + patient and area profile | Phone the patient to confirm; offer to rebook or switch to telephone/video |
| 14% | General Medicine clinic + 1 previous missed appointment (20% of past visits) | Phone the patient to confirm; offer to rebook or switch to telephone/video |
| 13% | Paediatrics clinic + no mobile number for text reminders + booked 15 weeks ahead | Phone the patient to confirm; offer to rebook or switch to telephone/video |

## Intended use and limits

- **Use:** prioritise supportive contact (calls, extra reminders, offering phone/video or a better time) for appointments at high risk of being missed.
- **Do not use** to deny, delay or deprioritise care. Do not overbook individual high-risk patients' slots. If overbooking is considered, base it on a clinic's total expected DNAs, and only with clinical agreement.
- The score is a probability, not a judgement about the patient.
- Re-validate on the partner trust's data before go-live. Monitor accuracy and the fairness ratios monthly, and retrain if ROC AUC falls by more than 0.03 or any group leaves the 0.8–1.25 band.
