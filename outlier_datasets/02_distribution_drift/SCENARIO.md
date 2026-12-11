# Pack 2: Drift and unseen categories

**Tests:** the monitoring described in the model card (a monthly check of AUC, calibration and
fairness ratios) and how the model handles categories it has never seen.

**Planted:**
- Three new specialty codes, 710 Adult Mental Illness, 650 Physiotherapy and 307 Diabetic Medicine,
  with about half of all activity, at a new site RXX04 with 50-minute slots.
- A younger, more deprived catchment.
- 45% video appointments.
- An SMS outage, so only about 55% of eligible appointments get a reminder.
- A DNA rate of about 21%.

**Pass criteria:**
- The load succeeds. The overall DNA rate is still inside the 2–25% plausibility band.
- Scoring doesn't crash on the unseen `treatment_function_code` and `site_code` values.
- Calibration error on this pack is clearly worse than the 0.4 points on the original test set, and
  the drift check recommends retraining.
