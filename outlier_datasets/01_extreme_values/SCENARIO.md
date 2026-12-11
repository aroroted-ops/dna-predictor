# Pack 1: Extreme but valid values

**Tests:** whether the model and the reason text cope with records outside the training range, and
whether the DQ gate lets *valid* extremes through instead of wrongly rejecting them.

**Planted:** patients aged 104 to 110, a newborn, distances of 0 km and 412 to 688 km, a serial
non-attender (45 out of 45 missed), a hyper-frequent attender (60 out of 60 attended), same-day
bookings, bookings 540 and 730 days ahead, Saturday, Sunday and bank-holiday clinics, 07:00, 19:45
and 00:00 slots, and 5- and 120-minute slot lengths.

**Pass criteria:**
- The load succeeds. A WARN on plausibility is acceptable, a FAIL is not.
- Every planted row in `answer_key.csv` reaches `mart.dna_features` and gets a finite score.
- The serial non-attender lands in the High band and the frequent attender in Low.
