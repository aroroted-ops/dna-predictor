# Pack 4: Operational shocks

**Tests:** whether `mart.clinic_daily` and the Power BI dashboard show real-world events clearly,
and whether these days are kept out of retraining so the model doesn't learn them as patient
behaviour.

**Planted:**
- A snow day (2026-11-24): about 80% of face-to-face appointments are DNAs.
- An IT outage (2026-10-14): no outcomes were recorded.
- Industrial action (21–23 Sep 2026): everything was cancelled by the provider.
- Clinic CARD02 was closed for all of October.
- A booking surge on 2026-08-19: 60 extra appointments in one Dermatology clinic, booked the day
  before.
- A reminder scheduler bug sent every reminder for one week at 03:00.

**Pass criteria:**
- The load succeeds, with possible WARNs.
- Each event is visible on the dashboard's daily trend.
- The snow day and outage day can be excluded with a "known incident" filter before retraining.
