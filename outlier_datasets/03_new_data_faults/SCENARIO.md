# Pack 3: Data faults not in the original set

**Tests:** whether the DQ gate catches faults it has never seen. The original generator injected
blank and bad-check-digit NHS numbers, a future DOB, lower-case postcodes, "Female" for sex, UK
dates, text attendance codes, swapped dates, `XXXX99` clinics, `PAT9999999`, code `Q`, earlier
extract versions and exact duplicates. **None of those are repeated here.**

**Planted (about 50 faults):**
- **NHS numbers:** spaces, hyphens, Excel scientific notation, all zeros, 9 digits, one NHS number
  on two local IDs, a mismatch against the patient master.
- **Dates:** US format, 30 February, 1900 and 2099 sentinels, ISO with a timezone, a 25:15 time,
  "9.30am".
- **Codes:** CDS attendance codes 0, 8 and 9 and free text; `first_attendance` = 5; deciles 0, 11
  and 3.5; ethnic "99" and "Not stated"; sex "Other"; `has_mobile` "Maybe"; "Telephone/Video".
- **Numbers:** negative distance, a comma decimal.
- **Postcodes:** BFPO, trailing junk, a non-breaking space.
- **IDs:** a whitespace-padded patient ID, a lower-case clinic code.
- **Consistency:** cancellation before booking, a cancellation date on an attended appointment, an
  outcome in an extract taken before the appointment, an appointment ID with conflicting content,
  a whole day delivered twice.
- **Reminders:** an orphan, one sent after the appointment, an unknown channel, an unknown status.

**Pass criteria:** go through `answer_key.csv` line by line against `audit.dq_rejects` and
`audit.dq_results`. Every row should be caught or correctly normalised. Anything that reaches
`clean.*` unchanged and wrong is a gap to fix in `transform.py`. The run is *expected* to stop on
at least one FAIL (unmapped sex, has_mobile or status). Re-run with `--force` to see the rest.
