# DAX measures

Generated from `src/dna/dashboard/tmdl.py`. What-if parameters: **Value per slot** (60–200, default 120), **Call effect** (0–0.5, default 0.25), **Reach rate** (0.3–1, default 0.65), **Extra text effect** (0–0.3, default 0.1), **Slot refill rate** (0–1, default 0.6), **Attend share** (0–1, default 0.6), **Minutes per call attempt** (2–10, default 4), **Call attempts** (1–3, default 1.5), **Staff cost per hour** (15–35, default 21.6), **Annual licence** (0–100000, default 24000), **Implementation cost** (0–100000, default 30000), **Scale to DNAs per year** (0–100000, default 0).

## Model

**Appointments** (`#,0`)
```dax
Appointments =
COUNTROWS(fact_appointment)
```

**Actual DNAs** (`#,0`)
```dax
Actual DNAs =
SUM(fact_appointment[actual_dna])
```

**Predicted DNAs** (`#,0`)
```dax
Predicted DNAs =
SUM(fact_appointment[risk_score])
```

**Actual DNA rate** (`0.0%`)
```dax
Actual DNA rate =
DIVIDE([Actual DNAs], [Appointments])
```

**Predicted DNA rate** (`0.0%`)
```dax
Predicted DNA rate =
DIVIDE([Predicted DNAs], [Appointments])
```

**Calibration gap (pts)** (`+0.0;-0.0;0.0`)
```dax
Calibration gap (pts) =
([Predicted DNA rate] - [Actual DNA rate]) * 100
```

**High-risk appointments** (`#,0`)
```dax
High-risk appointments =
CALCULATE([Appointments], fact_appointment[risk_band] = "High")
```

**DNAs in High band** (`#,0`)
```dax
DNAs in High band =
CALCULATE([Actual DNAs], fact_appointment[risk_band] = "High")
```

**Share of DNAs flagged High** (`0%`)
```dax
Share of DNAs flagged High =
DIVIDE([DNAs in High band], [Actual DNAs])
```

**High band precision** (`0%`)
```dax
High band precision =
DIVIDE([DNAs in High band], [High-risk appointments])
```

**Lift vs random** (`0.0x`)
```dax
Lift vs random =
DIVIDE([High band precision], [Actual DNA rate])
```

## Value

**Days in period** (`#,0`)
```dax
Days in period =
DATEDIFF(MIN(fact_appointment[appointment_date]), MAX(fact_appointment[appointment_date]), DAY) + 1
```

**Annualise** (`0.00`)
```dax
Annualise =
DIVIDE(365, [Days in period])
```

**Scale factor** (`0.00`)
```dax
Scale factor =
VAR target = [Scale to DNAs per year Value]
VAR own = [Actual DNAs] * [Annualise]
RETURN IF(target > 0, DIVIDE(target, own), 1)
```

**Recovery share** (`0%`)
```dax
Recovery share =
[Attend share Value] + (1 - [Attend share Value]) * [Slot refill rate Value]
```

**Cost per call** (`£#,0.00`)
```dax
Cost per call =
[Call attempts Value] * [Minutes per call attempt Value] / 60 * [Staff cost per hour Value]
```

**Call effect on top of text** (`0.0%`)
```dax
Call effect on top of text =
[Reach rate Value] * [Call effect Value] * (1 - [Extra text effect Value])
```

**Break-even risk for a call** (`0.0%`)
```dax
Break-even risk for a call =
DIVIDE([Cost per call], [Call effect on top of text] * [Recovery share] * [Value per slot Value])
```

**Appointments phoned** (`#,0`)
```dax
Appointments phoned =
VAR be = [Break-even risk for a call]
RETURN CALCULATE(COUNTROWS(fact_appointment), fact_appointment[risk_band] = "High", fact_appointment[risk_score] >= be)
```

**DNAs among phoned** (`#,0`)
```dax
DNAs among phoned =
VAR be = [Break-even risk for a call]
RETURN CALCULATE(SUM(fact_appointment[actual_dna]), fact_appointment[risk_band] = "High", fact_appointment[risk_score] >= be)
```

**Appointments texted** (`#,0`)
```dax
Appointments texted =
CALCULATE(COUNTROWS(fact_appointment), fact_appointment[risk_band] IN {"High", "Medium"}, fact_appointment[has_mobile] = 1)
```

**DNAs among texted** (`#,0`)
```dax
DNAs among texted =
CALCULATE(SUM(fact_appointment[actual_dna]), fact_appointment[risk_band] IN {"High", "Medium"}, fact_appointment[has_mobile] = 1)
```

**DNAs averted (period)** (`#,0`)
```dax
DNAs averted (period) =
[DNAs among phoned] * [Call effect on top of text] + [DNAs among texted] * [Extra text effect Value]
```

**DNA rate after** (`0.00%`)
```dax
DNA rate after =
[Actual DNA rate] * (1 - DIVIDE([DNAs averted (period)], [Actual DNAs]))
```

**Annual DNAs** (`#,0`)
```dax
Annual DNAs =
[Actual DNAs] * [Annualise] * [Scale factor]
```

**Annual DNAs averted** (`#,0`)
```dax
Annual DNAs averted =
[DNAs averted (period)] * [Annualise] * [Scale factor]
```

**Annual slots recovered** (`#,0`)
```dax
Annual slots recovered =
[Annual DNAs averted] * [Recovery share]
```

**Average DNA slot minutes** (`0.0`)
```dax
Average DNA slot minutes =
CALCULATE(AVERAGE(fact_appointment[slot_minutes]), fact_appointment[actual_dna] = 1)
```

**Annual clinic hours recovered** (`#,0`)
```dax
Annual clinic hours recovered =
[Annual slots recovered] * [Average DNA slot minutes] / 60
```

**Annual value recovered** (`£#,0`)
```dax
Annual value recovered =
[Annual slots recovered] * [Value per slot Value]
```

**Annual calls** (`#,0`)
```dax
Annual calls =
[Appointments phoned] * [Annualise] * [Scale factor]
```

**Annual staff hours on calls** (`#,0`)
```dax
Annual staff hours on calls =
[Annual calls] * [Call attempts Value] * [Minutes per call attempt Value] / 60
```

**Annual call cost** (`£#,0`)
```dax
Annual call cost =
[Annual calls] * [Cost per call]
```

**Annual texts** (`#,0`)
```dax
Annual texts =
[Appointments texted] * [Annualise] * [Scale factor]
```

**Annual text cost** (`£#,0`)
```dax
Annual text cost =
MAX(0, [Annual texts] - 5000) * 0.0288
```

**Annual running cost** (`£#,0`)
```dax
Annual running cost =
[Annual call cost] + [Annual text cost] + [Annual licence Value]
```

**Annual net benefit** (`£#,0;-£#,0`)
```dax
Annual net benefit =
[Annual value recovered] - [Annual running cost]
```

**ROI** (`0%;-0%`)
```dax
ROI =
DIVIDE([Annual net benefit], [Annual running cost])
```

**Payback months** (`0.0`)
```dax
Payback months =
IF([Annual net benefit] > 0, DIVIDE([Implementation cost Value], [Annual net benefit] / 12))
```

**NPV 3 years** (`£#,0;-£#,0`)
```dax
NPV 3 years =
VAR n = [Annual net benefit]
RETURN -[Implementation cost Value] + n / 1.035 + n / 1.035 ^ 2 + n / 1.035 ^ 3
```

**DNAs reached by random calls** (`#,0`)
```dax
DNAs reached by random calls =
[Appointments phoned] * [Actual DNA rate]
```

## Operations

**Upcoming appointments** (`#,0`)
```dax
Upcoming appointments =
COUNTROWS(fact_upcoming)
```

**Upcoming High** (`#,0`)
```dax
Upcoming High =
CALCULATE(COUNTROWS(fact_upcoming), fact_upcoming[risk_band] = "High")
```

**Upcoming Medium** (`#,0`)
```dax
Upcoming Medium =
CALCULATE(COUNTROWS(fact_upcoming), fact_upcoming[risk_band] = "Medium")
```

**Expected DNAs (upcoming)** (`#,0.0`)
```dax
Expected DNAs (upcoming) =
SUM(fact_upcoming[risk_score])
```

**Calls logged** (`#,0`)
```dax
Calls logged =
CALCULATE(COUNTROWS(fact_actions), LEFT(fact_actions[action_type], 5) = "call_")
```

**Patients reached** (`#,0`)
```dax
Patients reached =
CALCULATE(COUNTROWS(fact_actions), LEFT(fact_actions[action_type], 5) = "call_", fact_actions[action_type] <> "call_no_answer")
```

**Reach rate (actual)** (`0%`)
```dax
Reach rate (actual) =
DIVIDE([Patients reached], [Calls logged])
```

**Slots released** (`#,0`)
```dax
Slots released =
CALCULATE(COUNTROWS(fact_actions), fact_actions[action_type] IN {"call_rebooked", "call_cancelled"})
```

**Slots offered to waiting list** (`#,0`)
```dax
Slots offered to waiting list =
CALCULATE(COUNTROWS(fact_actions), fact_actions[action_type] = "slot_offered")
```

**Extra reminders sent** (`#,0`)
```dax
Extra reminders sent =
COUNTROWS(fact_reminders)
```

**Reminder delivery rate** (`0%`)
```dax
Reminder delivery rate =
DIVIDE(CALCULATE(COUNTROWS(fact_reminders), fact_reminders[status] = "delivered"), [Extra reminders sent])
```

**High-risk actioned** (`0%`)
```dax
High-risk actioned =
DIVIDE(CALCULATE(DISTINCTCOUNT(fact_actions[appointment_id])), [Upcoming High])
```

## Clinics

**Booked (daily)** (`#,0`)
```dax
Booked (daily) =
SUM(fact_clinic_daily[booked])
```

**DNAs (daily)** (`#,0`)
```dax
DNAs (daily) =
SUM(fact_clinic_daily[dna])
```

**DNA rate (daily)** (`0.0%`)
```dax
DNA rate (daily) =
DIVIDE([DNAs (daily)], SUM(fact_clinic_daily[attended]) + [DNAs (daily)])
```

**Clinic minutes lost** (`#,0`)
```dax
Clinic minutes lost =
SUM(fact_clinic_daily[dna_minutes_lost])
```

**Clinic hours lost** (`#,0`)
```dax
Clinic hours lost =
[Clinic minutes lost] / 60
```

**Cost of DNAs** (`£#,0`)
```dax
Cost of DNAs =
[DNAs (daily)] * [Value per slot Value]
```

## Location

**Area appointments** (`#,0`)
```dax
Area appointments =
SUM(fact_area[appointments])
```

**Area DNAs (unsuppressed cells)** (`#,0`)
```dax
Area DNAs (unsuppressed cells) =
SUM(fact_area[dnas])
```

**Area DNA rate** (`0.0%`)
```dax
Area DNA rate =
DIVIDE([Area DNAs (unsuppressed cells)], CALCULATE(SUM(fact_area[appointments]), fact_area[suppressed] = 0))
```

**Median distance (km)** (`0.0`)
```dax
Median distance (km) =
MEDIAN(fact_area[median_distance_km])
```

**Suppressed area cells** (`#,0`)
```dax
Suppressed area cells =
SUM(fact_area[suppressed])
```

**DNA rate by distance band** (`0.0%`)
```dax
DNA rate by distance band =
[Actual DNA rate]
```

## Value case

**Scenario value** (`#,0.00`)
```dax
Scenario value =
SUM(roi_scenarios[value])
```
