# Power BI dashboard: build guide

The data, the semantic model (tables, relationships, 66 DAX measures, 12 what-if sliders) and the theme are generated for you. You build seven report pages on top, following the specs below. Total time is about 1–2 hours.

## Files

| File | What it is |
|---|---|
| `data/*.csv` | 16 tables (star schema). No NHS numbers, names, contact details or postcodes: only appointment IDs, demographic *bands* and postcode *districts* with small numbers suppressed |
| `model.tmdl` | The whole semantic model as one TMDL script |
| `measures_only.tmdl` | Just the sliders and measures, if you load the CSVs by hand |
| `measures.md` | Every measure's DAX, for reading |
| `dna_theme.json` | Report theme: colour-blind-checked palette, light grey canvas, white cards |
| `preview_value.png`, `preview_model.png`, `preview_location.png` | What pages 1, 2 and 7 should look like, drawn from the same numbers |

Regenerate everything after a new ETL or model run:
```powershell
python run_app.py score --days 14
python run_dashboard.py all
python run_dashboard.py tmdl --data-folder "C:\DNA\powerbi\data\"
```

## 1. Load the model (about 5 minutes)

1. Copy the `powerbi` folder to `C:\DNA\powerbi`, or use another folder (see step 5).
2. Open Power BI Desktop (Windows) and start a blank report.
3. Open **TMDL view**, using the icon in the left bar. It has been generally available since September 2025. On an older version, update Power BI Desktop, or turn it on in File → Options and settings → Options → Preview features.
4. Open a new tab, paste the whole of `model.tmdl`, then select **Apply**. You should see 14 data tables, 12 slider tables and a `_Measures` table.
5. Choose **Refresh**. If your folder isn't `C:\DNA\powerbi\data\`, go to Transform data → Edit parameters → `DataFolder` and enter your path, keeping the trailing `\`. Then choose Refresh again.
6. View → Themes → Browse for themes → `dna_theme.json`.

**If Apply reports an error:**
1. Load the 14 CSVs with Get data → Text/CSV.
2. Set `treatment_function_code` to Text.
3. Create the relationships in the table below.
4. Paste `measures_only.tmdl` in TMDL view.

I generated and checked the script carefully, but I couldn't open it in Power BI Desktop from here. Please tell me the exact error message if one appears.

**Relationships** (all single direction, many-to-one):

| From (many) | To (one) |
|---|---|
| fact_appointment[appointment_date] | dim_date[calendar_date] |
| fact_appointment[clinic_code] | dim_clinic[clinic_code] |
| fact_clinic_daily[clinic_date] | dim_date[calendar_date] |
| fact_clinic_daily[clinic_code] | dim_clinic[clinic_code] |
| fact_upcoming[appointment_date] | dim_date[calendar_date] |
| fact_upcoming[clinic_code] | dim_clinic[clinic_code] |
| fact_actions[appointment_id] | fact_upcoming[appointment_id] |
| fact_reminders[appointment_id] | fact_upcoming[appointment_id] |

The `roi_*`, `fact_fairness`, `fact_incidents` and `model_runs` tables stand alone.

Then **mark `dim_date` as the date table**: Table tools → Mark as date table → `calendar_date`.

## 2. Pages

The canvas is 16:9. Use one row of cards across the top, then two or three visuals below. Keep titles in sentence case.

### Page 1: Value case (what-if)
*The page for funders and the board. Compare it with `preview_value.png`.*

**Page-level filter:** `fact_appointment[held_out] = 1`. Value is measured only on appointments the model never trained on.

**Slicers** go in a narrow left column. Each slicer uses the parameter table's own column, as a single-value slider:
- `Value per slot`
- `Call effect`
- `Reach rate`
- `Extra text effect`
- `Slot refill rate`
- `Annual licence`
- `Scale to DNAs per year` (0 = this trust's own volume; set 52,700 for a typical trust)

**Cards:**
- `Annual DNAs averted`, with `DNA rate after` as the subtitle
- `Annual slots recovered`
- `Annual clinic hours recovered`
- `Annual value recovered`
- `Annual net benefit`
- `ROI`
- `Payback months`
- `NPV 3 years`

**Waterfall:**
1. Create a small table with Enter data. It needs two columns: `Step` (Value, Calls, Texts, Licence) and `Order` (1–4).
2. Write one measure that returns `[Annual value recovered]` for Value, and `-[Annual call cost]`, `-[Annual text cost]` and `-[Annual licence Value]` for the other three. Use a `SWITCH` on `SELECTEDVALUE(Step[Step])`.
3. Set the waterfall's total to on.

**Card group, "How the plan works":**
- `Break-even risk for a call`
- `Annual calls`
- `Annual staff hours on calls`
- `Annual texts`
- `Lift vs random`

**Text box with the caveat:** "Capacity value is the cost of the clinic time recovered, not a cash saving. Effect sizes are assumptions until the pilot measures them."

### Page 2: Model, predicted vs actual
**Page filter:** `held_out = 1`.

- **Cards:**
  - `Predicted DNAs`
  - `Actual DNAs`
  - `Calibration gap (pts)`
  - `Share of DNAs flagged High`
  - `High band precision`
  - `Lift vs random`
- **Line chart:**
  - X: `dim_date[week_start]`
  - Y: `Actual DNAs` (solid blue) and `Predicted DNAs` (orange dashed)
- **Clustered column chart:**
  - X: `fact_appointment[risk_band]`, sorted Low, Medium, High. Add a sort column if needed.
  - Y: `Predicted DNA rate` and `Actual DNA rate`
- **Clustered bar chart:**
  - Y: `dim_clinic[specialty]`
  - X: `Predicted DNA rate` and `Actual DNA rate`, sorted by actual
- **Slicers:**
  - `dim_clinic[site_name]`
  - `fact_appointment[age_band]`
  - `fact_appointment[deprivation_quintile]`

### Page 3: Operations (next 14 days)
- **Date slicer:** `fact_upcoming[appointment_date]`
- **Cards:**
  - `Upcoming appointments`
  - `Upcoming High`
  - `Upcoming Medium`
  - `Expected DNAs (upcoming)`
  - `Calls logged`
  - `Reach rate (actual)`
  - `Slots offered to waiting list`
  - `Extra reminders sent`
  - `Reminder delivery rate`
- **Matrix:**
  - Rows: `dim_clinic[clinic_name]`
  - Columns: `fact_upcoming[risk_band]`
  - Values: count of `appointment_id` and `Expected DNAs (upcoming)`
- **Table**, filtered to `risk_band = High`:
  - `appointment_date`
  - `clinic_code`
  - `risk_score`
  - `reason_text`
  - `suggested_action`
- **Stacked bar:** `fact_actions[action_type]` by count
- **Banner text:** "Action and reminder rows are SIMULATED until a pilot runs (column `simulated`)." Remove it once real `app.actions` data flows.

### Page 4: Clinics and incidents
- **Line chart:**
  - X: `dim_date[month_start]`
  - Y: `DNA rate (daily)`
- **Matrix:**
  - Rows: `dim_clinic[clinic_name]`
  - Columns: `dim_date[month]`
  - Values: `DNA rate (daily)`
  - Background-colour conditional formatting: white to blue
- **Cards:**
  - `Clinic hours lost`
  - `Cost of DNAs`, using the `Value per slot` slider
- **Table:** `fact_incidents`, with columns:
  - `incident_date`
  - `clinic_code`
  - `incident_type`
  - `detail`
  - `excludes_from_training`

  It's empty for the main warehouse. Export from a pack-04 database to see the snow day, outage, strike, closure and surge.

### Page 5: Fairness
Use `fact_fairness`, the latest model's audit on held-out data.

- **Bar chart:**
  - Y: `group_name`
  - X: `calib_ratio`
  - Legend: `dimension`
  - Add constant lines at 0.8 and 1.25 (Analytics pane)
- **Bar chart:** the same layout with `recall_ratio`
- **Table:**
  - `dimension`
  - `group_name`
  - `n`
  - `dna_rate`
  - `flag_rate`
  - `recall`
  - `calib_ratio`
  - `recall_ratio`
  - `status`
  - Conditional icon on `status`
- **Text:** "Calibration is the primary test. Recall gaps follow real differences in DNA rates. See the model card."

### Page 6: Value case scenarios (precomputed)
- **Slicers:**
  - `roi_scenarios[trust]`
  - `roi_scenarios[policy]`
- **Matrix:**
  - Rows: `metric`, filtered to the metrics you want to show
  - Columns: `scenario`
  - Values: `Scenario value`
- **Line chart:**
  - X: `roi_cashflow[year]`
  - Y: `cumulative_gbp`
  - Legend: `scenario`
  - Filter: `trust`
- **Bar chart:**
  - Y: `roi_sensitivity[assumption]`
  - X: `npv_if_conservative` and `npv_if_optimistic`
- **Table:** `roi_assumptions`, showing the source of every number

### Page 7: Where patients travel from
Tables: `fact_area` (one row per postcode district and site, at least 10 appointments; DNA counts of 1-7 blanked
with `suppressed` = 1), `dim_site` (site postcode and location), and `fact_appointment[distance_band]`.
- **Map:** use the **Azure Maps** visual (your Power BI admin may need to allow it in the tenant settings).
  - Latitude: `fact_area[latitude]`; Longitude: `fact_area[longitude]`
  - Size: `Area appointments`; Bubble colour: `Area DNA rate` (gradient, light to dark blue)
  - Tooltips: `postcode_district`, `Median distance (km)`, `median_travel_minutes`
  - Add a second layer or a separate small map for `dim_site` (latitude/longitude) so the hospitals show
- **Slicer:** `dim_site[site_name]`, so a manager sees where each hospital's patients come from.
- **Column chart:** X `fact_appointment[distance_band]` (sort: 0-5, 5-10, 10-20, 20-40, 40 km or more),
  Y `DNA rate by distance band`. Add `Appointments` to the tooltip.
- **Table:** `postcode_district`, site, `Area appointments`, `Area DNA rate`, `Median distance (km)`, sorted by DNA rate.
- **Card:** `Suppressed area cells`, titled "Area cells hidden as small numbers".
- Subtitle: "Distance is straight line from the patient's postcode to the booked site. Drive time is an estimate
  unless the trust supplies journey times."

## 3. Before you share it

- Keep "synthetic data" in each page subtitle until real trust data is loaded.
- Accessibility:
  - Never let colour carry meaning alone. Risk bands are written as words.
  - Add alt text to each visual.
  - Check the tab order in the Selection pane.
- Publish to a workspace only with the trust's approval, once the data is real.
