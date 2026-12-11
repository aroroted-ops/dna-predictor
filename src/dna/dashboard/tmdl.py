"""Generate the Power BI semantic model as TMDL scripts.

    powerbi/model.tmdl            whole model: CSV tables, relationships, what-if parameters, DAX measures
    powerbi/measures_only.tmdl    just the parameters and measures (if you load the CSVs by hand)
    powerbi/measures.md           every measure with its DAX, for reading or copy-paste

Apply in Power BI Desktop: TMDL view -> new tab -> paste -> Apply. See powerbi/BUILD_GUIDE.md.
"""
from __future__ import annotations

import re
import uuid
from pathlib import Path

import pandas as pd

TEXT_COLS = {"treatment_function_code"}  # codes stay text even when they look numeric
DATE_COLS = {"appointment_date", "calendar_date", "month_start", "week_start", "clinic_date", "as_of", "incident_date",
             "performed_at", "requested_at", "trained_at"}

# what-if parameters: name, min, max, step, default, format
PARAMS = [
    ("Value per slot", 60, 200, 5, 120, "£#,0"),
    ("Call effect", 0, 0.5, 0.01, 0.25, "0%"),
    ("Reach rate", 0.3, 1, 0.05, 0.65, "0%"),
    ("Extra text effect", 0, 0.3, 0.01, 0.10, "0%"),
    ("Slot refill rate", 0, 1, 0.05, 0.60, "0%"),
    ("Attend share", 0, 1, 0.05, 0.60, "0%"),
    ("Minutes per call attempt", 2, 10, 0.5, 4, "0.0"),
    ("Call attempts", 1, 3, 0.1, 1.5, "0.0"),
    ("Staff cost per hour", 15, 35, 0.5, 21.6, "£#,0.00"),
    ("Annual licence", 0, 100000, 1000, 24000, "£#,0"),
    ("Implementation cost", 0, 100000, 5000, 30000, "£#,0"),
    ("Scale to DNAs per year", 0, 100000, 2500, 0, "#,0"),
]

F = "fact_appointment"
MEASURES = [
    # folder, name, expression, format
    ("1 Model", "Appointments", f"COUNTROWS({F})", "#,0"),
    ("1 Model", "Actual DNAs", f"SUM({F}[actual_dna])", "#,0"),
    ("1 Model", "Predicted DNAs", f"SUM({F}[risk_score])", "#,0"),
    ("1 Model", "Actual DNA rate", "DIVIDE([Actual DNAs], [Appointments])", "0.0%"),
    ("1 Model", "Predicted DNA rate", "DIVIDE([Predicted DNAs], [Appointments])", "0.0%"),
    ("1 Model", "Calibration gap (pts)", "([Predicted DNA rate] - [Actual DNA rate]) * 100", "+0.0;-0.0;0.0"),
    ("1 Model", "High-risk appointments", f'CALCULATE([Appointments], {F}[risk_band] = "High")', "#,0"),
    ("1 Model", "DNAs in High band", f'CALCULATE([Actual DNAs], {F}[risk_band] = "High")', "#,0"),
    ("1 Model", "Share of DNAs flagged High", "DIVIDE([DNAs in High band], [Actual DNAs])", "0%"),
    ("1 Model", "High band precision", "DIVIDE([DNAs in High band], [High-risk appointments])", "0%"),
    ("1 Model", "Lift vs random", "DIVIDE([High band precision], [Actual DNA rate])", "0.0x"),
    # value (recommended policy), annualised
    ("2 Value", "Days in period", f"DATEDIFF(MIN({F}[appointment_date]), MAX({F}[appointment_date]), DAY) + 1", "#,0"),
    ("2 Value", "Annualise", "DIVIDE(365, [Days in period])", "0.00"),
    ("2 Value", "Scale factor",
     "VAR target = [Scale to DNAs per year Value]\nVAR own = [Actual DNAs] * [Annualise]\nRETURN IF(target > 0, DIVIDE(target, own), 1)",
     "0.00"),
    ("2 Value", "Recovery share", "[Attend share Value] + (1 - [Attend share Value]) * [Slot refill rate Value]", "0%"),
    ("2 Value", "Cost per call", "[Call attempts Value] * [Minutes per call attempt Value] / 60 * [Staff cost per hour Value]",
     "£#,0.00"),
    ("2 Value", "Call effect on top of text", "[Reach rate Value] * [Call effect Value] * (1 - [Extra text effect Value])", "0.0%"),
    ("2 Value", "Break-even risk for a call",
     "DIVIDE([Cost per call], [Call effect on top of text] * [Recovery share] * [Value per slot Value])", "0.0%"),
    ("2 Value", "Appointments phoned",
     f'VAR be = [Break-even risk for a call]\nRETURN CALCULATE(COUNTROWS({F}), {F}[risk_band] = "High", {F}[risk_score] >= be)',
     "#,0"),
    ("2 Value", "DNAs among phoned",
     f'VAR be = [Break-even risk for a call]\nRETURN CALCULATE(SUM({F}[actual_dna]), {F}[risk_band] = "High", {F}[risk_score] >= be)',
     "#,0"),
    ("2 Value", "Appointments texted",
     f'CALCULATE(COUNTROWS({F}), {F}[risk_band] IN {{"High", "Medium"}}, {F}[has_mobile] = 1)', "#,0"),
    ("2 Value", "DNAs among texted",
     f'CALCULATE(SUM({F}[actual_dna]), {F}[risk_band] IN {{"High", "Medium"}}, {F}[has_mobile] = 1)', "#,0"),
    ("2 Value", "DNAs averted (period)",
     "[DNAs among phoned] * [Call effect on top of text] + [DNAs among texted] * [Extra text effect Value]", "#,0"),
    ("2 Value", "DNA rate after", "[Actual DNA rate] * (1 - DIVIDE([DNAs averted (period)], [Actual DNAs]))", "0.00%"),
    ("2 Value", "Annual DNAs", "[Actual DNAs] * [Annualise] * [Scale factor]", "#,0"),
    ("2 Value", "Annual DNAs averted", "[DNAs averted (period)] * [Annualise] * [Scale factor]", "#,0"),
    ("2 Value", "Annual slots recovered", "[Annual DNAs averted] * [Recovery share]", "#,0"),
    ("2 Value", "Average DNA slot minutes", f"CALCULATE(AVERAGE({F}[slot_minutes]), {F}[actual_dna] = 1)", "0.0"),
    ("2 Value", "Annual clinic hours recovered", "[Annual slots recovered] * [Average DNA slot minutes] / 60", "#,0"),
    ("2 Value", "Annual value recovered", "[Annual slots recovered] * [Value per slot Value]", "£#,0"),
    ("2 Value", "Annual calls", "[Appointments phoned] * [Annualise] * [Scale factor]", "#,0"),
    ("2 Value", "Annual staff hours on calls", "[Annual calls] * [Call attempts Value] * [Minutes per call attempt Value] / 60", "#,0"),
    ("2 Value", "Annual call cost", "[Annual calls] * [Cost per call]", "£#,0"),
    ("2 Value", "Annual texts", "[Appointments texted] * [Annualise] * [Scale factor]", "#,0"),
    ("2 Value", "Annual text cost", "MAX(0, [Annual texts] - 5000) * 0.0288", "£#,0"),
    ("2 Value", "Annual running cost", "[Annual call cost] + [Annual text cost] + [Annual licence Value]", "£#,0"),
    ("2 Value", "Annual net benefit", "[Annual value recovered] - [Annual running cost]", "£#,0;-£#,0"),
    ("2 Value", "ROI", "DIVIDE([Annual net benefit], [Annual running cost])", "0%;-0%"),
    ("2 Value", "Payback months",
     "IF([Annual net benefit] > 0, DIVIDE([Implementation cost Value], [Annual net benefit] / 12))", "0.0"),
    ("2 Value", "NPV 3 years",
     "VAR n = [Annual net benefit]\nRETURN -[Implementation cost Value] + n / 1.035 + n / 1.035 ^ 2 + n / 1.035 ^ 3",
     "£#,0;-£#,0"),
    ("2 Value", "DNAs reached by random calls", "[Appointments phoned] * [Actual DNA rate]", "#,0"),
    # operations
    ("3 Operations", "Upcoming appointments", "COUNTROWS(fact_upcoming)", "#,0"),
    ("3 Operations", "Upcoming High", 'CALCULATE(COUNTROWS(fact_upcoming), fact_upcoming[risk_band] = "High")', "#,0"),
    ("3 Operations", "Upcoming Medium", 'CALCULATE(COUNTROWS(fact_upcoming), fact_upcoming[risk_band] = "Medium")', "#,0"),
    ("3 Operations", "Expected DNAs (upcoming)", "SUM(fact_upcoming[risk_score])", "#,0.0"),
    ("3 Operations", "Calls logged",
     'CALCULATE(COUNTROWS(fact_actions), LEFT(fact_actions[action_type], 5) = "call_")', "#,0"),
    ("3 Operations", "Patients reached",
     'CALCULATE(COUNTROWS(fact_actions), LEFT(fact_actions[action_type], 5) = "call_", fact_actions[action_type] <> "call_no_answer")',
     "#,0"),
    ("3 Operations", "Reach rate (actual)", "DIVIDE([Patients reached], [Calls logged])", "0%"),
    ("3 Operations", "Slots released",
     'CALCULATE(COUNTROWS(fact_actions), fact_actions[action_type] IN {"call_rebooked", "call_cancelled"})', "#,0"),
    ("3 Operations", "Slots offered to waiting list",
     'CALCULATE(COUNTROWS(fact_actions), fact_actions[action_type] = "slot_offered")', "#,0"),
    ("3 Operations", "Extra reminders sent", "COUNTROWS(fact_reminders)", "#,0"),
    ("3 Operations", "Reminder delivery rate",
     'DIVIDE(CALCULATE(COUNTROWS(fact_reminders), fact_reminders[status] = "delivered"), [Extra reminders sent])', "0%"),
    ("3 Operations", "High-risk actioned",
     'DIVIDE(CALCULATE(DISTINCTCOUNT(fact_actions[appointment_id])), [Upcoming High])', "0%"),
    # clinic daily
    ("4 Clinics", "Booked (daily)", "SUM(fact_clinic_daily[booked])", "#,0"),
    ("4 Clinics", "DNAs (daily)", "SUM(fact_clinic_daily[dna])", "#,0"),
    ("4 Clinics", "DNA rate (daily)",
     "DIVIDE([DNAs (daily)], SUM(fact_clinic_daily[attended]) + [DNAs (daily)])", "0.0%"),
    ("4 Clinics", "Clinic minutes lost", "SUM(fact_clinic_daily[dna_minutes_lost])", "#,0"),
    ("4 Clinics", "Clinic hours lost", "[Clinic minutes lost] / 60", "#,0"),
    ("4 Clinics", "Cost of DNAs", "[DNAs (daily)] * [Value per slot Value]", "£#,0"),
    # where patients travel from (aggregated, small numbers suppressed)
    ("7 Location", "Area appointments", "SUM(fact_area[appointments])", "#,0"),
    ("7 Location", "Area DNAs (unsuppressed cells)", "SUM(fact_area[dnas])", "#,0"),
    ("7 Location", "Area DNA rate",
     "DIVIDE([Area DNAs (unsuppressed cells)], CALCULATE(SUM(fact_area[appointments]), fact_area[suppressed] = 0))",
     "0.0%"),
    ("7 Location", "Median distance (km)", "MEDIAN(fact_area[median_distance_km])", "0.0"),
    ("7 Location", "Suppressed area cells", "SUM(fact_area[suppressed])", "#,0"),
    ("7 Location", "DNA rate by distance band", "[Actual DNA rate]", "0.0%"),
    # value case (precomputed scenarios)
    ("5 Value case", "Scenario value", "SUM(roi_scenarios[value])", "#,0.00"),
]


def _id():
    return str(uuid.uuid4())


def _q(name: str) -> str:
    return name if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name) else "'" + name.replace("'", "''") + "'"


def _dtype(col: str, s: pd.Series) -> tuple[str, str, str | None]:
    """-> (tmdl dataType, M type, formatString)"""
    if col in TEXT_COLS:
        return "string", "type text", None
    if col in DATE_COLS:
        return "dateTime", "type date", "dd mmm yyyy"
    if pd.api.types.is_integer_dtype(s):
        return "int64", "Int64.Type", "#,0"
    if pd.api.types.is_float_dtype(s):
        return "double", "type number", None
    return "string", "type text", None


def _indent(text: str, tabs: int) -> str:
    return "\n".join("\t" * tabs + line for line in text.splitlines())


def table_tmdl(name: str, df: pd.DataFrame, hidden=()) -> str:
    lines = [f"\ttable {_q(name)}", f"\t\tlineageTag: {_id()}"]
    if name == "dim_date":
        lines.append("\t\tdataCategory: Time")
    lines.append("")
    mtypes = []
    for c in df.columns:
        dt, mt, fmt = _dtype(c, df[c])
        lines += [f"\t\tcolumn {_q(c)}", f"\t\t\tdataType: {dt}"]
        if fmt:
            lines.append(f"\t\t\tformatString: {fmt}")
        lines += [f"\t\t\tlineageTag: {_id()}", f"\t\t\tsummarizeBy: none", f"\t\t\tsourceColumn: {c}"]
        if c in hidden:
            lines.append("\t\t\tisHidden")
        if name == "dim_date" and c == "calendar_date":
            lines.append("\t\t\tisKey")
        lines.append("")
        mtypes.append(f'{{"{c}", {mt}}}')
    m = (f'let\n'
         f'    Source = Csv.Document(File.Contents(DataFolder & "{name}.csv"), [Delimiter = ",", Encoding = 65001, '
         f'QuoteStyle = QuoteStyle.Csv]),\n'
         f'    Promoted = Table.PromoteHeaders(Source, [PromoteAllScalars = true]),\n'
         f'    Typed = Table.TransformColumnTypes(Promoted, {{{", ".join(mtypes)}}}, "en-GB")\n'
         f'in\n'
         f'    Typed')
    lines += [f"\t\tpartition {_q(name)} = m", "\t\t\tmode: import", "\t\t\tsource =", _indent(m, 4), ""]
    return "\n".join(lines)


def params_tmdl() -> str:
    out = []
    for name, lo, hi, step, default, fmt in PARAMS:
        out += [f"\ttable {_q(name)}", f"\t\tlineageTag: {_id()}", "",
                f"\t\tmeasure {_q(name + ' Value')} = SELECTEDVALUE({_q(name)}[{name}], {default})",
                f"\t\t\tformatString: {fmt}", f"\t\t\tlineageTag: {_id()}", "",
                f"\t\tcolumn {_q(name)}", "\t\t\tdataType: double", f"\t\t\tformatString: {fmt}",
                f"\t\t\tlineageTag: {_id()}", "\t\t\tsummarizeBy: none", f"\t\t\tsourceColumn: [{name}]", "",
                f"\t\tpartition {_q(name)} = calculated", "\t\t\tmode: import",
                f'\t\t\tsource = SELECTCOLUMNS(GENERATESERIES({lo}, {hi}, {step}), "{name}", [Value])', ""]
    return "\n".join(out)


def measures_tmdl() -> str:
    out = ["\ttable _Measures", f"\t\tlineageTag: {_id()}", ""]
    for folder, name, expr, fmt in MEASURES:
        if "\n" in expr:
            out += [f"\t\tmeasure {_q(name)} =", _indent(expr, 4)]
        else:
            out.append(f"\t\tmeasure {_q(name)} = {expr}")
        out += [f"\t\t\tformatString: {fmt}", f"\t\t\tdisplayFolder: {folder}", f"\t\t\tlineageTag: {_id()}", ""]
    out += ["\t\tcolumn Placeholder", "\t\t\tdataType: string", "\t\t\tisHidden", f"\t\t\tlineageTag: {_id()}",
            "\t\t\tsummarizeBy: none", "\t\t\tsourceColumn: [Placeholder]", "",
            "\t\tpartition _Measures = calculated", "\t\t\tmode: import", '\t\t\tsource = ROW("Placeholder", BLANK())', ""]
    return "\n".join(out)


RELATIONSHIPS = [
    ("fact_appointment", "appointment_date", "dim_date", "calendar_date"),
    ("fact_appointment", "clinic_code", "dim_clinic", "clinic_code"),
    ("fact_clinic_daily", "clinic_date", "dim_date", "calendar_date"),
    ("fact_clinic_daily", "clinic_code", "dim_clinic", "clinic_code"),
    ("fact_upcoming", "appointment_date", "dim_date", "calendar_date"),
    ("fact_upcoming", "clinic_code", "dim_clinic", "clinic_code"),
    ("fact_actions", "appointment_id", "fact_upcoming", "appointment_id"),
    ("fact_reminders", "appointment_id", "fact_upcoming", "appointment_id"),
    ("fact_area", "site_code", "dim_site", "site_code"),
]


def write(data_dir: str | Path = "powerbi/data", out_dir: str | Path = "powerbi",
          data_folder_on_pc: str = r"C:\DNA\powerbi\data" + "\\") -> dict:
    data_dir, out_dir = Path(data_dir), Path(out_dir)
    tables = {p.stem: pd.read_csv(p, nrows=5000) for p in sorted(data_dir.glob("*.csv"))}
    head = ["createOrReplace", "",
            f'\texpression DataFolder = "{data_folder_on_pc}" meta [IsParameterQuery = true, Type = "Text", '
            f'IsParameterQueryRequired = true]',
            f"\t\tlineageTag: {_id()}", ""]
    body = [table_tmdl(n, df, hidden=("appointment_id",) if n.startswith("fact_") else ()) for n, df in tables.items()]
    rels = []
    for f, fc, t, tc in RELATIONSHIPS:
        if f in tables and t in tables:
            rels += [f"\trelationship {_id()}", f"\t\tfromColumn: {f}.{fc}", f"\t\ttoColumn: {t}.{tc}", ""]
    model = "\n".join(head + body + [params_tmdl(), measures_tmdl()] + rels)
    (out_dir / "model.tmdl").write_text(model, encoding="utf-8")
    (out_dir / "measures_only.tmdl").write_text("\n".join(["createOrReplace", "", params_tmdl(), measures_tmdl()]),
                                                encoding="utf-8")
    md = ["# DAX measures\n", "Generated from `src/dna/dashboard/tmdl.py`. What-if parameters: "
          + ", ".join(f"**{p[0]}** ({p[1]}–{p[2]}, default {p[4]})" for p in PARAMS) + ".\n"]
    for folder in dict.fromkeys(m[0] for m in MEASURES):
        md.append(f"## {folder[2:]}\n")
        for f_, name, expr, fmt in MEASURES:
            if f_ == folder:
                md.append(f"**{name}** (`{fmt}`)\n```dax\n{name} =\n{expr}\n```\n")
    (out_dir / "measures.md").write_text("\n".join(md), encoding="utf-8")
    return {"tables": list(tables), "measures": len(MEASURES), "parameters": len(PARAMS)}
