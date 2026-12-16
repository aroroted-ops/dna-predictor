"""Warehouse schema: one definition, rendered for SQLite, SQL Server and PostgreSQL.

Layers
    raw    landing tables, every column text, exactly as the source sent it
    clean  typed, de-duplicated, validated, standardised to NHS codes
    mart   model-ready and reporting tables
    ref    reference/lookup data
    app    live scores of upcoming appointments, staff actions, reminder log (Phase 4)
    audit  pipeline runs, data quality results, quarantined (rejected) rows

On SQLite (no schemas) tables are named <layer>_<table>, e.g. clean_appointments.
On SQL Server / PostgreSQL they live in schemas, e.g. clean.appointments.
"""
from __future__ import annotations

# generic type -> per-dialect type
TYPES = {
    "sqlite": {"id": "TEXT", "code": "TEXT", "text": "TEXT", "long": "TEXT", "int": "INTEGER",
               "real": "REAL", "date": "TEXT", "datetime": "TEXT", "flag": "INTEGER"},
    "mssql": {"id": "NVARCHAR(40)", "code": "NVARCHAR(20)", "text": "NVARCHAR(200)", "long": "NVARCHAR(MAX)",
              "int": "INT", "real": "FLOAT", "date": "DATE", "datetime": "DATETIME2(0)", "flag": "BIT"},
    "postgresql": {"id": "VARCHAR(40)", "code": "VARCHAR(20)", "text": "VARCHAR(200)", "long": "TEXT",
                   "int": "INTEGER", "real": "DOUBLE PRECISION", "date": "DATE", "datetime": "TIMESTAMP",
                   "flag": "SMALLINT"},
}

RAW_META = [("load_batch_id", "id"), ("source_file", "text"), ("loaded_at", "datetime")]

# (layer, table): {"columns": [(name, type, nullable)], "pk": [...], "indexes": [[...]]}
TABLES: dict[tuple[str, str], dict] = {
    # ---------------- RAW (all text, as received) ----------------
    ("raw", "patients"): {"columns": [(c, "text", True) for c in [
        "local_patient_id", "nhs_number", "date_of_birth", "sex", "postcode", "deprivation_decile",
        "ethnic_category", "has_mobile", "distance_km"]]},
    ("raw", "clinics"): {"columns": [(c, "text", True) for c in [
        "clinic_code", "clinic_name", "treatment_function_code", "specialty_name", "site_code", "site_name",
        "slot_minutes"]]},
    ("raw", "appointments"): {"columns": [(c, "text", True) for c in [
        "appointment_id", "local_patient_id", "nhs_number", "clinic_code", "appointment_date", "appointment_time",
        "booking_date", "attendance_status", "first_attendance", "consultation_medium", "cancellation_date",
        "extract_timestamp"]]},
    ("raw", "reminders"): {"columns": [(c, "text", True) for c in [
        "appointment_id", "sent_datetime", "channel", "delivery_status"]]},
    ("raw", "sites"): {"columns": [(c, "text", True) for c in ["site_code", "site_name", "postcode"]]},
    ("raw", "arrivals"): {"columns": [(c, "text", True) for c in ["appointment_id", "arrival_datetime", "seen_datetime"]]},

    # ---------------- REF ----------------
    ("ref", "known_incidents"): {"columns": [
        ("incident_date", "date", False), ("clinic_code", "code", True), ("incident_type", "code", False),
        ("description", "long", True), ("exclude_from_training", "flag", False)]},
    ("ref", "travel_times"): {"columns": [
        ("postcode_district", "code", False), ("site_code", "code", False), ("drive_minutes", "real", True),
        ("public_transport_minutes", "real", True)], "pk": ["postcode_district", "site_code"]},
    ("ref", "attendance_codes"): {"columns": [
        ("attendance_code", "code", False), ("description", "text", False), ("outcome_group", "code", False),
        ("counts_as_dna", "flag", False)], "pk": ["attendance_code"]},

    # ---------------- CLEAN ----------------
    ("clean", "patients"): {"columns": [
        ("patient_id", "id", False), ("nhs_number", "code", True), ("nhs_number_valid", "flag", False),
        ("date_of_birth", "date", True), ("sex", "code", False), ("postcode", "code", True),
        ("postcode_district", "code", True), ("deprivation_decile", "int", True), ("ethnic_category", "code", True),
        ("has_mobile", "flag", True), ("distance_km", "real", True),
        # location from the postcode lookup (postcode centroid, same sensitivity as the postcode itself)
        ("latitude", "real", True), ("longitude", "real", True), ("lsoa_code", "code", True),
        ("deprivation_source", "code", True)], "pk": ["patient_id"]},
    ("clean", "sites"): {"columns": [
        ("site_code", "code", False), ("site_name", "text", True), ("postcode", "code", True)], "pk": ["site_code"]},
    ("clean", "clinics"): {"columns": [
        ("clinic_code", "code", False), ("clinic_name", "text", True), ("treatment_function_code", "code", False),
        ("specialty_name", "text", True), ("site_code", "code", True), ("site_name", "text", True),
        ("slot_minutes", "int", True), ("site_postcode", "code", True), ("site_latitude", "real", True),
        ("site_longitude", "real", True)], "pk": ["clinic_code"]},
    ("clean", "appointments"): {"columns": [
        ("appointment_id", "id", False), ("patient_id", "id", False), ("clinic_code", "code", False),
        ("appointment_datetime", "datetime", False), ("booking_date", "date", False),
        ("cancellation_date", "date", True), ("attendance_code", "code", False), ("outcome_group", "code", False),
        ("is_first_attendance", "flag", False), ("consultation_medium", "code", False),
        ("lead_time_days", "int", False), ("is_dna", "flag", False), ("is_attended", "flag", False),
        ("is_cancelled", "flag", False), ("cancelled_by", "code", True), ("extract_timestamp", "datetime", True),
        # from the optional arrivals feed (check-in kiosk / reception): minutes after the slot start
        ("arrival_datetime", "datetime", True), ("seen_datetime", "datetime", True), ("minutes_late", "real", True)],
        "pk": ["appointment_id"],
        "indexes": [["patient_id", "appointment_datetime"], ["clinic_code", "appointment_datetime"]]},
    ("clean", "reminders"): {"columns": [
        ("appointment_id", "id", False), ("sent_datetime", "datetime", False), ("channel", "code", True),
        ("delivery_status", "code", True)], "indexes": [["appointment_id"]]},

    # ---------------- MART ----------------
    ("mart", "dna_features"): {"columns": [
        ("appointment_id", "id", False), ("patient_id", "id", False), ("appointment_datetime", "datetime", False),
        ("prediction_cutoff", "date", False), ("dataset_split", "code", False), ("target_dna", "flag", False),
        # features (known at prediction time)
        ("age_at_appointment", "int", True), ("age_band", "code", True), ("sex", "code", True),
        ("deprivation_decile", "int", True), ("distance_km", "real", True), ("has_mobile", "flag", True),
        ("treatment_function_code", "code", False), ("site_code", "code", True), ("slot_minutes", "int", True),
        ("is_first_attendance", "flag", False), ("consultation_medium", "code", False),
        ("lead_time_days", "int", False), ("day_of_week", "int", False), ("hour_of_day", "int", False),
        ("month", "int", False), ("prior_appointments", "int", False), ("prior_dnas", "int", False),
        ("prior_late_seen", "int", True), ("prior_turned_away", "int", True), ("prior_avg_minutes_late", "real", True),
        ("prior_dna_rate", "real", False), ("prior_patient_cancellations", "int", False),
        ("days_since_last_appointment", "int", True), ("clinic_dna_rate_90d", "real", True),
        # context only, NOT model features
        ("clinic_code", "code", False), ("reminder_delivered", "flag", False), ("ethnic_category", "code", True),
        ("distance_source", "code", True), ("travel_minutes", "real", True), ("public_transport_minutes", "real", True),
        ("postcode_district", "code", True),
        # set when the appointment falls in a detected/known incident (snow day, outage...): never trained on
        ("exclude_from_training", "flag", False), ("exclusion_reason", "text", True)],
        "pk": ["appointment_id"], "indexes": [["dataset_split"]]},
    ("mart", "daily_incidents"): {"columns": [
        ("incident_date", "date", False), ("clinic_code", "code", True), ("incident_type", "code", False),
        ("metric", "text", False), ("value", "real", True), ("baseline", "real", True), ("appointments", "int", True),
        ("excludes_from_training", "flag", False), ("source", "code", False), ("detail", "long", True)],
        "indexes": [["incident_date"]]},
    ("mart", "clinic_daily"): {"columns": [
        ("clinic_code", "code", False), ("clinic_date", "date", False), ("treatment_function_code", "code", False),
        ("site_code", "code", True), ("booked", "int", False), ("attended", "int", False), ("dna", "int", False),
        ("cancelled_patient", "int", False), ("cancelled_provider", "int", False), ("dna_rate", "real", True),
        ("dna_minutes_lost", "int", False), ("dna_cost_gbp", "real", False)],
        "pk": ["clinic_code", "clinic_date"]},

    ("mart", "dna_predictions"): {"columns": [
        ("appointment_id", "id", False), ("model_version", "id", False), ("scored_at", "datetime", False),
        ("dataset_split", "code", True), ("risk_score", "real", False), ("risk_band", "code", False),
        ("flagged", "flag", False), ("suggested_action", "text", True), ("reason_1", "text", True),
        ("reason_2", "text", True), ("reason_3", "text", True), ("reason_text", "long", True),
        ("actual_dna", "flag", True)],
        "pk": ["appointment_id", "model_version"], "indexes": [["model_version", "risk_band"]]},
    ("mart", "fairness_metrics"): {"columns": [
        ("model_version", "id", False), ("dimension", "text", False), ("group_name", "text", False),
        ("n", "int", False), ("dnas", "int", False), ("dna_rate", "real", True), ("mean_risk", "real", True),
        ("flag_rate", "real", True), ("recall", "real", True), ("fpr", "real", True),
        ("precision", "real", True), ("auc", "real", True), ("calib_ratio", "real", True),
        ("recall_ratio", "real", True), ("fpr_ratio", "real", True), ("reference_group", "text", True),
        ("status", "text", False)], "indexes": [["model_version"]]},

    # ---------------- APP (Phase 4: live scoring, staff actions, reminders) ----------------
    ("app", "upcoming_scores"): {"columns": [
        ("appointment_id", "id", False), ("scored_at", "datetime", False), ("as_of", "date", False),
        ("model_version", "id", False), ("appointment_datetime", "datetime", False), ("clinic_code", "code", False),
        ("patient_id", "id", False), ("risk_score", "real", False), ("risk_band", "code", False),
        ("suggested_action", "text", True), ("reason_1", "text", True), ("reason_2", "text", True),
        ("reason_3", "text", True), ("reason_text", "long", True), ("distance_km", "real", True),
        ("distance_source", "code", True), ("travel_minutes", "real", True), ("public_transport_minutes", "real", True)],
        "pk": ["appointment_id", "as_of"], "indexes": [["as_of", "clinic_code"]]},
    ("app", "actions"): {"columns": [
        ("action_id", "id", False), ("appointment_id", "id", False), ("action_type", "code", False),
        ("note", "long", True), ("performed_by", "text", True), ("performed_at", "datetime", False),
        ("risk_score_at_action", "real", True), ("model_version", "id", True)],
        "pk": ["action_id"], "indexes": [["appointment_id"]]},
    ("app", "reminder_log"): {"columns": [
        ("reminder_id", "id", False), ("appointment_id", "id", False), ("channel", "code", False),
        ("template_key", "code", False), ("recipient_masked", "text", True), ("provider", "code", False),
        ("provider_reference", "text", True), ("status", "code", False), ("message_preview", "long", True),
        ("requested_by", "text", True), ("requested_at", "datetime", False), ("error", "long", True)],
        "pk": ["reminder_id"], "indexes": [["appointment_id"]]},

    # ---------------- AUDIT ----------------
    ("audit", "model_runs"): {"columns": [
        ("model_version", "id", False), ("trained_at", "datetime", False), ("algorithm", "text", False),
        ("features", "long", False), ("params", "long", True), ("threshold", "real", False),
        ("flag_share", "real", False), ("test_roc_auc", "real", True), ("test_pr_auc", "real", True),
        ("test_brier", "real", True), ("test_recall", "real", True), ("test_precision", "real", True),
        ("baseline_roc_auc", "real", True), ("fairness_review_count", "int", True),
        ("artifact_path", "text", True)], "pk": ["model_version"]},
    ("audit", "pipeline_runs"): {"columns": [
        ("run_id", "id", False), ("started_at", "datetime", False), ("finished_at", "datetime", True),
        ("status", "code", False), ("source_mapping", "text", True), ("rows_raw", "int", True),
        ("rows_clean", "int", True), ("rows_rejected", "int", True), ("rows_mart", "int", True),
        ("message", "long", True)], "pk": ["run_id"]},
    ("audit", "dq_results"): {"columns": [
        ("run_id", "id", False), ("table_name", "text", False), ("check_name", "text", False),
        ("dimension", "code", False), ("action", "code", False), ("rows_checked", "int", False),
        ("rows_failed", "int", False), ("fail_rate", "real", False), ("threshold", "real", False),
        ("status", "code", False), ("detail", "long", True)], "indexes": [["run_id"]]},
    ("audit", "dq_rejects"): {"columns": [
        ("run_id", "id", False), ("table_name", "text", False), ("record_key", "text", True),
        ("check_name", "text", False), ("action", "code", True), ("raw_record", "long", True)],
        "indexes": [["run_id", "table_name"], ["record_key"]]},
}

LAYERS = ["raw", "ref", "clean", "mart", "app", "audit"]


def table_name(dialect: str, layer: str, name: str) -> str:
    """Only tables defined in TABLES can be named, so SQL built from this never carries outside input."""
    if (layer, name) not in TABLES:
        raise ValueError(f"unknown table {layer}.{name}")
    return f"{layer}_{name}" if dialect == "sqlite" else f"{layer}.{name}"


def columns(layer: str, name: str) -> list[str]:
    cols = [c[0] for c in TABLES[(layer, name)]["columns"]]
    return cols + [c[0] for c in RAW_META] if layer == "raw" else cols


def render_ddl(dialect: str) -> str:
    t = TYPES[dialect]
    go = "\nGO\n" if dialect == "mssql" else "\n"
    out = [f"-- DNA predictor warehouse schema ({dialect}). Generated by dna.schema; edit schema.py, not this file.\n"]
    if dialect == "mssql":
        for layer in LAYERS:
            out.append(f"IF NOT EXISTS (SELECT 1 FROM sys.schemas WHERE name = '{layer}') EXEC('CREATE SCHEMA {layer}');{go}")  # DDL from the code-defined schema, no outside input  # nosec B608
    elif dialect == "postgresql":
        out += [f"CREATE SCHEMA IF NOT EXISTS {layer};" for layer in LAYERS]
        out.append("")
    for (layer, name), spec in TABLES.items():
        fq = table_name(dialect, layer, name)
        cols = list(spec["columns"]) + ([(c, ty, True) for c, ty in RAW_META] if layer == "raw" else [])
        lines = [f"    {c} {t[ty]}{'' if null else ' NOT NULL'}" for c, ty, null in cols]
        if spec.get("pk"):
            lines.append(f"    CONSTRAINT pk_{layer}_{name} PRIMARY KEY ({', '.join(spec['pk'])})")
        body = ",\n".join(lines)
        if dialect == "mssql":
            out.append(f"IF OBJECT_ID('{fq}', 'U') IS NULL\nCREATE TABLE {fq} (\n{body}\n);{go}")
        else:
            out.append(f"CREATE TABLE IF NOT EXISTS {fq} (\n{body}\n);\n")
        for i, idx in enumerate(spec.get("indexes", [])):
            ix = f"ix_{layer}_{name}_{i}"
            if dialect == "mssql":
                out.append(f"IF NOT EXISTS (SELECT 1 FROM sys.indexes WHERE name = '{ix}')\n"  # DDL from the code-defined schema, no outside input  # nosec B608
                           f"CREATE INDEX {ix} ON {fq} ({', '.join(idx)});{go}")
            else:
                out.append(f"CREATE INDEX IF NOT EXISTS {ix} ON {fq} ({', '.join(idx)});\n")
    return "\n".join(out)


REF_ATTENDANCE = [
    ("5", "Attended on time or before the professional was ready", "attended", 0),
    ("6", "Arrived late but was seen", "attended", 0),
    ("7", "Arrived late and could not be seen", "dna", 1),
    ("2", "Appointment cancelled by, or on behalf of, the patient", "cancelled", 0),
    ("3", "Did not attend, no advance warning given", "dna", 1),
    ("4", "Appointment cancelled or postponed by the health care provider", "cancelled", 0),
    ("0", "Not applicable - appointment occurs in the future", "booked", 0),
]


if __name__ == "__main__":
    from pathlib import Path
    sql_dir = Path(__file__).resolve().parents[2] / "sql"
    sql_dir.mkdir(exist_ok=True)
    for d in TYPES:
        (sql_dir / f"schema_{d}.sql").write_text(render_ddl(d), encoding="utf-8")
        print("wrote", sql_dir / f"schema_{d}.sql")
