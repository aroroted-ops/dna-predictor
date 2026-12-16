"""ETL orchestration: extract -> raw -> clean -> mart, with audit and DQ reporting.

    python run_pipeline.py etl --source data/raw --mapping mappings/synthetic.json

Each run is a full refresh of the raw, clean and mart layers (fine for the
demonstrator; switch to incremental loads keyed on extract_timestamp when a
trust sends daily feeds). Audit tables are append-only, so run history,
DQ results and quarantined rows are kept across runs.
"""
from __future__ import annotations

import time
import uuid
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import pandas as pd

from dna import extract as ex
from dna import features as ft
from dna import geo
from dna import incidents as inc
from dna import transform as tr
from dna.db import Warehouse
from dna.dq import DQLog


@dataclass
class Config:
    source_dir: str = "data/raw"
    mapping_path: str = "mappings/synthetic.json"
    db_url: str = "sqlite:///data/dna_warehouse.db"
    report_dir: str = "reports"
    prediction_horizon_days: int = 7
    # Planning assumption only: replace with the trust's own outpatient reference cost.
    cost_per_dna_gbp: float = 160.0
    force: bool = False  # continue (and load) even if a DQ check FAILs


class DataQualityError(Exception):
    pass


def run(cfg: Config, log=print) -> dict:
    t0 = time.time()
    run_id = datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
    wh = Warehouse(cfg.db_url)
    wh.init_schema()
    mapping = ex.load_mapping(cfg.mapping_path)
    maps = mapping.get("value_maps", {})
    dfmt = mapping.get("date_formats", ["%Y-%m-%d"])
    dtfmt = mapping.get("datetime_formats", ["%Y-%m-%d %H:%M:%S"])
    dq = DQLog(run_id)
    audit = dict(run_id=run_id, started_at=pd.Timestamp.now().floor("s"), finished_at=None, status="RUNNING",
                 source_mapping=mapping.get("name"), rows_raw=None, rows_clean=None, rows_rejected=None,
                 rows_mart=None, message=None)
    wh.write(pd.DataFrame([audit]), "audit", "pipeline_runs")
    log(f"run {run_id} | db={wh.dialect} | mapping={mapping.get('name')}")

    try:
        # ---------------- extract -> raw ----------------
        raw = ex.extract(cfg.source_dir, mapping, batch_id=run_id)
        for entity, df in raw.items():
            wh.replace(df, "raw", entity)
            log(f"  raw.{entity:<13} {len(df):>9,} rows")
        audit["rows_raw"] = int(sum(len(d) for d in raw.values()))

        # ---------------- raw -> clean ----------------
        as_of = pd.Timestamp.now().normalize()
        clinics = tr.clean_clinics(raw["clinics"], dq, maps)
        patients = tr.clean_patients(raw["patients"], dq, maps, dfmt, as_of)
        appts = tr.clean_appointments(raw["appointments"], dq, maps, dfmt, dtfmt, clinics, patients)

        # ---------------- location (optional: needs a postcode lookup) ----------------
        g = mapping.get("geo", {})
        sites = tr.clean_sites(raw["sites"], dq, clinics) if len(raw.get("sites", [])) else None
        lookup, travel = None, None
        lp = geo.resolve(g.get("postcode_lookup"), cfg.source_dir)
        if lp is not None and lp.exists():
            wanted = set(patients["postcode"].dropna()) | (set(sites["postcode"].dropna()) if sites is not None else set())
            lookup = geo.load_postcode_lookup(lp, wanted)
            log(f"  postcode lookup      {len(lookup):>9,} of {len(wanted):,} postcodes found ({lp.name})")
        elif lp is not None:
            log(f"  postcode lookup      not found ({lp}); using the extract's distance figures")
        patients, clinics = tr.add_geography(patients, clinics, sites, lookup, dq,
                                             fill_deprivation=g.get("fill_deprivation_from_postcode", True))
        tp = geo.resolve(g.get("travel_times"), cfg.source_dir)
        if tp is not None and tp.exists():
            travel = geo.load_travel_times(tp)
            log(f"  travel times         {len(travel):>9,} district-site pairs ({tp.name})")
        reminders = tr.clean_reminders(raw["reminders"], dq, dtfmt, appts)
        appts = tr.add_arrivals(appts, raw.get("arrivals"), dq, dtfmt, clinics)
        if appts["minutes_late"].notna().any():
            log(f"  arrivals             {int(appts['minutes_late'].notna().sum()):>9,} visits with a check-in time")

        fails = dq.failures()
        if len(fails) and not cfg.force:
            raise DataQualityError("DQ checks failed:\n" + fails[["table_name", "check_name", "fail_rate",
                                                                  "threshold", "detail"]].to_string(index=False))

        clean = {"clinics": clinics, "patients": patients, "appointments": appts, "reminders": reminders}
        if sites is not None:
            clean["sites"] = sites
        wh.replace(travel if travel is not None else pd.DataFrame(
            columns=["postcode_district", "site_code", "drive_minutes", "public_transport_minutes"]), "ref", "travel_times")
        for name, df in clean.items():
            wh.replace(df, "clean", name)
            log(f"  clean.{name:<12} {len(df):>9,} rows")
        audit["rows_clean"] = int(sum(len(d) for d in clean.values()))

        # ---------------- clean -> mart ----------------
        known = wh.read("ref", "known_incidents")
        incidents = inc.detect(appts, dq.extra.get("missing_outcome_days"), known)
        wh.replace(incidents.assign(incident_date=incidents["incident_date"].dt.normalize()), "mart", "daily_incidents")
        for _, r in incidents.iterrows():
            log(f"  incident {r.incident_date:%Y-%m-%d} {r.clinic_code if isinstance(r.clinic_code, str) else 'trust-wide'}: {r.incident_type} ({r.detail})")
        feats = ft.build_dna_features(appts, patients, clinics, reminders, cfg.prediction_horizon_days,
                                      exclusions=inc.exclusion_flags(appts, incidents), travel=travel)
        daily = ft.build_clinic_daily(appts, clinics, cfg.cost_per_dna_gbp)
        dq.metric(table="mart.dna_features", name="no history after prediction cutoff (leakage guard)",
                  value=float((feats["days_since_last_appointment"].dropna() < 0).sum()), low=0, high=0,
                  dimension="consistency")
        dq.metric(table="mart.dna_features", name="every split has rows",
                  value=float(feats["dataset_split"].nunique()), low=3, high=3, dimension="completeness")
        wh.replace(feats, "mart", "dna_features")
        wh.replace(daily, "mart", "clinic_daily")
        log(f"  mart.dna_features    {len(feats):>9,} rows (DNA rate {feats['target_dna'].mean():.2%}; "
            f"{int(feats['exclude_from_training'].sum()):,} excluded from training by incidents)")
        log(f"  mart.clinic_daily    {len(daily):>9,} rows")
        src = feats["distance_source"].value_counts(normalize=True)
        log(f"  distance per appointment: {src.get('postcode', 0):.1%} from postcodes, "
            f"{src.get('extract', 0):.1%} from the extract, {1 - src.sum():.1%} unknown")
        audit["rows_mart"] = len(feats)
        audit["status"] = "SUCCESS" if not len(dq.failures()) else "SUCCESS_FORCED"
    except Exception as e:
        audit["status"] = "FAILED"
        audit["message"] = str(e)[:4000]
        raise
    finally:
        rej = dq.rejects_df()
        audit["rows_rejected"] = int((rej["action"] == "reject").sum()) if len(rej) else 0
        audit["finished_at"] = pd.Timestamp.now().floor("s")
        if dq.results:
            wh.write(dq.results_df(), "audit", "dq_results")
        if len(rej):
            wh.write(rej, "audit", "dq_rejects")
        wh.execute(f"DELETE FROM {wh.fq('audit', 'pipeline_runs')} WHERE run_id = :r", r=run_id)  # table name from fq() allow-list; values are bound parameters  # nosec B608
        wh.write(pd.DataFrame([audit]), "audit", "pipeline_runs")

        Path(cfg.report_dir).mkdir(parents=True, exist_ok=True)
        report = Path(cfg.report_dir) / f"dq_report_{run_id}.md"
        header = (f"Run `{run_id}` | status **{audit['status']}** | mapping `{mapping.get('name')}` | "
                  f"rows raw {audit['rows_raw'] or 0:,} → clean {audit['rows_clean'] or 0:,} | "
                  f"quarantined {audit['rows_rejected']:,} (plus {len(rej) - audit['rows_rejected']:,} fixed/flagged rows "
                  f"logged in audit.dq_rejects) | {time.time() - t0:.0f}s")
        report.write_text(dq.report_markdown(header), encoding="utf-8")
        log(f"  {audit['status']} in {time.time() - t0:.1f}s | {audit['rows_rejected']:,} rows quarantined, "
            f"{len(rej) - audit['rows_rejected']:,} fixed/flagged rows logged | report: {report}")
    return audit
