"""Load mart.dna_features and prepare it for modelling."""
from __future__ import annotations

import numpy as np
import pandas as pd

from dna.db import Warehouse

NUMERIC = [
    "age_at_appointment", "deprivation_decile", "distance_km", "has_mobile", "slot_minutes",
    "is_first_attendance", "lead_time_days", "day_of_week", "hour_of_day", "month",
    "prior_appointments", "prior_dnas", "prior_dna_rate", "prior_patient_cancellations",
    "days_since_last_appointment", "clinic_dna_rate_90d",
    "prior_late_seen", "prior_turned_away", "prior_avg_minutes_late",
]
CATEGORICAL = ["treatment_function_code", "site_code", "consultation_medium", "sex"]

# Production feature set. `sex` is excluded by default: it is a protected characteristic and
# adds almost nothing (see the ablation in the model report). `age_band` duplicates age.
# `ethnic_category` is NEVER a feature; it is kept only for the fairness audit.
DEFAULT_EXCLUDE = ["sex"]

# Columns used to slice the fairness audit (none needs to be a model input)
ETHNIC_GROUPS = {**{c: "White" for c in "ABC"}, **{c: "Mixed" for c in "DEFG"},
                 **{c: "Asian" for c in "HJKL"}, **{c: "Black" for c in "MNP"},
                 **{c: "Other" for c in "RS"}, "Z": "Not stated"}


def feature_list(exclude: list[str] | None = None) -> tuple[list[str], list[str]]:
    ex = set(DEFAULT_EXCLUDE if exclude is None else exclude)
    return [c for c in NUMERIC if c not in ex], [c for c in CATEGORICAL if c not in ex]


def load(db_url: str, extra_dbs: list[str] | None = None, split_quantiles=(0.70, 0.85)) -> pd.DataFrame:
    """Feature table from the main warehouse, optionally pooled with other warehouses.

    When pooling, each source keeps its own patient histories (they were built in its own ETL), and the
    train/valid/test split is recomputed by date within each source, so each source's latest 15% is test.
    The main warehouse keeps exactly the split it had before.
    """
    frames = []
    for i, url in enumerate([db_url] + list(extra_dbs or [])):
        f = Warehouse(url).read("mart", "dna_features")
        if f.empty:
            raise RuntimeError(f"mart.dna_features is empty in {url}. Run the pipeline first.")
        frames.append(f.assign(source=("main" if i == 0 else url.split("///")[-1])))
    df = prepare(pd.concat(frames, ignore_index=True))
    if extra_dbs:  # split each source by its own dates, so every source has a train, valid and latest test period
        keep = df["exclude_from_training"].fillna(0).astype(int).eq(0) if "exclude_from_training" in df \
            else pd.Series(True, index=df.index)
        for src, g in df.groupby("source"):
            q1, q2 = g.loc[keep[g.index], "appointment_datetime"].quantile(list(split_quantiles))
            df.loc[g.index, "dataset_split"] = np.select(
                [g["appointment_datetime"] <= q1, g["appointment_datetime"] <= q2], ["train", "valid"], "test")
    return df


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["appointment_datetime"] = pd.to_datetime(df["appointment_datetime"])
    for c in NUMERIC:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    for c in CATEGORICAL:
        df[c] = df[c].astype(str).fillna("Unknown")
    if "target_dna" in df:  # absent when scoring upcoming appointments
        df["target_dna"] = pd.to_numeric(df["target_dna"]).astype(int)
    # audit groupings
    df["deprivation_quintile"] = pd.cut(df["deprivation_decile"], [0, 2, 4, 6, 8, 10],
                                        labels=["Q1 most deprived", "Q2", "Q3", "Q4", "Q5 least deprived"]
                                        ).astype(object).fillna("Unknown")
    df["ethnic_group"] = df["ethnic_category"].map(ETHNIC_GROUPS).fillna("Unknown")
    df["age_band"] = df["age_band"].fillna("Unknown")
    df["sex_group"] = df["sex"].map({"M": "Male", "F": "Female"}).fillna("Unknown/other")
    return df


def to_lgb_frame(df: pd.DataFrame, num: list[str], cat: list[str], categories: dict | None = None):
    """Numeric + pandas-categorical frame for LightGBM. Pass `categories` from training at scoring time."""
    X = df[num + cat].copy()
    categories = categories or {c: sorted(df[c].dropna().unique().tolist()) for c in cat}
    for c in cat:
        X[c] = pd.Categorical(X[c], categories=categories[c])
    return X, categories
