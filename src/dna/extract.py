"""Extract: read source files using a trust mapping and return canonical raw tables.

Everything stays as text at this stage. The mapping file is the only thing that
changes when a new trust's data drops in.
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import pandas as pd


class MappingError(Exception):
    pass


def load_mapping(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def extract(source_dir: str | Path, mapping: dict, batch_id: str) -> dict[str, pd.DataFrame]:
    source_dir = Path(source_dir)
    csv = mapping.get("csv", {})
    loaded_at = datetime.now().replace(microsecond=0)
    out: dict[str, pd.DataFrame] = {}

    for entity, spec in mapping["sources"].items():
        path = source_dir / spec["file"]
        col_map: dict = spec["columns"]
        if not path.exists():
            if spec.get("required", True):
                raise MappingError(f"Required source file missing: {path}")
            out[entity] = pd.DataFrame(columns=list(col_map))
            continue

        df = pd.read_csv(path, dtype=str, keep_default_na=False, sep=csv.get("delimiter", ","),
                         encoding=csv.get("encoding", "utf-8"))
        df.columns = [c.strip() for c in df.columns]
        wanted = {src: canon for canon, src in col_map.items() if src}
        missing = [src for src in wanted if src not in df.columns]
        if missing:
            raise MappingError(f"{spec['file']}: columns in mapping but not in file: {missing}. "
                               f"File has: {list(df.columns)}")
        df = df[list(wanted)].rename(columns=wanted)
        for canon, src in col_map.items():  # fields this trust does not supply
            if not src:
                df[canon] = ""
        df = df.apply(lambda s: s.str.strip())
        df["load_batch_id"] = batch_id
        df["source_file"] = spec["file"]
        df["loaded_at"] = loaded_at
        out[entity] = df
    return out
