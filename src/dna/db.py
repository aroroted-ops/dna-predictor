"""Thin database layer so the same pipeline runs on SQLite, SQL Server or PostgreSQL.

Connection URL examples
    sqlite:///data/dna_warehouse.db                                   (default, no install)
    mssql+pyodbc://@localhost/DNA?driver=ODBC+Driver+18+for+SQL+Server&trusted_connection=yes&TrustServerCertificate=yes
    postgresql+psycopg2://user:password@localhost:5432/dna
"""
from __future__ import annotations

import pandas as pd
from sqlalchemy import create_engine, inspect, text

from dna import schema


class Warehouse:
    def __init__(self, url: str):
        kwargs = {"fast_executemany": True} if url.startswith("mssql") else {}
        self.engine = create_engine(url, **kwargs)
        self.dialect = self.engine.dialect.name  # sqlite | mssql | postgresql

    # ---- naming ----
    def _loc(self, layer: str, name: str):
        return (None, f"{layer}_{name}") if self.dialect == "sqlite" else (layer, name)

    def fq(self, layer: str, name: str) -> str:
        return schema.table_name(self.dialect, layer, name)

    # ---- DDL ----
    def init_schema(self) -> None:
        ddl = schema.render_ddl(self.dialect)
        stmts = ddl.split("\nGO\n") if self.dialect == "mssql" else ddl.split(";\n")
        with self.engine.begin() as con:
            for s in stmts:
                body = "\n".join(l for l in s.splitlines() if not l.strip().startswith("--")).strip()
                if body:
                    con.execute(text(body))
        self._add_missing_columns()
        # reference data
        self.truncate("ref", "attendance_codes")
        self.write(pd.DataFrame(schema.REF_ATTENDANCE, columns=schema.columns("ref", "attendance_codes")),
                   "ref", "attendance_codes")

    def _add_missing_columns(self) -> None:
        """Older databases: add any column the schema now defines (never drops or alters)."""
        insp = inspect(self.engine)
        t = schema.TYPES[self.dialect]
        with self.engine.begin() as con:
            for (layer, name), spec in schema.TABLES.items():
                sch, tbl = self._loc(layer, name)
                have = {c["name"] for c in insp.get_columns(tbl, schema=sch)}
                cols = list(spec["columns"]) + ([(c, ty, True) for c, ty in schema.RAW_META] if layer == "raw" else [])
                for c, ty, _ in cols:
                    if c not in have:
                        add = "ADD" if self.dialect == "mssql" else "ADD COLUMN"
                        con.execute(text(f"ALTER TABLE {self.fq(layer, name)} {add} {c} {t[ty]}"))

    # ---- DML ----
    def truncate(self, layer: str, name: str) -> None:
        with self.engine.begin() as con:
            con.execute(text(f"DELETE FROM {self.fq(layer, name)}"))  # fq() allow-list  # nosec B608

    def write(self, df: pd.DataFrame, layer: str, name: str) -> int:
        """Append rows to an existing table, keeping only the columns the table defines."""
        cols = schema.columns(layer, name)
        out = df.reindex(columns=cols).copy()
        for c in out.columns:
            if pd.api.types.is_datetime64_any_dtype(out[c]):
                out[c] = out[c].dt.strftime("%Y-%m-%d %H:%M:%S") if self.dialect == "sqlite" else out[c]
            elif pd.api.types.is_bool_dtype(out[c]):
                out[c] = out[c].astype(int)
        out = out.astype(object).where(out.notna(), None)
        sch, tbl = self._loc(layer, name)
        out.to_sql(tbl, self.engine, schema=sch, if_exists="append", index=False,
                   chunksize=5_000 if self.dialect == "sqlite" else 2_000)
        return len(out)

    def replace(self, df: pd.DataFrame, layer: str, name: str) -> int:
        self.truncate(layer, name)
        return self.write(df, layer, name)

    def read(self, layer: str, name: str) -> pd.DataFrame:
        return pd.read_sql(text(f"SELECT * FROM {self.fq(layer, name)}"), self.engine)  # fq() allow-list  # nosec B608

    def query(self, sql: str, **params) -> pd.DataFrame:
        return pd.read_sql(text(sql), self.engine, params=params)

    def execute(self, sql: str, **params) -> None:
        with self.engine.begin() as con:
            con.execute(text(sql), params)
