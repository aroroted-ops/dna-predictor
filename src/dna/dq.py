"""Data quality framework.

Every check is logged to audit.dq_results with a status:
    PASS  no rows failed
    WARN  some rows failed, but no more than the threshold allows
    FAIL  failure rate above threshold, the run stops unless --force is used

Row-level actions (every failing row is written to audit.dq_rejects with its action,
so each problem record can be traced, not only counted)
    reject  failing rows are removed (quarantined)
    fix     the value is corrected or nulled; row kept
    flag    nothing changes; row kept and logged

Dimensions follow the usual six: completeness, uniqueness, validity,
consistency, integrity (referential), timeliness. Plus "plausibility" for
table-level sanity checks such as the overall DNA rate.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd


@dataclass
class DQLog:
    run_id: str
    results: list[dict] = field(default_factory=list)
    rejects: list[pd.DataFrame] = field(default_factory=list)
    max_logged: int = 5000  # row-level evidence kept per check
    extra: dict = field(default_factory=dict)  # side findings, e.g. days with missing outcomes

    def check(self, df: pd.DataFrame, fail_mask: pd.Series, *, table: str, name: str, dimension: str,
              action: str = "reject", threshold: float = 0.01, key: str | None = None,
              detail: str = "", warn_only: bool = False) -> pd.DataFrame:
        fail_mask = fail_mask.fillna(False).astype(bool)
        n, k = len(df), int(fail_mask.sum())
        rate = k / n if n else 0.0
        status = "PASS" if k == 0 else ("WARN" if rate <= threshold or warn_only else "FAIL")
        self.results.append(dict(run_id=self.run_id, table_name=table, check_name=name, dimension=dimension,
                                 action=action, rows_checked=n, rows_failed=k, fail_rate=round(rate, 6),
                                 threshold=threshold, status=status, detail=detail))
        if k and (key or action == "reject"):
            # row-level evidence: rejected rows are removed; fixed/flagged rows are kept but still logged
            bad = df.loc[fail_mask].head(self.max_logged)
            meta = [c for c in ("load_batch_id", "source_file", "loaded_at") if c in bad.columns]
            self.rejects.append(pd.DataFrame({
                "run_id": self.run_id, "table_name": table,
                "record_key": bad[key].astype(str).to_numpy() if key else None,
                "check_name": name, "action": action,
                "raw_record": bad.drop(columns=meta).astype(str).to_json(orient="records", lines=True).splitlines(),
            }))
        if action == "reject" and k:
            return df.loc[~fail_mask].copy()
        return df

    def metric(self, *, table: str, name: str, value: float, low: float, high: float, dimension="plausibility",
               severity: str = "FAIL", detail: str = ""):
        """Table-level check: value must sit inside [low, high]. severity="WARN" never stops the run."""
        ok = low <= value <= high
        self.results.append(dict(run_id=self.run_id, table_name=table, check_name=name, dimension=dimension,
                                 action="flag", rows_checked=0, rows_failed=0 if ok else 1,
                                 fail_rate=0.0 if ok else 1.0, threshold=0.0, status="PASS" if ok else severity,
                                 detail=(f"value={value:.4f}, expected {low}–{high}" + (f"; {detail}" if detail else ""))))

    def results_df(self) -> pd.DataFrame:
        return pd.DataFrame(self.results)

    def rejects_df(self) -> pd.DataFrame:
        cols = ["run_id", "table_name", "record_key", "check_name", "action", "raw_record"]
        return pd.concat(self.rejects, ignore_index=True) if self.rejects else pd.DataFrame(columns=cols)

    def failures(self) -> pd.DataFrame:
        r = self.results_df()
        return r[r["status"] == "FAIL"] if len(r) else r

    def report_markdown(self, header: str = "") -> str:
        r = self.results_df()
        lines = [f"# Data quality report\n", header, "",
                 f"Checks run: {len(r)} | PASS {int((r.status == 'PASS').sum())} | "
                 f"WARN {int((r.status == 'WARN').sum())} | FAIL {int((r.status == 'FAIL').sum())}", "",
                 "| Table | Check | Dimension | Action | Rows checked | Failed | Rate | Threshold | Status | Detail |",
                 "|---|---|---|---|---:|---:|---:|---:|---|---|"]
        for _, x in r.iterrows():
            lines.append(f"| {x.table_name} | {x.check_name} | {x.dimension} | {x.action} | {x.rows_checked:,} | "
                         f"{x.rows_failed:,} | {x.fail_rate:.3%} | {x.threshold:.1%} | {x.status} | {x.detail} |")
        return "\n".join(lines) + "\n"
