"""Command line entry point.

    python run_pipeline.py generate              # synthetic extracts -> data/raw
    python run_pipeline.py etl                   # raw files -> warehouse (raw/clean/mart)
    python run_pipeline.py all                   # both
    python run_pipeline.py ddl                   # write SQL scripts for SQLite / SQL Server / PostgreSQL to sql/

Options: --db URL, --source DIR, --mapping FILE, --n ROWS, --seed N, --force
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from dna import generate_synthetic, schema  # noqa: E402
from dna.pipeline import Config, DataQualityError, run  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description="DNA predictor: Phase 2 data foundation")
    ap.add_argument("command", choices=["generate", "etl", "all", "ddl"])
    ap.add_argument("--db", default="sqlite:///data/dna_warehouse.db", help="SQLAlchemy URL")
    ap.add_argument("--source", default="data/raw", help="folder with the source CSV extracts")
    ap.add_argument("--mapping", default="mappings/synthetic.json", help="trust column mapping file")
    ap.add_argument("--n", type=int, default=200_000, help="synthetic appointments to generate")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--cost-per-dna", type=float, default=160.0, help="GBP per missed appointment (assumption)")
    ap.add_argument("--force", action="store_true", help="load even if a data quality check FAILs")
    a = ap.parse_args()

    if a.command == "ddl":
        out = Path("sql")
        out.mkdir(exist_ok=True)
        for d in schema.TYPES:
            (out / f"schema_{d}.sql").write_text(schema.render_ddl(d), encoding="utf-8")
            print("wrote", out / f"schema_{d}.sql")
        return

    if a.command in ("generate", "all"):
        print(f"Generating {a.n:,} synthetic appointments (seed {a.seed}) ...")
        for k, (path, rows) in generate_synthetic.generate(a.source, a.n, seed=a.seed).items():
            print(f"  {k:13s} {rows:>9,} rows -> {path}")

    if a.command in ("etl", "all"):
        Path("data").mkdir(exist_ok=True)
        try:
            run(Config(source_dir=a.source, mapping_path=a.mapping, db_url=a.db,
                       cost_per_dna_gbp=a.cost_per_dna, force=a.force))
        except DataQualityError as e:
            print(f"\nSTOPPED: {e}\nSee reports/ and audit.dq_rejects. Fix the source or re-run with --force.")
            sys.exit(2)


if __name__ == "__main__":
    main()
