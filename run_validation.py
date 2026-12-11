"""Run the outlier test packs and check every answer-key row.

    python run_validation.py                       # all packs, latest model
    python run_validation.py --packs 01 03         # some packs
    python run_validation.py --model models/<version>

Writes reports/validation/outlier_results.csv and outlier_report.md.
Pack databases go to data/validation/ (separate from the training warehouse).
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from dna.scoring import latest_model_dir  # noqa: E402
from dna.validation.outlier_suite import run_suite  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--packs-dir", default="outlier_datasets")
    ap.add_argument("--packs", nargs="*", help="pack number prefixes, e.g. 01 03")
    ap.add_argument("--model", default=None)
    ap.add_argument("--out", default="reports/validation")
    a = ap.parse_args()
    model = Path(a.model) if a.model else latest_model_dir()
    print(f"model {model.name}")
    res = run_suite(Path(a.packs_dir), ROOT / "data" / "validation", model, a.packs)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res.to_csv(out / "outlier_results.csv", index=False)
    lines = [f"# Outlier validation: model `{model.name}`\n",
             f"**{int((res.result == 'PASS').sum())} pass, {int((res.result == 'FAIL').sum())} fail, "
             f"{int((res.result == 'N/A').sum())} not applicable (of {len(res)} answer-key checks).**\n",
             "| Pack | Pass | Fail | N/A |", "|---|---:|---:|---:|"]
    for p, g in res.groupby("pack"):
        lines.append(f"| {p} | {int((g.result == 'PASS').sum())} | {int((g.result == 'FAIL').sum())} | "
                     f"{int((g.result == 'N/A').sum())} |")
    lines += ["", "| Pack | Record | Outlier | Result | Evidence |", "|---|---|---|---|---|"]
    for _, r in res.iterrows():
        lines.append(f"| {r.pack[:2]} | `{r.record_id}` | {r.outlier_type} | {r.result} | {str(r.evidence).replace('|', '/')} |")
    (out / "outlier_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n{int((res.result == 'PASS').sum())} PASS, {int((res.result == 'FAIL').sum())} FAIL, "
          f"{int((res.result == 'N/A').sum())} N/A → {out / 'outlier_report.md'}")


if __name__ == "__main__":
    main()
