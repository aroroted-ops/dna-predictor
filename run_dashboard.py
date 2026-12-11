"""Phase 5: Power BI dashboard kit and value case.

    python run_dashboard.py all                 # value case + export + TMDL + previews
    python run_dashboard.py value               # ROI only -> reports/value/
    python run_dashboard.py export              # CSVs -> powerbi/data/
    python run_dashboard.py tmdl --data-folder "C:\\DNA\\powerbi\\data\\"
    python run_dashboard.py preview             # powerbi/preview_*.png

Edit config/value_assumptions.csv to change any assumption; every number is recomputed.
Run `python run_app.py score --days 14` first so the operations page has upcoming appointments.
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["all", "value", "export", "tmdl", "preview"])
    ap.add_argument("--db", default="sqlite:///data/dna_warehouse.db")
    ap.add_argument("--data-folder", default=str(ROOT / "powerbi" / "data") + ("\\" if sys.platform == "win32" else "/"),
                    help="where Power BI will read the CSVs from (written into the model as a parameter)")
    ap.add_argument("--no-simulated-actions", action="store_true")
    a = ap.parse_args()
    if a.command in ("all", "value"):
        from dna.value.roi import run
        r = run(a.db, ROOT / "reports" / "value")
        c = r["value_typical"]["central"]
        print(f"Value case (typical trust, central, recommended policy): {c['dnas_averted']:,.0f} DNAs prevented, "
              f"net £{c['net_benefit_per_year_gbp']:,.0f}/yr, ROI {c['roi_steady_state']:.0%}, "
              f"3-yr NPV £{c['npv_3yr_gbp']:,.0f} -> reports/value/")
    if a.command in ("all", "export"):
        from dna.dashboard.export import export
        m = export(a.db, ROOT / "powerbi" / "data", simulate_actions=not a.no_simulated_actions)["meta"]
        print("Exported: " + ", ".join(f"{k} {v:,}" for k, v in m["tables"].items()))
    if a.command in ("all", "tmdl", "export"):
        from dna.dashboard.tmdl import write
        r = write(ROOT / "powerbi" / "data", ROOT / "powerbi", a.data_folder)
        print(f"TMDL: {len(r['tables'])} tables, {r['parameters']} what-if parameters, {r['measures']} measures "
              f"-> powerbi/model.tmdl (data folder {a.data_folder})")
    if a.command in ("all", "preview"):
        from dna.dashboard.preview import render
        print("Previews: " + ", ".join(str(p) for p in render(ROOT / "powerbi" / "data", ROOT / "reports" / "value",
                                                              ROOT / "powerbi")))


if __name__ == "__main__":
    main()
