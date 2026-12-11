"""Phase 3 command line.

    python run_model.py train                 # baseline + LightGBM + fairness + SHAP + scores + report
    python run_model.py train --flag-share 0.15
    python run_model.py train --exclude sex age_at_appointment deprivation_decile
    python run_model.py train --no-ablation   # faster
    python run_model.py train --extra-db sqlite:///data/new_site.db      # pool another warehouse
    python run_model.py drift --target-db sqlite:///data/new_month.db    # monthly drift check

Needs the Phase 2 warehouse: run `python run_pipeline.py all` first.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from dna.model.run import ModelConfig, run  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description="DNA predictor: Phase 3 model")
    ap.add_argument("command", choices=["train", "drift", "compare"])
    ap.add_argument("--extra-db", action="append", default=[],
                    help="train on this warehouse too (repeatable), e.g. a new site's data")
    ap.add_argument("--target-db", help="drift: warehouse with the new data to check")
    ap.add_argument("--model", help="drift: model folder (default: latest)")
    ap.add_argument("--db", default="sqlite:///data/dna_warehouse.db")
    ap.add_argument("--flag-share", type=float, default=0.10, help="share of appointments flagged High")
    ap.add_argument("--cost-per-dna", type=float, default=160.0, help="GBP per DNA (placeholder)")
    ap.add_argument("--intervention-effect", type=float, default=0.25,
                    help="ASSUMED share of flagged DNAs a phone call prevents")
    ap.add_argument("--exclude", nargs="*", default=None,
                    help="features to leave out (default: sex). Use --exclude with no names to include all.")
    ap.add_argument("--no-ablation", action="store_true")
    ap.add_argument("--no-monotone", action="store_true", help="drop the history monotonicity constraints")
    ap.add_argument("--equal-opportunity", action="store_true",
                    help="per-group call thresholds so each age x deprivation group's DNAs are reached equally "
                         "(governance decision; costs overall DNAs reached)")
    a = ap.parse_args()
    if a.command == "compare":
        from dna.model.compare import compare
        from dna.scoring import latest_model_dir
        res, fairs = compare(a.db, a.extra_db, Path(a.model) if a.model else latest_model_dir())
        out = Path("reports/compare")
        out.mkdir(parents=True, exist_ok=True)
        res.to_csv(out / "model_comparison.csv", index=False)
        for k, f in fairs.items():
            f.to_csv(out / f"fairness_{k.split('.')[0].split(' (')[0].replace(' ', '_')}.csv", index=False)
        print(res.drop(columns=["params"], errors="ignore").round(4).T.to_string())
        return
    if a.command == "drift":
        from dna.model.drift import drift_check
        from dna.scoring import latest_model_dir
        r = drift_check(a.target_db, Path(a.model) if a.model else latest_model_dir(), reference_db=a.db)
        print(f"Drift verdict: {r['verdict']}" + (f" ({'; '.join(r['reasons'])})" if r["reasons"] else ""))
        print(f"  DNA rate {r['dna_rate_ref']:.1%} -> {r['dna_rate_new']:.1%}, calibration gap "
              f"{r['calibration_gap_points']:+.1f} pts, ROC AUC {r['roc_auc_ref']:.3f} -> {r['roc_auc_new']:.3f}")
        print("  top PSI: " + ", ".join(f"{k} {v:.2f}" for k, v in list(r["psi"].items())[:6]))
        print("  unseen: " + (str(r["unseen_categories"]) or "none") + " | report in reports/drift/")
        return
    run(ModelConfig(db_url=a.db, flag_share=a.flag_share, cost_per_dna_gbp=a.cost_per_dna,
                    intervention_effect=a.intervention_effect, exclude=["sex"] if a.exclude is None else a.exclude,
                    run_ablation=not a.no_ablation, extra_dbs=a.extra_db, monotone=not a.no_monotone,
                    equal_opportunity=a.equal_opportunity))


if __name__ == "__main__":
    main()
