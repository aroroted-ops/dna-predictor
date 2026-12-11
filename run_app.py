"""Phase 4: run the scoring API and the clinic-list screen.

    python run_app.py                      # http://127.0.0.1:8000  (screen)  and  /docs  (API)
    python run_app.py --port 8080
    python run_app.py score --days 7       # nightly batch: score the next 7 days into app.upcoming_scores

Needs Phase 2 (`python run_pipeline.py all`) and Phase 3 (`python run_model.py train`) first.
"""
import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
os.chdir(ROOT)


def main():
    ap = argparse.ArgumentParser(description="DNA predictor: Phase 4 application")
    ap.add_argument("command", nargs="?", default="serve", choices=["serve", "score"])
    ap.add_argument("--db", default=os.environ.get("DNA_DB_URL", "sqlite:///data/dna_warehouse.db"))
    ap.add_argument("--host", default=os.environ.get("DNA_HOST", "127.0.0.1"))
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8000")))
    ap.add_argument("--days", type=int, default=7)
    a = ap.parse_args()

    if a.command == "score":
        from dna.scoring import Scorer
        s = Scorer(a.db)
        out = s.score_window(a.days)
        print(f"as of {s.as_of.date()} | model {s.version} | scored {len(out):,} upcoming appointments")
        print(out["risk_band"].value_counts().to_string())
        return

    import uvicorn
    from dna.api.app import create_app
    app = create_app(a.db)
    print(f"Clinic list:  http://{a.host}:{a.port}/")
    if os.environ.get("DNA_ENV", "").lower() != "production" or os.environ.get("DNA_ENABLE_DOCS") == "1":
        print(f"API docs:     http://{a.host}:{a.port}/docs")
    # behind a TLS-terminating proxy (Azure Container Apps) trust X-Forwarded-* from it
    uvicorn.run(app, host=a.host, port=a.port, log_level="warning", access_log=False,
                proxy_headers=True, forwarded_allow_ips=os.environ.get("DNA_FORWARDED_ALLOW_IPS", "127.0.0.1"),
                server_header=False)


if __name__ == "__main__":
    main()
