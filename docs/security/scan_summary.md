# Security scan summary (Phase 6, 9 December 2026)

| Check | Tool | Scope | Result |
|---|---|---|---|
| Static analysis | bandit 1.9.4 | `src/`, `run_*.py` (4,273 lines) | 0 issues after review. 8 medium "SQL built from strings" (B608) findings were reviewed: every one interpolates a table name, and table names now come only from an allow-list (`schema.table_name` refuses any table not defined in code). All values are bound parameters. The one helper that accepted a free-text `WHERE` clause was removed. Each reviewed line carries a `nosec B608` note. Report: `bandit_report.txt` |
| Dependency vulnerabilities | pip-audit (PyPI advisory database / OSV) | `requirements-runtime.txt` (pinned) | No known vulnerabilities |
| Dependency vulnerabilities, everything in the image | pip-audit `--no-deps` | all 34 Python packages installed in the container (`image_python_packages.txt`) | No known vulnerabilities |
| Container hardening | manual check of the built image | `dna-predictor` image | Runs as uid 10001 (not root). setuid/setgid bits are removed. No compilers, curl, wget or git. Read-only root filesystem works (the only writable path is the `/app/data` volume). All Linux capabilities dropped; no-new-privileges. Health check passes |
| App security behaviour | pytest `tests/test_security.py` | API | Production mode refuses a missing or short key. Constant-time key check. CSP with no inline script. No framing, nosniff, HSTS, no-store on `/api`. API docs off in production. Access log has no query strings or bodies |

**Not done yet (needed before any real patient data):** an independent penetration test (CREST or CHECK). An OS-package scan of the image (for example `trivy image` or Microsoft Defender for Containers on the registry; trivy wasn't available in the build workspace). The DSPT submission. Cyber Essentials Plus. The CI workflow (`.github/workflows/ci.yml`) re-runs bandit, pip-audit and trivy on every push.
