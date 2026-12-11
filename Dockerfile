# DNA predictor demonstrator: API + clinic-list screen, with synthetic demo data baked in.
#   docker build -t dna-predictor .
#   docker run -p 8000:8000 -e DNA_API_KEY=$(openssl rand -hex 24) dna-predictor
# SYNTHETIC DATA ONLY. Do not mount real patient data into this image.

ARG PYTHON_IMAGE=python:3.13-slim

# ---- 1. dependencies in a virtualenv ----
FROM ${PYTHON_IMAGE} AS deps
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
RUN python -m venv /opt/venv
COPY requirements-runtime.txt /tmp/
# Behind a TLS-inspecting proxy (common on NHS networks) put its CA certificate (.crt/.pem) in
# build-certs/. It is used only in this throwaway stage and never reaches the final image.
COPY build-certs/ /tmp/build-certs/
RUN CA=$(ls /tmp/build-certs/*.crt /tmp/build-certs/*.pem 2>/dev/null | head -1); \
    if [ -n "$CA" ]; then export PIP_CERT="$CA"; fi; \
    /opt/venv/bin/pip install --require-virtualenv -r /tmp/requirements-runtime.txt

# ---- 2. build the demo: synthetic data -> ETL -> model -> nightly scores ----
FROM ${PYTHON_IMAGE} AS demo
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY --from=deps /opt/venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
WORKDIR /app
COPY src ./src
COPY config ./config
COPY mappings ./mappings
COPY sql ./sql
COPY run_pipeline.py run_model.py run_app.py ./
ARG DEMO_APPOINTMENTS=200000
ARG DEMO_SEED=42
RUN python run_pipeline.py all --n ${DEMO_APPOINTMENTS} --seed ${DEMO_SEED} \
 && python run_model.py train --no-ablation \
 && python run_app.py score --days 7 \
 && rm -rf data/raw data/truth reports

# ---- 3. runtime: non-root, no build tools, no raw extracts ----
FROM ${PYTHON_IMAGE} AS runtime
LABEL org.opencontainers.image.title="DNA predictor demonstrator" \
      org.opencontainers.image.description="Missed outpatient appointment risk scoring (synthetic data)" \
      org.opencontainers.image.vendor="THE DISTINCT 5 Ltd"
RUN apt-get update && apt-get upgrade -y && apt-get install -y --no-install-recommends libgomp1 \
 && rm -rf /var/lib/apt/lists/* \
 && find / -xdev -perm /6000 -type f -exec chmod a-s {} + \
 && groupadd --system --gid 10001 app && useradd --system --uid 10001 --gid app --no-create-home app
COPY --from=deps /opt/venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 MPLBACKEND=Agg \
    DNA_ENV=production DNA_HOST=0.0.0.0 PORT=8000 DNA_FORWARDED_ALLOW_IPS=* \
    DNA_DB_URL=sqlite:///data/dna_warehouse.db MPLCONFIGDIR=/tmp/mpl
WORKDIR /app
COPY --chown=root:root src ./src
COPY --chown=root:root config ./config
COPY --chown=root:root run_app.py ./
COPY --from=demo --chown=root:root /app/models ./models
# the warehouse is the only thing the app writes to (actions, reminder log)
COPY --from=demo --chown=app:app /app/data ./data
USER 10001:10001
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
  CMD python -c "import urllib.request,os,sys; sys.exit(0 if urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\",\"8000\")}/api/health', timeout=4).status==200 else 1)"
CMD ["python", "run_app.py", "serve"]
