"""Phase 6: the security claims in the compliance pack are tested here."""
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dna.api.app import create_app  # noqa: E402
from dna.generate_synthetic import generate  # noqa: E402
from dna.model.run import ModelConfig  # noqa: E402
from dna.model.run import run as train  # noqa: E402
from dna.pipeline import Config  # noqa: E402
from dna.pipeline import run as etl  # noqa: E402


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    d = tmp_path_factory.mktemp("sec")
    generate(d / "raw", n_appointments=8_000, seed=11)
    db = f"sqlite:///{d / 'wh.db'}"
    etl(Config(source_dir=str(d / "raw"), mapping_path=str(ROOT / "mappings/synthetic.json"), db_url=db,
               report_dir=str(d / "rep")), log=lambda *_: None)
    res = train(ModelConfig(db_url=db, model_dir=str(d / "models"), report_dir=str(d / "rep/model"),
                            grid={"num_leaves": [15], "min_child_samples": [100], "learning_rate": [0.05]},
                            run_ablation=False), log=lambda *_: None)
    return db, res["model_dir"]


def test_production_refuses_weak_or_missing_key(monkeypatch, built):
    monkeypatch.setenv("DNA_ENV", "production")
    monkeypatch.delenv("DNA_API_KEY", raising=False)
    with pytest.raises(RuntimeError):
        create_app(*built)
    monkeypatch.setenv("DNA_API_KEY", "short")
    with pytest.raises(RuntimeError):
        create_app(*built)


def test_production_headers_key_and_no_docs(monkeypatch, built):
    key = "k" * 32
    monkeypatch.setenv("DNA_ENV", "production")
    monkeypatch.setenv("DNA_API_KEY", key)
    c = TestClient(create_app(*built))
    r = c.get("/api/health")
    assert r.status_code == 200
    h = r.headers
    assert "script-src 'self'" in h["content-security-policy"] and "unsafe-inline" not in h["content-security-policy"].split("script-src")[1].split(";")[0]
    assert h["x-frame-options"] == "DENY" and h["x-content-type-options"] == "nosniff"
    assert h["cache-control"] == "no-store" and "max-age" in h["strict-transport-security"]
    assert c.get("/api/clinic-list").status_code == 401
    assert c.get("/api/clinic-list", headers={"X-API-Key": "wrong"}).status_code == 401
    assert c.get("/api/clinic-list", headers={"X-API-Key": key}).status_code == 200
    assert c.get("/docs").status_code == 404 and c.get("/openapi.json").status_code == 404


def test_screen_has_no_inline_script(built):
    c = TestClient(create_app(*built))
    html = c.get("/").text
    assert "<script>" not in html and "onclick" not in html
    assert c.get("/static/app.js").status_code == 200


def test_access_log_has_no_query_or_body(monkeypatch, built, caplog):
    import logging
    lg = logging.getLogger("dna.access"); lg.propagate = True
    try:
        with caplog.at_level(logging.INFO, logger="dna.access"):
            TestClient(create_app(*built)).get("/api/health?nhs_number=9434765919")
    finally:
        lg.propagate = False
    assert "/api/health" in caplog.text and "9434765919" not in caplog.text
