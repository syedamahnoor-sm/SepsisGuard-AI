"""Phase 7: app factory, lifespan, health/readiness, middleware, CORS, errors, settings."""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from sepsis_synth.api.config import Settings


def test_health_and_ready(client):
    r = client.get("/api/v1/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"
    r = client.get("/api/v1/ready")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] in ("ready", "degraded")
    assert body["components"]["models"]["available"] == 5
    assert body["components"]["models"]["provenance"] == {
        "verified": 3,
        "unverifiable": 2,
        "failed": 0,
    }


def test_health_distinguishes_running_from_missing_artifacts(tmp_path):
    from sepsis_synth.api.app import create_app

    app = create_app(Settings(data_dir=tmp_path / "empty"))  # default Host allow-list
    with TestClient(app, base_url="http://127.0.0.1:8000") as c:
        assert c.get("/api/v1/health").status_code == 200
        r = c.get("/api/v1/ready")
        assert r.status_code == 503 and r.json()["status"] == "not_ready"
        assert r.json()["components"]["models"]["available"] == 0


def test_startup_initialises_storage_and_shutdown_stops_jobs(api_env):
    app = api_env.app()
    db = api_env.root / "app.db"
    assert not db.exists()
    with TestClient(app):
        assert db.exists()
        assert not app.state.svc.jobs._closed
    assert app.state.svc.jobs._closed  # lifespan shutdown ran


def test_request_id_echo_and_sanitisation(client):
    r = client.get("/api/v1/health", headers={"X-Request-ID": "abc-123"})
    assert r.headers["x-request-id"] == "abc-123"
    r = client.get("/api/v1/health", headers={"X-Request-ID": "bad id\x01<script>"})
    assert r.headers["x-request-id"] != "bad id\x01<script>"
    assert len(r.headers["x-request-id"]) == 32
    assert r.headers["x-content-type-options"] == "nosniff"


def test_error_envelope_for_unknown_route_and_method(client):
    r = client.get("/api/v1/does-not-exist")
    assert r.status_code == 404
    err = r.json()["error"]
    assert err["code"] == "not_found" and err["request_id"] == r.headers["x-request-id"]
    r = client.delete("/api/v1/health")
    assert r.status_code == 405 and r.json()["error"]["code"] == "method_not_allowed"


def test_malformed_json_is_422_without_echoing_input(client):
    secret = "SECRET-PAYLOAD-VALUE"
    r = client.post(
        "/api/v1/predict",
        content='{"observation": ' + json.dumps(secret) + "}",
        headers={"Content-Type": "application/json"},
    )
    assert r.status_code == 422
    assert secret not in r.text
    r = client.post(
        "/api/v1/predict", content="{not json", headers={"Content-Type": "application/json"}
    )
    assert r.status_code == 422 and r.json()["error"]["code"] == "invalid_input"


def test_body_size_limit(client):
    big = "x" * 250_000
    r = client.post(
        "/api/v1/nlp/classify",
        content=json.dumps({"text": big}),
        headers={"Content-Type": "application/json"},
    )
    assert r.status_code == 413 and r.json()["error"]["code"] == "limit_exceeded"


def test_body_size_limit_without_content_length(client):
    def gen():
        for _ in range(30):
            yield b"x" * 10_000

    r = client.post(
        "/api/v1/nlp/classify", content=gen(), headers={"Content-Type": "application/json"}
    )
    assert r.status_code == 413


def test_unhandled_errors_are_sanitised(api_env, monkeypatch):
    app = api_env.app()
    with TestClient(app, raise_server_exceptions=False) as c:

        def boom(*a, **k):
            raise RuntimeError(f"secret path {api_env.root} and env HOME")

        monkeypatch.setattr(app.state.svc.registry, "entries", boom)
        r = c.get("/api/v1/models")
    assert r.status_code == 500
    assert r.json()["error"] == {
        "code": "internal_error",
        "message": "internal server error",
        "details": [],
        "request_id": r.headers["x-request-id"],
    }
    assert str(api_env.root) not in r.text and "Traceback" not in r.text


def test_cors_explicit_origins_only(client):
    ok = client.options(
        "/api/v1/models",
        headers={"Origin": "http://localhost:5173", "Access-Control-Request-Method": "GET"},
    )
    assert ok.headers.get("access-control-allow-origin") == "http://localhost:5173"
    bad = client.options(
        "/api/v1/models",
        headers={"Origin": "http://evil.example", "Access-Control-Request-Method": "GET"},
    )
    assert "access-control-allow-origin" not in bad.headers
    r = client.get("/api/v1/health", headers={"Origin": "http://evil.example"})
    assert "access-control-allow-origin" not in r.headers


def test_openapi_and_docs(client):
    doc = client.get("/api/v1/openapi.json").json()
    assert doc["info"]["title"] == "sepsis_synth API"
    for path in (
        "/api/v1/predict",
        "/api/v1/simulations/{session_id}/step",
        "/api/v1/explain/global/{model_id}",
        "/api/v1/analytics/reports",
    ):
        assert path in doc["paths"]
    assert client.get("/docs").status_code == 200


@pytest.mark.parametrize("host", ["0.0.0.0", "192.168.1.5", "example.com"])
def test_settings_refuse_non_loopback_hosts(host):
    with pytest.raises(ValueError, match="loopback"):
        Settings(host=host)


def test_settings_refuse_wildcard_cors_and_bad_limits():
    with pytest.raises(ValueError, match="CORS"):
        Settings(cors_origins=("*",))
    with pytest.raises(ValueError, match="positive"):
        Settings(max_batch_rows=0)


def test_settings_from_env(tmp_path):
    env = {
        "SEPSIS_API_DATA_DIR": str(tmp_path),
        "SEPSIS_API_PORT": "8123",
        "SEPSIS_API_CORS_ORIGINS": "http://localhost:3000, http://127.0.0.1:3000",
        "SEPSIS_API_MAX_BATCH_ROWS": "77",
        "SEPSIS_API_EXTRA_REPORT_DIRS": str(tmp_path),
    }
    s = Settings.from_env(env)
    assert s.port == 8123 and s.max_batch_rows == 77
    assert s.cors_origins == ("http://localhost:3000", "http://127.0.0.1:3000")
    assert s.extra_report_dirs == (tmp_path,)
    with pytest.raises(ValueError):
        Settings.from_env({"SEPSIS_API_HOST": "0.0.0.0"})


def test_responses_never_expose_data_dir(client, api_env):
    for url in (
        "/api/v1/models",
        "/api/v1/models/lr-t",
        "/api/v1/ready",
        "/api/v1/analytics/reports",
        "/api/v1/nlp/models",
        "/api/v1/dashboard/summary",
    ):
        r = client.get(url)
        assert str(api_env.root) not in r.text, url
