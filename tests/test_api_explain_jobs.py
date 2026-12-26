"""Phase 7: explanation endpoints (schema 6.0, trusted backgrounds, caching) and jobs."""

from __future__ import annotations

import threading
import time

import pytest
from fastapi.testclient import TestClient

from api_support import obs_records
from sepsis_synth.api.errors import ApiError, TooManyRequestsError
from sepsis_synth.api.services.jobs import JobManager
from sepsis_synth.config import PATIENT_ID, TIMESTAMP
from sepsis_synth.explain_local import validate_response


@pytest.fixture
def history(api_env):
    data = api_env.data
    pid = sorted(data.splits.patient_ids()["test"])[0]
    obs = data.observations[data.observations[PATIENT_ID] == pid].sort_values(TIMESTAMP)
    return pid, obs_records(obs, 16)


def _wait(client, job_id, timeout=120):
    t0 = time.time()
    while time.time() - t0 < timeout:
        j = client.get(f"/api/v1/jobs/{job_id}").json()
        if j["status"] not in ("pending", "running"):
            return j
        time.sleep(0.2)
    raise AssertionError("job did not finish")


@pytest.mark.parametrize("model_id", ["lr-t", "xgb-t", "knn-t", "legacy-rf"])
def test_prediction_explanation_schema(client, history, model_id):
    pid, rows = history
    r = client.post(
        "/api/v1/explain/prediction",
        json={"model_id": model_id, "patient_id": pid, "observations": rows, "top_k": 5},
    )
    assert r.status_code == 200, r.text
    body = r.json()
    api = body.pop("api")
    validate_response(body)
    assert body["schema_version"] == "6.0"
    assert "not percentage points" in api["units_note"]
    if model_id == "legacy-rf":
        assert api["background"]["used"] is False
        assert any("cannot be verified" in w for w in api["warnings"])
    else:
        assert api["background"]["source"] == "training split (provenance verified)"
    if model_id == "knn-t":
        assert api["background"]["rows"] == 20  # agnostic_background_rows


def test_explanation_at_timestamp_and_before_history(client, history):
    pid, rows = history
    r = client.post(
        "/api/v1/explain/prediction",
        json={
            "model_id": "lr-t",
            "patient_id": pid,
            "observations": rows,
            "timestamp": rows[5]["timestamp"],
        },
    )
    assert r.json()["timestamp"].startswith(rows[5]["timestamp"])
    r = client.post(
        "/api/v1/explain/prediction",
        json={
            "model_id": "lr-t",
            "patient_id": pid,
            "observations": rows,
            "timestamp": "2000-01-01T00:00:00",
        },
    )
    assert r.status_code == 422


def test_legacy_model_needing_background_is_refused(client, history):
    pid, rows = history
    r = client.post(
        "/api/v1/explain/prediction",
        json={"model_id": "legacy-lr", "patient_id": pid, "observations": rows},
    )
    assert r.status_code == 503 and r.json()["error"]["code"] == "background_unverifiable"


def test_failed_provenance_disables_background(api_env, history):
    bg = api_env.root / "models" / "lr-t" / "background.csv"
    bg.write_text(bg.read_text() + "\n")
    pid, rows = history
    with TestClient(api_env.app()) as c:
        assert c.get("/api/v1/models/lr-t").json()["provenance_status"] == "failed"
        r = c.post(
            "/api/v1/explain/prediction",
            json={"model_id": "lr-t", "patient_id": pid, "observations": rows},
        )
    assert r.status_code == 503


def test_trajectory_sync_and_job(client, history):
    pid, rows = history
    r = client.post(
        "/api/v1/explain/trajectory",
        json={"model_id": "xgb-t", "patient_id": pid, "observations": rows},
    )
    assert r.status_code == 200
    assert r.json()["type"] == "risk_trajectory" and len(r.json()["points"]) == 16
    r = client.post(
        "/api/v1/explain/trajectory",
        json={"model_id": "knn-t", "patient_id": pid, "observations": rows[:4]},
    )
    assert r.status_code == 202 and r.headers["location"].startswith("/api/v1/jobs/")
    job = _wait(client, r.json()["job_id"])
    assert job["status"] == "completed", job["error"]
    assert job["result"]["type"] == "risk_trajectory" and len(job["result"]["points"]) == 4


def test_global_explanation_is_cached_by_artifact_hash(client, api_env):
    r1 = client.get("/api/v1/explain/global/lr-t")
    assert r1.status_code == 200
    g = r1.json()
    assert g["data"]["rows_from"].startswith("held-out test split")
    sha = client.get("/api/v1/models/lr-t").json()["artifact_sha256"]
    cached = list((api_env.root / "cache").glob(f"global-{sha}-*.json"))
    assert len(cached) == 1
    r2 = client.get("/api/v1/explain/global/lr-t")
    assert r2.json() == g
    # Cache survives restarts (file) and is keyed to this artifact hash.
    with TestClient(api_env.app()) as c2:
        assert c2.get("/api/v1/explain/global/lr-t").json() == g


def test_global_needs_provenance_and_agnostic_uses_job(client):
    r = client.get("/api/v1/explain/global/legacy-rf")
    assert r.status_code == 503 and r.json()["error"]["code"] == "provenance_unverifiable"
    r = client.get("/api/v1/explain/global/knn-t")
    assert r.status_code == 202
    job_id = r.json()["job_id"]
    # Same request while active or done -> same job (no duplicate work).
    assert client.get("/api/v1/explain/global/knn-t").json().get("job_id", job_id) == job_id
    job = _wait(client, job_id)
    assert job["status"] == "completed", job["error"]
    assert job["result"]["n_rows_explained"] == 4
    assert client.get("/api/v1/explain/global/knn-t").status_code == 200  # now cached


def test_text_explanation(client):
    r = client.post("/api/v1/explain/text", json={"text": "fever and rigors, cultures sent"})
    assert r.status_code == 200 and r.json()["type"] == "text_explanation"


# --- job manager ------------------------------------------------------------------------
def test_job_queue_bound_and_cancel():
    gate = threading.Event()
    jm = JobManager(workers=1, queue_size=2, timeout=60, ttl=60)
    a = jm.submit("t", gate.wait)
    b = jm.submit("t", lambda: 1)
    with pytest.raises(TooManyRequestsError):
        jm.submit("t", lambda: 2)
    assert jm.cancel(b.job_id).status == "cancelled"
    gate.set()
    for _ in range(100):
        if jm.get(a.job_id).status == "completed":
            break
        time.sleep(0.02)
    assert jm.get(a.job_id).status == "completed"
    assert jm.get(b.job_id).result is None
    jm.shutdown()


def test_job_timeout_failure_sanitisation_and_expiry():
    jm = JobManager(workers=2, queue_size=4, timeout=0.05, ttl=1.0)
    slow = jm.submit("t", lambda: time.sleep(0.3) or "late")
    bad = jm.submit("t", lambda: (_ for _ in ()).throw(RuntimeError("/secret/path")))
    api = jm.submit("t", lambda: (_ for _ in ()).throw(ApiError("clean message")))
    time.sleep(0.5)
    assert jm.get(slow.job_id).view(1)["status"] == "failed"
    assert "time limit" in jm.get(slow.job_id).error
    assert jm.get(bad.job_id).error == "job failed (RuntimeError)"
    assert jm.get(api.job_id).error == "clean message"
    time.sleep(1.2)
    with pytest.raises(ApiError):
        jm.get(bad.job_id)  # expired
    jm.shutdown()
    with pytest.raises(TooManyRequestsError):
        jm.submit("t", lambda: 1)


def test_job_endpoints(client):
    assert client.get("/api/v1/jobs/job-0000000000000000").status_code == 404
    assert client.get("/api/v1/jobs/not-a-job").status_code == 422
    assert "lost on restart" in client.get("/api/v1/jobs").json()["note"]
