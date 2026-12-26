"""Phase 7: regression tests for the confirmed findings of the independent API review."""

from __future__ import annotations

import json
import subprocess
import sys
import threading
import time

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api_support import obs_records
from sepsis_synth.api.errors import UnavailableError
from sepsis_synth.api.registry import ModelRegistry
from sepsis_synth.api.services.analytics import scrub
from sepsis_synth.api.services.jobs import JobManager
from sepsis_synth.config import PATIENT_ID
from sepsis_synth.provenance import BACKGROUND_FILE, SPLIT_FILE, verify_provenance


def _history(api_env, n=4):
    obs = api_env.data.observations
    pid = obs[PATIENT_ID].iloc[0]
    return pid, obs_records(obs[obs[PATIENT_ID] == pid], n)


def _test_patients_as_background(model_dir) -> None:
    split = json.loads((model_dir / SPLIT_FILE).read_text())
    bg = pd.read_csv(model_dir / BACKGROUND_FILE)
    test_ids = split["patient_ids"]["test"]
    bg[PATIENT_ID] = [test_ids[i % len(test_ids)] for i in range(len(bg))]
    bg.to_csv(model_dir / BACKGROUND_FILE, index=False)


# 1. metadata cannot redirect verification to a different file than the loader reads
def test_redirected_background_file_fails_provenance(api_env):
    d = api_env.root / "models" / "lr-t"
    (d / "bg_ok.csv").write_bytes((d / BACKGROUND_FILE).read_bytes())
    meta = json.loads((d / "metadata.json").read_text())
    meta["provenance"]["background_file"] = "bg_ok.csv"
    (d / "metadata.json").write_text(json.dumps(meta))
    _test_patients_as_background(d)
    report = verify_provenance(d)
    assert report.status == "failed"
    assert report.checks["file_names"] is False


# 2. a background changed after discovery is rejected at load (hash of bytes read)
def test_background_swapped_after_discovery_is_not_used(api_env):
    with TestClient(api_env.app()) as c:
        assert c.get("/api/v1/models/lr-t").json()["provenance"]["status"] == "verified"
        _test_patients_as_background(api_env.root / "models" / "lr-t")
        pid, rows = _history(api_env)
        r = c.post(
            "/api/v1/explain/prediction",
            json={"model_id": "lr-t", "patient_id": pid, "observations": rows},
        )
        assert r.status_code == 503
        assert r.json()["error"]["code"] == "background_unverifiable"
        assert c.get("/api/v1/models/lr-t").json()["provenance"]["status"] == "failed"


def test_split_swapped_after_discovery_is_not_used(api_env):
    reg = ModelRegistry(api_env.root / "models")
    reg.refresh()
    entry = reg.get("lr-t")
    split_path = entry.directory / SPLIT_FILE
    split = json.loads(split_path.read_text())
    split["patient_ids"]["test"] = split["patient_ids"]["train"][:5]
    split_path.write_text(json.dumps(split))
    assert entry.split_record() is None
    assert entry.provenance.status == "failed"


def test_refresh_drops_cached_background_when_its_hash_changes(api_env):
    reg = ModelRegistry(api_env.root / "models")
    reg.refresh()
    entry, art = reg.artifact("lr-t")
    assert reg.background(entry, art) is not None
    _test_patients_as_background(entry.directory)
    reg.refresh()  # model hash unchanged; background now fails verification
    entry2 = reg.get("lr-t")
    assert entry2.provenance.status == "failed"
    assert reg.background(entry2, art) is None


def test_model_replaced_between_discovery_and_load_is_refused(api_env):
    reg = ModelRegistry(api_env.root / "models")
    reg.refresh()
    entry = reg.get("lr-t")
    # Discovery saw a different model file than the one now on disk.
    entry.metadata = {**entry.metadata, "model_sha256": "0" * 64}
    with pytest.raises(UnavailableError):
        reg.artifact("lr-t")
    assert entry.status == "integrity_failed"


# 3. timezone-aware timestamp / until are normalised, not a 500
def test_timezone_aware_explain_parameters(client, api_env):
    pid, rows = _history(api_env)
    last = rows[-1]["timestamp"]
    r = client.post(
        "/api/v1/explain/prediction",
        json={
            "model_id": "xgb-t",
            "patient_id": pid,
            "observations": rows,
            "timestamp": f"{last}+00:00",
        },
    )
    assert r.status_code == 200, r.text
    r = client.post(
        "/api/v1/explain/trajectory",
        json={"model_id": "xgb-t", "patient_id": pid, "observations": rows, "until": f"{last}Z"},
    )
    assert r.status_code == 200, r.text


# 4. out-of-range alert IDs are validation errors
def test_huge_alert_id_is_422(client):
    big = "99999999999999999999"
    assert client.get(f"/api/v1/alerts/{big}").status_code == 422
    r = client.post(f"/api/v1/alerts/{big}/acknowledge", json={})
    assert r.status_code == 422
    assert client.get("/api/v1/alerts/0").status_code == 422


# 5. DNS rebinding: unknown Host refused; refresh needs a JSON body
def test_unknown_host_header_is_rejected(api_env):
    with TestClient(api_env.app()) as c:
        r = c.get("/api/v1/health", headers={"Host": "attacker.example"})
        assert r.status_code == 400
        assert r.json()["error"]["code"] == "invalid_host"
        assert r.headers["x-request-id"]
        assert c.get("/api/v1/health", headers={"Host": "127.0.0.1:8000"}).status_code == 200
        assert c.get("/api/v1/health", headers={"Host": "[::1]:8000"}).status_code == 200


def test_default_settings_do_not_allow_testserver(api_env):
    from sepsis_synth.api.config import Settings

    assert "testserver" not in Settings(data_dir=api_env.root).allowed_hosts


def test_refresh_requires_json_body(client):
    r = client.post(
        "/api/v1/admin/refresh",
        content=b"x",
        headers={"Content-Type": "text/plain", "Origin": "http://evil.example"},
    )
    assert r.status_code == 422
    assert client.post("/api/v1/admin/refresh", json={}).status_code == 200


# 6. cancelled / timed-out jobs never write their result anywhere
def test_cancelled_job_does_not_run_success_callback():
    jm = JobManager(workers=1, queue_size=4, timeout=60, ttl=60)
    gate, stored = threading.Event(), []
    job = jm.submit("t", lambda: (gate.wait(5), "r")[1], on_success=stored.append)
    while jm.get(job.job_id).status != "running":
        time.sleep(0.01)
    jm.cancel(job.job_id)
    gate.set()
    time.sleep(0.2)
    assert jm.get(job.job_id).status == "cancelled" and stored == []
    ok = jm.submit("t", lambda: "done", on_success=stored.append)
    for _ in range(200):
        if jm.get(ok.job_id).status == "completed":
            break
        time.sleep(0.01)
    time.sleep(0.05)
    assert stored == ["done"]
    jm.shutdown()


def test_timed_out_job_does_not_run_success_callback():
    jm = JobManager(workers=1, queue_size=4, timeout=0.1, ttl=60)
    stored = []
    job = jm.submit("t", lambda: (time.sleep(0.4), "late")[1], on_success=stored.append)
    time.sleep(0.6)
    assert jm.get(job.job_id).status == "failed" and stored == []
    jm.shutdown()


def test_cancelled_global_job_is_not_cached(client, api_env):
    r = client.get("/api/v1/explain/global/knn-t")
    assert r.status_code == 202
    job_id = r.json()["job_id"]
    client.delete(f"/api/v1/jobs/{job_id}")
    time.sleep(0.5)
    for _ in range(300):  # wait until the worker has finished the (discarded) computation
        if not any(
            j["status"] in ("pending", "running")
            for j in client.get("/api/v1/jobs").json()["items"]
        ):
            break
        time.sleep(0.1)
    time.sleep(1.0)
    assert not list((api_env.root / "cache").glob("global-*.json"))
    assert client.get("/api/v1/explain/global/knn-t").status_code == 202  # recomputed


# 7. shutdown does not wait for a running job
def test_shutdown_does_not_wait_for_running_job(tmp_path):
    code = (
        "import time\n"
        "from sepsis_synth.api.services.jobs import JobManager\n"
        "jm = JobManager(workers=1, queue_size=2, timeout=1, ttl=60)\n"
        "jm.submit('t', lambda: time.sleep(20))\n"
        "time.sleep(0.2)\n"
        "jm.shutdown()\n"
    )
    t0 = time.perf_counter()
    subprocess.run([sys.executable, "-c", code], check=True, timeout=15, cwd=tmp_path)
    assert time.perf_counter() - t0 < 10


# 8. max_sessions holds under concurrent creation
def test_max_sessions_is_atomic(api_env):
    app = api_env.app(max_sessions=3)
    with TestClient(app) as c:
        coh = c.post(
            "/api/v1/cohorts/generate",
            json={"name": "race", "n_patients": 6, "hours": 24, "seed": 3},
        ).json()["cohort_id"]
        codes: list[int] = []

        def create():
            r = c.post(
                "/api/v1/simulations", json={"cohort_id": coh, "model_id": "lr-t", "n_patients": 2}
            )
            codes.append(r.status_code)

        threads = [threading.Thread(target=create) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert codes.count(201) == 3
        assert codes.count(429) == 5
        assert c.get("/api/v1/simulations").json()["total"] == 3


# Suspected items that were verified and fixed as well
def test_deep_provenance_is_cached_per_artifact(client):
    t0 = time.perf_counter()
    a = client.get("/api/v1/models/lr-t", params={"deep_provenance": True}).json()
    first = time.perf_counter() - t0
    t0 = time.perf_counter()
    b = client.get("/api/v1/models/lr-t", params={"deep_provenance": True}).json()
    second = time.perf_counter() - t0
    assert a["provenance"] == b["provenance"]
    assert a["provenance"]["deep"] is True
    assert second < first


def test_dangling_selected_model_falls_back_to_default(client, api_env):
    import shutil

    assert client.put("/api/v1/preferences", json={"selected_model_id": "knn-t"}).status_code == 200
    shutil.rmtree(api_env.root / "models" / "knn-t")
    client.post("/api/v1/admin/refresh", json={})
    pid, rows = _history(api_env, 2)
    r = client.post("/api/v1/predict/history", json={"patient_id": pid, "observations": rows})
    assert r.status_code == 200, r.text
    assert r.json()["model"]["model_id"] != "knn-t"


def test_report_removed_after_discovery_is_503(client, api_env):
    import shutil

    shutil.rmtree(api_env.root / "reports" / "sup-fixture")
    r = client.get("/api/v1/analytics/reports/sup-fixture/summary")
    assert r.status_code == 503
    assert r.json()["error"]["code"] == "report_unreadable"


def test_scrub_removes_relative_and_windows_paths():
    data = {
        "a": "outputs/run1/model",
        "b": "./reports/x.json",
        "c": "C:/Users/someone/file",
        "d": "C:\\data",
        "e": "\\\\server\\share",
        "f": "/abs/path",
        "g": "logistic regression",
        "h": "AUROC 0.81 / AUPRC 0.4",
    }
    out = scrub(data)
    assert all(out[k] == "[path removed]" for k in "abcdef")
    assert out["g"] == "logistic regression" and out["h"] == data["h"]
