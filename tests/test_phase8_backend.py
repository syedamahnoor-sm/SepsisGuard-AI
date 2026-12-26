"""Phase 8 backend corrections: job slot accounting, version, vanished artifacts."""

from __future__ import annotations

import shutil
import threading
import time

import pytest

import sepsis_synth
from api_support import obs_records
from sepsis_synth.api.errors import TooManyRequestsError
from sepsis_synth.api.services.jobs import JobManager
from sepsis_synth.config import PATIENT_ID


def _wait(pred, timeout=5.0):
    end = time.time() + timeout
    while time.time() < end:
        if pred():
            return True
        time.sleep(0.01)
    return False


def test_version_is_reported(client):
    assert sepsis_synth.__version__ == client.get("/api/v1/health").json()["version"]
    assert tuple(int(x) for x in sepsis_synth.__version__.split(".")) >= (0, 7, 0)


def test_timed_out_job_keeps_its_slot_until_execution_returns():
    release = threading.Event()
    jm = JobManager(workers=1, queue_size=1, timeout=0.05, ttl=60)
    job = jm.submit("t", lambda: release.wait(5))
    assert _wait(lambda: jm.get(job.job_id).status == "failed")  # time limit hit
    assert jm.get(job.job_id).executing
    view = jm.get(job.job_id).view(60)
    assert view["still_executing"] is True and view["result"] is None
    assert jm.counts().get("still_executing") == 1
    with pytest.raises(TooManyRequestsError):  # slot still occupied
        jm.submit("t", lambda: 1)
    release.set()
    assert _wait(lambda: not jm.get(job.job_id).executing)
    ok = jm.submit("t", lambda: 1)  # slot released only now
    assert _wait(lambda: jm.get(ok.job_id).status == "completed")
    jm.shutdown()


def test_cancelled_running_job_keeps_its_slot_until_execution_returns():
    release = threading.Event()
    jm = JobManager(workers=1, queue_size=1, timeout=60, ttl=60)
    job = jm.submit("t", lambda: release.wait(5))
    assert _wait(lambda: jm.get(job.job_id).status == "running")
    jm.cancel(job.job_id)
    assert jm.get(job.job_id).status == "cancelled"
    with pytest.raises(TooManyRequestsError):
        jm.submit("t", lambda: 1)
    release.set()
    assert _wait(lambda: not jm.get(job.job_id).executing)
    assert jm.get(job.job_id).status == "cancelled"
    jm.submit("t", lambda: 1)
    jm.shutdown()


def test_retries_of_a_timed_out_request_do_not_pile_up_executions():
    """Same-key retries are refused while the earlier run still executes, so at most one
    execution of that request exists at a time even with free queue slots."""
    started, release = [], threading.Event()

    def work():
        started.append(time.time())
        release.wait(5)

    jm = JobManager(workers=2, queue_size=8, timeout=0.05, ttl=60)
    jm.submit("t", work, key="k")
    assert _wait(lambda: len(started) == 1)
    assert _wait(lambda: jm.list()[0].status == "failed")
    for _ in range(5):
        with pytest.raises(TooManyRequestsError):
            jm.submit("t", work, key="k")
    time.sleep(0.1)
    assert len(started) == 1
    release.set()
    assert _wait(lambda: not jm.list()[0].executing)
    jm.submit("t", lambda: 1, key="k")  # allowed again once it returned
    jm.shutdown()


def test_expired_record_is_kept_while_still_executing():
    release = threading.Event()
    jm = JobManager(workers=1, queue_size=1, timeout=0.05, ttl=0.01)
    job = jm.submit("t", lambda: release.wait(5))
    assert _wait(lambda: jm.get(job.job_id).status == "failed")
    time.sleep(0.05)  # beyond the TTL
    assert jm.get(job.job_id).executing  # not deleted, still counted
    release.set()
    jm.shutdown()


def test_job_view_exposes_still_executing(client):
    r = client.get("/api/v1/explain/global/knn-t")
    assert r.status_code == 202
    job = client.get(f"/api/v1/jobs/{r.json()['job_id']}").json()
    assert "still_executing" in job and job["still_executing"] is False


def test_model_removed_before_first_load_is_503(client, api_env):
    shutil.rmtree(api_env.root / "models" / "lr-t")
    obs = api_env.data.observations
    pid = obs[PATIENT_ID].iloc[0]
    r = client.post(
        "/api/v1/predict/history",
        json={
            "model_id": "lr-t",
            "patient_id": pid,
            "observations": obs_records(obs[obs[PATIENT_ID] == pid], 3),
        },
    )
    assert r.status_code == 503
    assert r.json()["error"]["code"] == "model_unavailable"
    models = {m["model_id"]: m for m in client.get("/api/v1/models").json()["items"]}
    assert models["lr-t"]["status"] == "integrity_failed"
    client.post("/api/v1/admin/refresh", json={})
    assert client.get("/api/v1/models/lr-t").status_code == 404


def test_report_listing_survives_removed_report(client, api_env):
    shutil.rmtree(api_env.root / "reports" / "unsup-fixture")
    assert client.get("/api/v1/analytics/reports").status_code == 200
    r = client.get("/api/v1/analytics/reports/unsup-fixture/clustering")
    assert r.status_code == 503
    client.post("/api/v1/admin/refresh", json={})
    assert client.get("/api/v1/analytics/reports/unsup-fixture/clustering").status_code == 404


@pytest.fixture
def cohort_id(client):
    r = client.post(
        "/api/v1/cohorts/generate",
        json={"name": "search", "n_patients": 20, "hours": 24, "seed": 9},
    )
    assert r.status_code == 201, r.text
    return r.json()["cohort_id"]


def test_patient_search_and_age_filters(client, cohort_id):
    all_ = client.get("/api/v1/patients", params={"limit": 50, "cohort_id": cohort_id}).json()
    pid = all_["items"][1]["patient_id"]
    r = client.get("/api/v1/patients", params={"q": pid[-3:], "cohort_id": cohort_id}).json()
    assert pid in [i["patient_id"] for i in r["items"]]
    assert all(pid[-3:] in i["patient_id"] for i in r["items"])
    ages = sorted(i["age"] for i in all_["items"])
    lo, hi = ages[len(ages) // 4], ages[3 * len(ages) // 4]
    params = {"min_age": lo, "max_age": hi, "limit": 50, "cohort_id": cohort_id}
    r = client.get("/api/v1/patients", params=params).json()
    assert r["total"] == sum(lo <= a <= hi for a in ages)
    assert all(lo <= i["age"] <= hi for i in r["items"])
    # pagination applies after filtering
    params = {"min_age": lo, "limit": 2, "offset": 2, "cohort_id": cohort_id}
    r1 = client.get("/api/v1/patients", params=params).json()
    assert r1["total"] == sum(a >= lo for a in ages) and len(r1["items"]) <= 2


def test_patient_filter_validation(client, cohort_id):
    c = {"cohort_id": cohort_id}
    assert client.get("/api/v1/patients", params={"q": "../x", **c}).status_code == 422
    r = client.get("/api/v1/patients", params={"min_age": 60, "max_age": 20, **c})
    assert r.status_code == 422
    assert client.get("/api/v1/patients", params={"q": "ZZZ", **c}).json()["total"] == 0


def test_limits_endpoint_reports_enforced_limits(client, api_env):
    full = client.get("/api/v1/limits").json()
    from sepsis_synth.config import DEFAULT_VALID_RANGES

    assert full["valid_ranges"]["lactate"] == list(map(float, DEFAULT_VALID_RANGES["lactate"]))
    assert set(full["valid_ranges"]) == set(DEFAULT_VALID_RANGES)
    body = full["limits"]
    s = api_env.settings
    assert body["max_text_chars"] == s.max_text_chars
    assert body["max_steps_per_request"] == s.max_steps_per_request
    assert body["max_cohort_patients"] == s.max_cohort_patients
    assert all(isinstance(v, int | float) for v in body.values())
    assert not any("dir" in k or "path" in k or "host" in k for k in body)


# --- concurrent global-explanation cache (found by the Phase 8 browser tests) -------


def test_concurrent_global_cache_writes_do_not_collide(client, monkeypatch):
    """Two writers of the same cache entry used one shared temporary file; when both
    wrote before either renamed it, the second rename raised FileNotFoundError (500)."""
    from pathlib import Path

    svc = client.app.state.svc.explain
    barrier = threading.Barrier(2, timeout=5)
    real_write = Path.write_text

    def write_then_wait(self, *a, **k):
        n = real_write(self, *a, **k)
        if self.name.endswith(".tmp"):
            barrier.wait()  # force the interleaving: both temp files exist before renames
        return n

    monkeypatch.setattr(Path, "write_text", write_then_wait)
    errors: list[BaseException] = []

    def store(i: int) -> None:
        try:
            svc._store("race-key", {"writer": i})
        except BaseException as e:  # pragma: no cover - this is the bug being guarded
            errors.append(e)

    threads = [threading.Thread(target=store, args=(i,)) for i in range(2)]
    [t.start() for t in threads]
    [t.join(10) for t in threads]
    assert errors == []
    path = svc._cache_path("race-key")
    assert path.is_file() and real_write is not None
    assert not list(path.parent.glob(f"{path.name}.*.tmp"))  # no temp files left behind


def test_concurrent_global_requests_compute_once(client, monkeypatch):
    svc = client.app.state.svc.explain
    calls = []
    real = svc._compute_global

    def slow_compute(entry, art, split):
        calls.append(1)
        time.sleep(0.3)
        return real(entry, art, split)

    monkeypatch.setattr(svc, "_compute_global", slow_compute)
    out: list[int] = []

    def go() -> None:
        out.append(client.get("/api/v1/explain/global/lr-t").status_code)

    threads = [threading.Thread(target=go) for _ in range(3)]
    [t.start() for t in threads]
    [t.join(120) for t in threads]
    assert out == [200, 200, 200]
    assert len(calls) == 1  # single flight: the others reused the cached result


def test_http_same_key_global_job_is_429_while_timed_out_run_still_executes(client, monkeypatch):
    """Review finding: HTTP-level check of the slot rule and of `still_executing`."""
    svc = client.app.state.svc
    release = threading.Event()
    started = threading.Event()

    def blocking_compute(entry, art, split):
        started.set()
        release.wait(30)
        return {"never": "cached"}

    monkeypatch.setattr(svc.explain, "_compute_global", blocking_compute)
    monkeypatch.setattr(svc.jobs, "timeout", 0.2)
    try:
        first = client.get("/api/v1/explain/global/knn-t")
        assert first.status_code == 202
        job_id = first.json()["job_id"]
        assert started.wait(10)

        def timed_out_still_running() -> bool:
            j = client.get(f"/api/v1/jobs/{job_id}").json()
            return j["status"] == "failed" and j["still_executing"] is True

        assert _wait(timed_out_still_running)
        again = client.get("/api/v1/explain/global/knn-t")
        assert again.status_code == 429, again.text
    finally:
        release.set()
    assert _wait(lambda: client.get(f"/api/v1/jobs/{job_id}").json()["still_executing"] is False)
    # The slot is free again and the discarded result was not cached.
    assert client.get("/api/v1/explain/global/knn-t").status_code == 202


def test_global_key_locks_are_pruned(client):
    svc = client.app.state.svc.explain
    assert client.get("/api/v1/explain/global/lr-t").status_code == 200
    assert svc._key_locks == {}
