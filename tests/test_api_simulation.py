"""Phase 7: monitoring simulation, temporal safety, isolation, alerts and acknowledgement."""

from __future__ import annotations

import itertools

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from sepsis_synth.config import PATIENT_ID, TIMESTAMP
from sepsis_synth.early_warning import AlertPolicy, generate_alerts
from sepsis_synth.persistence import load_artifact


@pytest.fixture
def cohort_id(client):
    r = client.post(
        "/api/v1/cohorts/generate",
        json={
            "name": "sim",
            "n_patients": 8,
            "hours": 36,
            "seed": 11,
            "deterioration_fraction": 0.6,
        },
    )
    return r.json()["cohort_id"]


def _create(client, cohort_id, **kw):
    body = {"cohort_id": cohort_id, "model_id": "xgb-t", "n_patients": 4, **kw}
    r = client.post("/api/v1/simulations", json=body)
    assert r.status_code == 201, r.text
    return r.json()


def test_create_reveals_nothing_until_first_step(client, cohort_id):
    s = _create(client, cohort_id)
    assert s["status"] == "paused" and s["current_time"] is None and s["progress"] == 0
    assert all(
        p["n_revealed_observations"] == 0 and p["latest_prediction"] is None for p in s["patients"]
    )
    s = client.post(f"/api/v1/simulations/{s['session_id']}/step", json={"steps": 1}).json()
    assert s["current_time"] == s["start_time"]


def test_no_future_observations_or_predictions(client, api_env, cohort_id):
    s = _create(client, cohort_id)
    sid = s["session_id"]
    s = client.post(f"/api/v1/simulations/{sid}/step", json={"steps": 10}).json()
    now = pd.Timestamp(s["current_time"])
    for p in s["patients"]:
        if p["latest_observation"]:
            assert pd.Timestamp(p["latest_observation"]["timestamp"]) <= now
            assert pd.Timestamp(p["latest_prediction"]["timestamp"]) <= now
        obs = client.get(
            f"/api/v1/simulations/{sid}/patients/{p['patient_id']}/observations",
            params={"limit": 50},
        ).json()
        assert all(pd.Timestamp(o["timestamp"]) <= now for o in obs["items"])
        risk = client.get(f"/api/v1/simulations/{sid}/patients/{p['patient_id']}/risk").json()
        assert all(pd.Timestamp(x["timestamp"]) <= now for x in risk["points"])
    # Predictions equal those from data truncated at `now` (nothing later leaked in).
    app = client.app
    ds = app.state.svc.cohorts.dataset(cohort_id)
    pid = s["patients"][0]["patient_id"]
    trunc = ds.observations[
        (ds.observations[PATIENT_ID] == pid) & (ds.observations[TIMESTAMP] <= now)
    ].drop(columns="risk_label")
    art = load_artifact(api_env.root / "models" / "xgb-t")
    expected = art.predict_observations(trunc)["probability"].tolist()
    risk = client.get(f"/api/v1/simulations/{sid}/patients/{pid}/risk").json()
    assert [x["probability"] for x in risk["points"]] == pytest.approx(expected)


def test_explanation_uses_only_revealed_data(client, cohort_id):
    s = _create(client, cohort_id)
    sid = s["session_id"]
    pid = s["patients"][0]["patient_id"]
    r = client.post(f"/api/v1/simulations/{sid}/patients/{pid}/explain")
    assert r.status_code == 409  # nothing revealed yet
    s = client.post(f"/api/v1/simulations/{sid}/step", json={"steps": 6}).json()
    e = client.post(f"/api/v1/simulations/{sid}/patients/{pid}/explain").json()
    assert pd.Timestamp(e["timestamp"]) <= pd.Timestamp(s["current_time"])
    assert e["api"]["warnings"] == []  # different cohort definition: not in-sample


def test_sessions_are_isolated(client, cohort_id):
    a = _create(client, cohort_id, n_patients=2)
    b = _create(client, cohort_id, patient_ids=["SYN-00005", "SYN-00006"])
    client.post(f"/api/v1/simulations/{a['session_id']}/step", json={"steps": 10})
    b_state = client.get(f"/api/v1/simulations/{b['session_id']}").json()
    assert b_state["current_time"] is None
    assert [p["patient_id"] for p in b_state["patients"]] == ["SYN-00005", "SYN-00006"]
    assert b_state["alerts"]["total"] == 0
    alerts_b = client.get("/api/v1/alerts", params={"session_id": b["session_id"]}).json()
    assert alerts_b["total"] == 0
    r = client.get(f"/api/v1/simulations/{b['session_id']}/patients/SYN-00001/risk")
    assert r.status_code == 404  # patient belongs to the other session only


def test_alerts_follow_policy_and_cooldown(client, api_env, cohort_id):
    s = _create(client, cohort_id, cooldown_hours=4, threshold=0.05)
    sid = s["session_id"]
    for _ in range(4):
        s = client.post(f"/api/v1/simulations/{sid}/step", json={"steps": 10}).json()
    now = pd.Timestamp(s["current_time"])
    alerts = client.get("/api/v1/alerts", params={"session_id": sid, "limit": 50}).json()
    assert alerts["total"] > 0
    # Same alerts as the shared early-warning logic applied to revealed predictions.
    ds = client.app.state.svc.cohorts.dataset(cohort_id)
    pids = [p["patient_id"] for p in s["patients"]]
    rev = ds.observations[
        ds.observations[PATIENT_ID].isin(pids) & (ds.observations[TIMESTAMP] <= now)
    ].drop(columns="risk_label")
    preds = load_artifact(api_env.root / "models" / "xgb-t").predict_observations(rev)
    ref = generate_alerts(preds, AlertPolicy(0.05, 4))
    ref = ref[ref["alert"]]
    got = sorted((a["patient_id"], a["observation_time"]) for a in alerts["items"])
    want = sorted((p, t.isoformat()) for p, t in zip(ref[PATIENT_ID], ref[TIMESTAMP], strict=True))
    assert got == want
    for pid in pids:
        times = sorted(
            pd.Timestamp(a["observation_time"]) for a in alerts["items"] if a["patient_id"] == pid
        )
        assert all((b - a) >= pd.Timedelta(hours=4) for a, b in itertools.pairwise(times))
    a0 = alerts["items"][0]
    assert a0["model_id"] == "xgb-t" and a0["threshold"] == 0.05
    assert a0["kind"] == "model_risk_alert" and "not a diagnosis" in a0["note"]


def test_acknowledgement_and_filters(client, cohort_id):
    s = _create(client, cohort_id, threshold=0.05)
    sid = s["session_id"]
    client.post(f"/api/v1/simulations/{sid}/step", json={"steps": 10})
    client.post(f"/api/v1/simulations/{sid}/step", json={"steps": 10})
    items = client.get("/api/v1/alerts", params={"session_id": sid}).json()["items"]
    assert items
    aid = items[0]["alert_id"]
    first = client.post(f"/api/v1/alerts/{aid}/acknowledge", json={"note": "seen"}).json()
    again = client.post(f"/api/v1/alerts/{aid}/acknowledge", json={"note": "other"}).json()
    assert first["acknowledged_at"] and again["acknowledged_note"] == "seen"
    acked = client.get("/api/v1/alerts", params={"acknowledged": True}).json()
    assert [a["alert_id"] for a in acked["items"]] == [aid]
    pid = items[0]["patient_id"]
    by_pid = client.get("/api/v1/alerts", params={"patient_id": pid}).json()["items"]
    assert by_pid and all(a["patient_id"] == pid for a in by_pid)
    cat = items[0]["risk_category"]
    by_cat = client.get("/api/v1/alerts", params={"risk_category": cat}).json()["items"]
    assert all(a["risk_category"] == cat for a in by_cat)
    assert client.post("/api/v1/alerts/999999/acknowledge", json={}).status_code == 404
    assert client.get("/api/v1/alerts", params={"risk_category": "x'; DROP"}).status_code == 422


def test_reset_clears_alerts_and_rewinds(client, cohort_id):
    s = _create(client, cohort_id, threshold=0.05)
    sid = s["session_id"]
    client.post(f"/api/v1/simulations/{sid}/step", json={"steps": 10})
    s = client.post(f"/api/v1/simulations/{sid}/reset").json()
    assert s["current_time"] is None and s["alerts"]["total"] == 0 and s["status"] == "paused"


def test_lazy_clock_start_pause_speed(client, cohort_id, monkeypatch):
    import sepsis_synth.api.services.simulation as sim

    clock = {"t": 1_000.0}
    monkeypatch.setattr(sim.time, "time", lambda: clock["t"])
    s = _create(client, cohort_id, speed=2.0)
    sid = s["session_id"]
    client.post(f"/api/v1/simulations/{sid}/start")
    clock["t"] += 3.0  # 3 s x 2 h/s = 6 one-hour steps
    # Phase 8.8: reads are side-effect-free; they report the pending steps instead.
    before = client.get(f"/api/v1/simulations/{sid}").json()
    assert before["current_time"] is None and before["clock"] == {
        "pending_steps": 6,
        "sync_required": True,
    }
    s = client.post(f"/api/v1/simulations/{sid}/sync").json()
    assert s["status"] == "running"
    start = pd.Timestamp(s["start_time"])
    assert pd.Timestamp(s["current_time"]) == start + pd.Timedelta(hours=5)
    assert s["clock"]["pending_steps"] == 0
    clock["t"] += 100.0  # would be 200 steps: capped at max_steps_per_request per sync
    s = client.post(f"/api/v1/simulations/{sid}/sync").json()
    assert pd.Timestamp(s["current_time"]) == start + pd.Timedelta(hours=15)
    s = client.post(f"/api/v1/simulations/{sid}/pause").json()
    paused_at = s["current_time"]
    clock["t"] += 50.0
    assert client.get(f"/api/v1/simulations/{sid}").json()["current_time"] == paused_at
    s = client.put(f"/api/v1/simulations/{sid}/speed", json={"speed": 0.5}).json()
    assert s["speed"] == 0.5


def test_limits_and_completion(client, cohort_id):
    s = _create(client, cohort_id)
    sid = s["session_id"]
    assert client.post(f"/api/v1/simulations/{sid}/step", json={"steps": 11}).status_code == 413
    for _ in range(10):
        s = client.post(f"/api/v1/simulations/{sid}/step", json={"steps": 10}).json()
        if s["status"] == "completed":
            break
    assert s["status"] == "completed" and s["progress"] == 1.0
    assert s["current_time"] == s["end_time"]
    assert client.post(f"/api/v1/simulations/{sid}/step", json={"steps": 1}).status_code == 409
    assert client.post(f"/api/v1/simulations/{sid}/start").status_code == 409
    r = client.post("/api/v1/simulations", json={"cohort_id": cohort_id, "n_patients": 6})
    assert r.status_code == 413  # max_session_patients = 5
    r = client.post(
        "/api/v1/simulations", json={"cohort_id": cohort_id, "patient_ids": ["SYN-09999"]}
    )
    assert r.status_code == 422
    _create(client, cohort_id)
    _create(client, cohort_id)
    r = client.post("/api/v1/simulations", json={"cohort_id": cohort_id, "n_patients": 1})
    assert r.status_code == 429  # max_sessions = 3
    assert client.delete(f"/api/v1/simulations/{sid}").status_code == 204
    assert client.get(f"/api/v1/simulations/{sid}").status_code == 404
    assert client.post("/api/v1/simulations/sim-bad/step", json={}).status_code == 422


def test_restart_pauses_running_sessions(api_env, client, cohort_id):
    s = _create(client, cohort_id)
    client.post(f"/api/v1/simulations/{s['session_id']}/start")
    with TestClient(api_env.app()) as c2:
        st = c2.get(f"/api/v1/simulations/{s['session_id']}").json()
    assert st["status"] == "paused"
