"""Phase 8.8: monitoring reads are side-effect-free; only sync/control/step advance the clock.

The replay clock is still wall-clock driven (elapsed seconds x speed) with the same bounded,
anchor-based catch-up. These tests pin down that reads never move it or record alerts, that
polling with many small syncs gives exactly the same replay and alerts as one catch-up,
and that concurrent syncs cannot duplicate steps or alerts.
"""

from __future__ import annotations

import threading

import pandas as pd
import pytest

from sepsis_synth.config import PATIENT_ID, TIMESTAMP
from sepsis_synth.early_warning import AlertPolicy, generate_alerts
from sepsis_synth.persistence import load_artifact

API = "/api/v1"


@pytest.fixture
def cohort_id(client):
    r = client.post(
        f"{API}/cohorts/generate",
        json={
            "name": "sync",
            "n_patients": 8,
            "hours": 36,
            "seed": 11,
            "deterioration_fraction": 0.6,
        },
    )
    return r.json()["cohort_id"]


@pytest.fixture
def clock(monkeypatch):
    import sepsis_synth.api.services.simulation as sim

    c = {"t": 10_000.0}
    monkeypatch.setattr(sim.time, "time", lambda: c["t"])
    return c


def _running(client, cohort_id, **kw):
    body = {
        "cohort_id": cohort_id,
        "model_id": "xgb-t",
        "n_patients": 4,
        "threshold": 0.05,
        "cooldown_hours": 3,
        **kw,
    }
    r = client.post(f"{API}/simulations", json=body)
    assert r.status_code == 201, r.text
    sid = r.json()["session_id"]
    assert client.post(f"{API}/simulations/{sid}/start").status_code == 200
    return sid, r.json()["patients"]


def _alerts(client, sid):
    items, offset = [], 0
    while True:
        page = client.get(
            f"{API}/alerts", params={"session_id": sid, "limit": 50, "offset": offset}
        ).json()
        items += page["items"]
        offset += 50
        if offset >= page["total"]:
            break
    return sorted(
        (a["patient_id"], a["observation_time"], round(a["probability"], 9)) for a in items
    )


def test_reads_never_advance_the_clock_or_record_alerts(client, cohort_id, clock):
    sid, patients = _running(client, cohort_id, speed=4.0)
    client.post(f"{API}/simulations/{sid}/sync")
    clock["t"] += 2.0  # 8 pending one-hour steps
    pid = patients[0]["patient_id"]
    first = client.get(f"{API}/simulations/{sid}").json()
    risk0 = client.get(f"{API}/simulations/{sid}/patients/{pid}/risk").json()
    for _ in range(5):
        assert client.get(f"{API}/simulations/{sid}").json() == first
        client.get(f"{API}/simulations/{sid}/patients/{pid}/observations")
        client.get(f"{API}/simulations/{sid}/patients/{pid}/risk")
        client.get(f"{API}/dashboard/summary", params={"session_id": sid})
        client.get(f"{API}/alerts", params={"session_id": sid})
    after = client.get(f"{API}/simulations/{sid}").json()
    assert after["current_time"] == first["current_time"]
    assert after["alerts"] == first["alerts"]
    assert after["clock"] == {"pending_steps": 8, "sync_required": True}
    risk = client.get(f"{API}/simulations/{sid}/patients/{pid}/risk").json()
    assert risk == risk0


def test_polling_with_small_syncs_equals_one_catch_up(client, cohort_id, clock):
    # Two sessions over the same patients and policy: one polled every second, one synced
    # once. Same wall-clock elapsed -> same simulated time and exactly the same alerts.
    a, patients = _running(client, cohort_id, speed=3.0)
    pids = [p["patient_id"] for p in patients]
    b, _ = _running(client, cohort_id, speed=3.0, patient_ids=pids, n_patients=None)
    for _ in range(9):  # 9 s x 3 h/s = 27 steps; each poll applies 3 (< cap of 10)
        clock["t"] += 1.0
        client.post(f"{API}/simulations/{a}/sync")
    for _ in range(3):  # 27 steps with a cap of 10 per sync -> three syncs
        sb = client.post(f"{API}/simulations/{b}/sync").json()
    sa = client.get(f"{API}/simulations/{a}").json()
    assert sa["current_time"] == sb["current_time"]
    assert sb["clock"]["pending_steps"] == 0
    assert _alerts(client, a) and _alerts(client, a) == _alerts(client, b)


def test_concurrent_syncs_apply_each_step_once(client, cohort_id, clock, api_env):
    sid, patients = _running(client, cohort_id, speed=5.0)
    clock["t"] += 2.0  # 10 steps pending: exactly one sync's worth
    svc = client.app.state.svc.simulation
    errors: list[BaseException] = []

    def go():
        try:
            svc.sync(sid)
        except BaseException as e:  # pragma: no cover - surfaced below
            errors.append(e)

    threads = [threading.Thread(target=go) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    s = client.get(f"{API}/simulations/{sid}").json()
    start = pd.Timestamp(s["start_time"])
    assert pd.Timestamp(s["current_time"]) == start + pd.Timedelta(hours=9)
    got = _alerts(client, sid)
    assert len(got) == len(set((p, t) for p, t, _ in got))  # no duplicates
    # And they are exactly the shared early-warning alerts on the revealed rows.
    now = pd.Timestamp(s["current_time"])
    ds = client.app.state.svc.cohorts.dataset(cohort_id)
    pids = [p["patient_id"] for p in patients]
    rev = ds.observations[
        ds.observations[PATIENT_ID].isin(pids) & (ds.observations[TIMESTAMP] <= now)
    ]
    preds = load_artifact(api_env.root / "models" / "xgb-t").predict_observations(
        rev.drop(columns="risk_label")
    )
    ref = generate_alerts(preds, AlertPolicy(0.05, 3))
    ref = ref[ref["alert"]]
    assert sorted((p, t) for p, t, _ in got) == sorted(
        (p, ts.isoformat()) for p, ts in zip(ref[PATIENT_ID], ref[TIMESTAMP], strict=True)
    )


def test_sync_is_a_no_op_unless_running(client, cohort_id, clock):
    sid, _ = _running(client, cohort_id, speed=2.0)
    clock["t"] += 2.0
    s = client.post(f"{API}/simulations/{sid}/pause").json()  # pause applies elapsed steps first
    paused_at = s["current_time"]
    clock["t"] += 30.0
    s = client.post(f"{API}/simulations/{sid}/sync").json()
    assert s["current_time"] == paused_at and s["clock"]["pending_steps"] == 0
    # Manual stepping is unchanged.
    s = client.post(f"{API}/simulations/{sid}/step", json={"steps": 2}).json()
    assert pd.Timestamp(s["current_time"]) == pd.Timestamp(paused_at) + pd.Timedelta(hours=2)
    assert client.post(f"{API}/simulations/sim-{'0' * 16}/sync").status_code == 404


def test_pending_steps_never_exceed_what_remains(client, cohort_id, clock):
    sid, _ = _running(client, cohort_id, speed=10.0)
    clock["t"] += 1_000.0
    s = client.get(f"{API}/simulations/{sid}").json()
    hours = (pd.Timestamp(s["end_time"]) - pd.Timestamp(s["start_time"])) / pd.Timedelta(hours=1)
    assert 0 < s["clock"]["pending_steps"] <= hours + 1
    for _ in range(10):
        s = client.post(f"{API}/simulations/{sid}/sync").json()
        if s["status"] == "completed":
            break
    assert s["status"] == "completed" and s["clock"] == {"pending_steps": 0, "sync_required": False}


def test_state_reads_clock_and_alerts_under_one_lock(client, cohort_id, clock, monkeypatch):
    """Review finding: state() must not pair an old clock with alerts a concurrent sync
    recorded after it, so it reads the session row and its alerts under the session lock."""
    sid, _ = _running(client, cohort_id)
    clock["t"] += 8
    svc = client.app.state.svc.simulation
    svc.sync(sid)
    held: list[bool] = []
    real_list, real_counts = svc.storage.list_alerts, svc.storage.alert_counts

    def list_alerts(*a, **k):
        held.append(svc._lock(sid).locked())
        return real_list(*a, **k)

    def alert_counts(*a, **k):
        held.append(svc._lock(sid).locked())
        return real_counts(*a, **k)

    monkeypatch.setattr(svc.storage, "list_alerts", list_alerts)
    monkeypatch.setattr(svc.storage, "alert_counts", alert_counts)
    st = svc.state(sid)
    assert held == [True, True]
    assert all(
        p["last_alert_time"] is None or p["last_alert_time"] <= st["current_time"]
        for p in st["patients"]
    )
