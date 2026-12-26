"""Phase 7: prediction endpoints, request validation and limits."""

from __future__ import annotations

import json

import numpy as np
import pytest

from api_support import obs_records
from sepsis_synth.config import PATIENT_ID, TIMESTAMP
from sepsis_synth.persistence import load_artifact


@pytest.fixture
def patient(api_env):
    obs = api_env.data.observations
    pid = sorted(obs[PATIENT_ID].unique())[3]
    return pid, obs[obs[PATIENT_ID] == pid].sort_values(TIMESTAMP)


def test_single_observation_is_flagged(client, patient):
    _, obs = patient
    r = client.post(
        "/api/v1/predict", json={"model_id": "lr-t", "observation": obs_records(obs, 1)[0]}
    )
    assert r.status_code == 200
    body = r.json()
    assert body["result"]["history"]["type"] == "single_observation"
    assert "single observation without history" in body["result"]["warnings"][0]
    p = body["result"]["predictions"][0]
    assert 0 <= p["probability"] <= 1 and p["risk_category"] in ("low", "moderate", "high")
    assert body["model"]["provenance_status"] == "verified"
    assert "not diagnoses" in body["disclaimer"]


def test_history_matches_artifact_and_is_causal(client, patient, api_env):
    pid, obs = patient
    rows = obs_records(obs, 20)
    r = client.post(
        "/api/v1/predict/history",
        json={"model_id": "xgb-t", "patient_id": pid, "observations": rows},
    )
    assert r.status_code == 200
    points = r.json()["result"]["predictions"]
    assert len(points) == 20 and r.json()["result"]["history"]["type"] == "history"
    art = load_artifact(api_env.root / "models" / "xgb-t")
    expected = art.predict_observations(obs.head(20).drop(columns="risk_label"))
    assert np.allclose([p["probability"] for p in points], expected["probability"])
    # Causality: the prediction at row 10 is identical with or without later rows.
    r10 = client.post(
        "/api/v1/predict/history",
        json={"model_id": "xgb-t", "patient_id": pid, "observations": rows[:11], "output": "last"},
    )
    assert r10.json()["result"]["predictions"][0]["probability"] == pytest.approx(
        points[10]["probability"]
    )


def test_default_model_uses_preference(client, patient):
    pid, obs = patient
    client.put("/api/v1/preferences", json={"selected_model_id": "knn-t"})
    r = client.post(
        "/api/v1/predict/history", json={"patient_id": pid, "observations": obs_records(obs, 3)}
    )
    assert r.json()["model"]["model_id"] == "knn-t"
    r = client.put("/api/v1/preferences", json={"selected_model_id": "missing-model"})
    assert r.status_code == 404


def test_batch(client, api_env):
    obs = api_env.data.observations
    pids = sorted(obs[PATIENT_ID].unique())[:3]
    body = {
        "model_id": "lr-t",
        "patients": [
            {"patient_id": p, "observations": obs_records(obs[obs[PATIENT_ID] == p], 10)}
            for p in pids
        ],
    }
    r = client.post("/api/v1/predict/batch", json=body)
    assert r.status_code == 200
    out = r.json()
    assert out["n_patients"] == 3 and out["n_rows"] == 30
    assert [x["patient_id"] for x in out["results"]] == pids
    assert all(len(x["predictions"]) == 1 for x in out["results"])  # output=last default


def test_batch_limits(client, api_env):
    obs = api_env.data.observations
    pids = sorted(obs[PATIENT_ID].unique())[:4]
    rows = {p: obs_records(obs[obs[PATIENT_ID] == p], 5) for p in pids}
    r = client.post(
        "/api/v1/predict/batch",
        json={"patients": [{"patient_id": p, "observations": rows[p]} for p in pids]},
    )
    assert r.status_code == 413  # max_batch_patients = 3
    big = obs_records(obs[obs[PATIENT_ID] == pids[0]])
    many = (big * 20)[:150]
    for i, row in enumerate(many):
        row["timestamp"] = f"2025-01-{1 + i // 24:02d}T{i % 24:02d}:00:00"
    r = client.post(
        "/api/v1/predict/batch",
        json={"patients": [{"patient_id": p, "observations": many} for p in pids[:3]]},
    )
    assert r.status_code == 413  # 450 rows > max_batch_rows = 300
    r = client.post(
        "/api/v1/predict/batch",
        json={
            "patients": [
                {"patient_id": pids[0], "observations": rows[pids[0]]},
                {"patient_id": pids[0], "observations": rows[pids[0]]},
            ]
        },
    )
    assert r.status_code == 422 and r.json()["error"]["code"] == "duplicate_patient"


def test_history_limit(client, patient):
    pid, obs = patient
    row = obs_records(obs, 1)[0]
    rows = []
    for i in range(201):
        rows.append({**row, "timestamp": f"2025-01-{1 + i // 24:02d}T{i % 24:02d}:00:00"})
    r = client.post("/api/v1/predict/history", json={"patient_id": pid, "observations": rows})
    assert r.status_code == 413


def test_duplicate_timestamps_rejected(client, patient):
    pid, obs = patient
    rows = obs_records(obs, 3)
    rows[2]["timestamp"] = rows[1]["timestamp"]
    r = client.post("/api/v1/predict/history", json={"patient_id": pid, "observations": rows})
    assert r.status_code == 422 and r.json()["error"]["code"] == "duplicate_timestamps"


def test_invalid_values_rejected(client, patient):
    pid, obs = patient
    rows = obs_records(obs, 3)
    rows[1]["heart_rate"] = 400.0
    r = client.post("/api/v1/predict/history", json={"patient_id": pid, "observations": rows})
    assert r.status_code == 422
    err = r.json()["error"]
    assert err["code"] == "invalid_observations"
    assert any(d["check"] == "range" and d["column"] == "heart_rate" for d in err["details"])


@pytest.mark.parametrize(
    "mutate",
    [
        lambda o: o.pop("lactate"),  # missing key: no silent default
        lambda o: o.update(extra_field=1),  # unknown field
        lambda o: o.update(age=None),  # missing age
        lambda o: o.update(heart_rate="fast"),  # wrong type
        lambda o: o.update(timestamp="not-a-time"),
    ],
)
def test_malformed_observations(client, patient, mutate):
    _, obs = patient
    row = obs_records(obs, 1)[0]
    mutate(row)
    r = client.post("/api/v1/predict", json={"observation": row})
    assert r.status_code == 422


def test_non_finite_numbers_rejected(client, patient):
    _, obs = patient
    row = obs_records(obs, 1)[0]
    raw = json.dumps({"observation": row}).replace(
        f'"heart_rate": {json.dumps(row["heart_rate"])}', '"heart_rate": NaN'
    )
    r = client.post("/api/v1/predict", content=raw, headers={"Content-Type": "application/json"})
    assert r.status_code == 422


def test_observation_without_vital_signs_rejected(client, patient):
    _, obs = patient
    row = obs_records(obs, 1)[0]
    for k in (
        "heart_rate",
        "oxygen_saturation",
        "temperature",
        "systolic_bp",
        "diastolic_bp",
        "respiratory_rate",
    ):
        row[k] = None
    r = client.post("/api/v1/predict", json={"observation": row})
    assert r.status_code == 422 and "no bedside vital sign" in r.text


def test_missing_values_are_reported_not_hidden(client, patient):
    pid, obs = patient
    rows = obs_records(obs, 3)
    rows[-1]["heart_rate"] = None
    r = client.post("/api/v1/predict/history", json={"patient_id": pid, "observations": rows})
    assert r.status_code == 200
    warns = r.json()["result"]["warnings"]
    assert any("heart_rate" in w and "imputed inside the model pipeline" in w for w in warns)
    assert r.json()["result"]["validation_warnings"]


def test_bad_patient_id(client, patient):
    _, obs = patient
    r = client.post(
        "/api/v1/predict/history",
        json={"patient_id": "../../etc", "observations": obs_records(obs, 2)},
    )
    assert r.status_code == 422


def test_incompatible_feature_schema(api_env, patient):
    from fastapi.testclient import TestClient

    from sepsis_synth.persistence import save_artifact

    art = load_artifact(api_env.root / "models" / "legacy-lr")
    art.feature_columns = [*art.feature_columns, "not_a_real_feature"]
    save_artifact(art, api_env.root / "models" / "schema-mismatch")
    pid, obs = patient
    with TestClient(api_env.app()) as c:
        r = c.post(
            "/api/v1/predict/history",
            json={
                "model_id": "schema-mismatch",
                "patient_id": pid,
                "observations": obs_records(obs, 3),
            },
        )
    assert r.status_code == 422 and r.json()["error"]["code"] == "incompatible_schema"


def test_timezone_aware_timestamps_are_normalised(client, patient):
    pid, obs = patient
    rows = obs_records(obs, 2)
    naive = client.post(
        "/api/v1/predict/history",
        json={"patient_id": pid, "model_id": "lr-t", "observations": rows},
    ).json()
    for r in rows:
        r["timestamp"] = r["timestamp"].replace("T", "T") + "+00:00"
    aware = client.post(
        "/api/v1/predict/history",
        json={"patient_id": pid, "model_id": "lr-t", "observations": rows},
    ).json()
    assert aware["result"]["predictions"] == naive["result"]["predictions"]
