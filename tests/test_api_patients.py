"""Phase 7: synthetic cohorts, patients, pagination and retrospective separation."""

from __future__ import annotations

import sqlite3

import pytest
from fastapi.testclient import TestClient

COHORT = {"name": "unit cohort", "n_patients": 12, "hours": 30, "seed": 7}


@pytest.fixture
def cohort(client):
    r = client.post("/api/v1/cohorts/generate", json=COHORT)
    assert r.status_code == 201, r.text
    return r.json()


def test_generate_and_list(client, cohort):
    assert cohort["n_patients"] == 12 and cohort["cohort_id"].startswith("coh-")
    assert cohort["training_overlap"] == []
    r = client.get("/api/v1/cohorts").json()
    assert r["total"] == 1 and r["items"][0]["cohort_id"] == cohort["cohort_id"]
    assert client.get(f"/api/v1/cohorts/{cohort['cohort_id']}").json() == cohort


def test_same_definition_as_training_cohort_is_flagged(api_env):
    from api_support import GEN
    from sepsis_synth.api.registry import ModelRegistry
    from sepsis_synth.api.services.cohorts import CohortService
    from sepsis_synth.api.storage import Storage

    s = Storage(api_env.root / "app.db")
    s.init()
    reg = ModelRegistry(api_env.root / "models")
    reg.refresh()
    out = CohortService(api_env.settings.resolved(), s, reg).create_from_config(GEN, "train")
    assert set(out["training_overlap"]) == {"lr-t", "xgb-t", "knn-t"}


@pytest.mark.parametrize(
    "change,status",
    [
        ({"n_patients": 41}, 413),
        ({"hours": 49}, 413),
        ({"n_patients": 0}, 422),
        ({"seed": -1}, 422),
        ({"missing_rate": 0.9}, 422),
        ({"name": "../x"}, 422),
        ({"unknown": 1}, 422),
    ],
)
def test_generate_validation(client, change, status):
    assert client.post("/api/v1/cohorts/generate", json={**COHORT, **change}).status_code == status


def test_patients_pagination(client, cohort):
    cid = cohort["cohort_id"]
    page1 = client.get("/api/v1/patients", params={"cohort_id": cid, "limit": 5}).json()
    page3 = client.get(
        "/api/v1/patients", params={"cohort_id": cid, "limit": 5, "offset": 10}
    ).json()
    assert page1["total"] == 12 and len(page1["items"]) == 5 and len(page3["items"]) == 2
    assert page1["items"][0]["patient_id"] < page3["items"][0]["patient_id"]
    for bad, code in (
        ({"limit": 51}, 413),
        ({"limit": 0}, 422),
        ({"offset": -1}, 422),
        ({"limit": "ten"}, 422),
        ({"cohort_id": "coh-bad"}, 422),
    ):
        assert client.get("/api/v1/patients", params=bad).status_code == code, bad


def test_patient_detail_separates_retrospective_outcomes(client, cohort):
    cid = cohort["cohort_id"]
    d = client.get("/api/v1/patients/SYN-00002", params={"cohort_id": cid}).json()
    assert set(d["retrospective"]) >= {"deteriorates", "onset_hour", "n_positive_label_rows"}
    assert "deteriorates" not in {k for k in d if k != "retrospective"}


def test_observations_exclude_labels_by_default(client, cohort):
    cid = cohort["cohort_id"]
    r = client.get(
        "/api/v1/patients/SYN-00001/observations", params={"cohort_id": cid, "limit": 4}
    ).json()
    assert len(r["items"]) == 4 and r["retrospective"] is None
    assert all("risk_label" not in row for row in r["items"])
    r = client.get(
        "/api/v1/patients/SYN-00001/observations",
        params={"cohort_id": cid, "limit": 4, "include_labels": True},
    ).json()
    assert all("risk_label" not in row for row in r["items"])
    assert len(r["retrospective"]["labels"]) == 4


def test_unknown_patient_and_cohort(client, cohort):
    cid = cohort["cohort_id"]
    r = client.get("/api/v1/patients/SYN-09999", params={"cohort_id": cid})
    assert r.status_code == 404 and r.json()["error"]["code"] == "patient_not_found"
    assert client.get("/api/v1/cohorts/coh-000000000000").status_code == 404
    assert client.get("/api/v1/patients/SYN-1").status_code == 422


def test_cohort_regenerated_and_fingerprint_checked(api_env, client, cohort):
    """Cohorts are stored as configurations: a fresh process regenerates the data and
    refuses it if the fingerprint no longer matches."""
    cid = cohort["cohort_id"]
    first = client.get("/api/v1/patients/SYN-00001/observations", params={"cohort_id": cid}).json()
    with TestClient(api_env.app()) as c2:
        again = c2.get("/api/v1/patients/SYN-00001/observations", params={"cohort_id": cid}).json()
    assert again == first
    con = sqlite3.connect(api_env.root / "app.db")
    con.execute("UPDATE cohorts SET fingerprint = 'x' WHERE cohort_id = ?", (cid,))
    con.commit()
    con.close()
    with TestClient(api_env.app()) as c3:
        r = c3.get("/api/v1/patients/SYN-00001", params={"cohort_id": cid})
    assert r.status_code == 503 and r.json()["error"]["code"] == "cohort_not_reproducible"


def test_no_cohort_yet(client):
    r = client.get("/api/v1/patients")
    assert r.status_code == 404 and r.json()["error"]["code"] == "cohort_not_found"
