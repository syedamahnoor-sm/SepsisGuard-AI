"""Phase 7: NLP, analytics envelopes, unsupervised results, anomaly scoring, dashboard,
SQLite storage and the API CLI commands."""

from __future__ import annotations

import json
import sqlite3

import pytest
from fastapi.testclient import TestClient

from api_support import obs_records
from sepsis_synth.api.storage import Storage
from sepsis_synth.config import PATIENT_ID, TIMESTAMP


# --- NLP --------------------------------------------------------------------------------
def test_nlp_endpoints(client):
    models = client.get("/api/v1/nlp/models").json()["items"]
    assert [m["model_id"] for m in models] == ["nlp-t"] and models[0]["status"] == "available"
    r = client.post(
        "/api/v1/nlp/classify",
        json={"text": "Febrile with rigors; blood cultures drawn, antibiotics."},
    )
    body = r.json()
    assert r.status_code == 200 and body["predicted_category"] in body["classes"]
    assert body["score_kind"] == "probability"
    assert sum(body["scores"].values()) == pytest.approx(1.0)
    assert "template-generated" in body["warnings"][0] and "not diagnoses" in body["note"]
    c = client.post("/api/v1/nlp/concepts", json={"text": "No fever. Lactate elevated."}).json()
    statuses = {m["concept"]: m["status"] for m in c["mentions"]}
    assert statuses.get("fever") == "negated"
    e = client.post("/api/v1/nlp/explain", json={"text": "fever, tachycardic", "top_k": 3})
    assert e.status_code == 200 and e.json()["additivity_error"] < 1e-8


@pytest.mark.parametrize("text,status", [("", 422), ("   \n", 422), ("x" * 501, 413)])
def test_nlp_input_limits(client, text, status):
    for url in ("/api/v1/nlp/classify", "/api/v1/nlp/concepts", "/api/v1/nlp/explain"):
        assert client.post(url, json={"text": text}).status_code == status


def test_nlp_unknown_and_tampered_text_model(api_env):
    p = api_env.root / "text_models" / "nlp-t" / "text_model.joblib"
    p.write_bytes(p.read_bytes() + b"x")
    with TestClient(api_env.app()) as c:
        assert c.get("/api/v1/nlp/models").json()["items"][0]["status"] == "integrity_failed"
        assert c.post("/api/v1/nlp/classify", json={"text": "fever"}).status_code == 503
        assert (
            c.post("/api/v1/nlp/classify", json={"text": "fever", "model_id": "nope"}).status_code
            == 404
        )
        # Concept extraction is rule-based and needs no model.
        assert c.post("/api/v1/nlp/concepts", json={"text": "fever"}).status_code == 200


# --- analytics -------------------------------------------------------------------------
def test_report_inventory_filters_versions_and_symlinks(api_env, tmp_path):
    from api_support import make_directory_link

    outside = tmp_path / "elsewhere"
    outside.mkdir()
    (outside / "report.json").write_text(
        json.dumps({"schema_version": "3.0", "report_type": "sepsis_synth_experiment"})
    )
    make_directory_link(outside, api_env.root / "reports" / "linked")
    with TestClient(api_env.app()) as c:
        items = c.get("/api/v1/analytics/reports").json()["items"]
    ids = {i["report_id"]: i for i in items}
    assert set(ids) == {"sup-fixture", "unsup-fixture", "explain-fixture", "nlp-fixture"}
    assert ids["sup-fixture"]["schema_version"] == "3.0"
    assert "path" not in ids["sup-fixture"]


def test_sections_are_never_zero_filled(client):
    r = client.get("/api/v1/analytics/reports/sup-fixture/calibration").json()
    assert r["available"] is False and r["data"] is None and r["reason"]
    r = client.get("/api/v1/analytics/reports/sup-fixture/roc_curve").json()
    assert r["available"] is False and "curve points" in r["reason"]
    r = client.get("/api/v1/analytics/reports/explain-fixture/ablation").json()
    assert r["available"] is False
    cm = client.get("/api/v1/analytics/reports/sup-fixture/confusion_matrix").json()
    assert cm["available"] and cm["data"]["matrix"] == [[50, 10], [4, 9]]
    comp = client.get("/api/v1/analytics/reports/sup-fixture/comparison").json()["data"]
    row = comp["table"]["rows"][0]
    assert row["algorithm"] == "xgboost" and row["validation_auroc"] == 0.81
    assert row["validation_recall"] is None  # absent in the report: null, not 0
    nlp = client.get("/api/v1/analytics/reports/nlp-fixture/confusion_matrix").json()
    assert nlp["data"]["matrix"] == [[3, 1], [0, 4]]


def test_paths_are_scrubbed(client):
    r = client.get("/api/v1/analytics/reports/sup-fixture/summary")
    assert "/home/someone" not in r.text and "/abs/secret" not in r.text
    assert "[path removed]" in r.text


def test_unknown_report_and_section(client):
    assert client.get("/api/v1/analytics/reports/nope/summary").status_code == 404
    r = client.get("/api/v1/analytics/reports/sup-fixture/pca")
    assert r.status_code == 404 and r.json()["error"]["code"] == "section_not_found"
    assert client.get("/api/v1/analytics/reports/..%2Fx/summary").status_code in (404, 422)


def test_unsupervised_saved_results(client):
    cl = client.get("/api/v1/unsupervised/clustering").json()
    assert cl["available"] and cl["report_id"] == "unsup-fixture"
    assert cl["data"]["agglomerative"]["supports_prediction_on_unseen"] is False
    assert client.get("/api/v1/unsupervised/pca").json()["data"]["n_components"] == 2
    assert client.get("/api/v1/unsupervised/bogus").status_code == 422


def test_model_curves(client):
    r = client.get("/api/v1/analytics/models/lr-t/curves").json()
    assert r["available"]
    d = r["data"]
    assert len(d["roc"]["fpr"]) == len(d["roc"]["tpr"]) <= 200
    assert d["roc"]["fpr"][0] == 0 and d["roc"]["tpr"][-1] == 1
    assert 0 < d["roc"]["auroc"] <= 1 and d["split"] == "test"
    legacy = client.get("/api/v1/analytics/models/legacy-lr/curves").json()
    assert legacy["available"] is False and "provenance" in legacy["reason"]


# --- anomaly ------------------------------------------------------------------------------
def test_anomaly_statuses(client, api_env):
    obs = api_env.data.observations
    pid = obs[PATIENT_ID].iloc[0]
    rows = obs_records(obs[obs[PATIENT_ID] == pid].sort_values(TIMESTAMP), 6)
    rows[1]["heart_rate"] = 400.0  # outside the plausible range -> invalid
    rows[2]["heart_rate"] = 210.0  # plausible but extreme -> statistical anomaly
    r = client.post("/api/v1/anomaly/score", json={"patient_id": pid, "observations": rows})
    assert r.status_code == 200, r.text
    out = r.json()["rows"]
    assert out[1]["status"] == "invalid_observation" and out[1]["score"] is None
    assert out[1]["invalid_signals"] == ["heart_rate"]
    assert out[2]["status"] == "statistical_anomaly"
    assert out[2]["flagged_signals"][0]["signal"] == "heart_rate"
    assert "not a sepsis prediction" in r.json()["note"]


def test_cohort_patient_anomalies_include_retrospective_artifacts(client):
    cid = client.post(
        "/api/v1/cohorts/generate",
        json={"name": "a", "n_patients": 10, "hours": 30, "seed": 3, "abnormal_rate": 0.05},
    ).json()
    r = client.get(
        "/api/v1/patients/SYN-00001/anomalies", params={"cohort_id": cid["cohort_id"]}
    ).json()
    assert all("retrospective_injected_artifact_signals" in row for row in r["rows"])
    assert "ground truth" in r["retrospective_note"]


def test_anomaly_unavailable_without_fences(api_env):
    (api_env.root / "unsupervised" / "iqr_fences.json").unlink()
    with TestClient(api_env.app()) as c:
        assert c.get("/api/v1/anomaly/detector").json()["available"] is False
        obs = api_env.data.observations
        pid = obs[PATIENT_ID].iloc[0]
        r = c.post(
            "/api/v1/anomaly/score",
            json={"patient_id": pid, "observations": obs_records(obs[obs[PATIENT_ID] == pid], 2)},
        )
        assert r.status_code == 503


# --- dashboard ---------------------------------------------------------------------------
def test_dashboard_without_and_with_session(client):
    d = client.get("/api/v1/dashboard/summary").json()
    assert d["risk_distribution"] is None and d["risk_distribution_reason"]
    assert d["recent_observations"] is None and len(d["models"]) == 5
    cid = client.post(
        "/api/v1/cohorts/generate", json={"name": "d", "n_patients": 5, "hours": 24, "seed": 1}
    ).json()
    s = client.post(
        "/api/v1/simulations",
        json={"cohort_id": cid["cohort_id"], "n_patients": 3, "threshold": 0.05},
    ).json()
    s = client.post(f"/api/v1/simulations/{s['session_id']}/step", json={"steps": 8}).json()
    d = client.get("/api/v1/dashboard/summary").json()
    assert d["risk_distribution"]["n_patients"] == 3
    assert sum(d["risk_distribution"]["counts"].values()) == 3
    assert d["alerts"]["total"] == s["alerts"]["total"]
    assert d["session"]["current_time"] == s["current_time"]
    assert all(r["timestamp"] <= s["current_time"] for r in d["recent_observations"])
    assert d["experiments"]["supervised"] == ["sup-fixture"]


# --- storage -----------------------------------------------------------------------------
def test_storage_schema_parameterised_and_transactions(tmp_path):
    s = Storage(tmp_path / "t.db")
    s.init()
    s.init()  # idempotent
    evil = "x'); DROP TABLE cohorts; --"
    s.insert_cohort(
        {
            "cohort_id": "coh-000000000001",
            "name": evil,
            "generator": {"a": 1},
            "fingerprint": "f",
            "n_patients": 1,
            "n_observations": 1,
        }
    )
    assert s.get_cohort("coh-000000000001")["name"] == evil
    with pytest.raises(RuntimeError), s.transaction() as c:
        c.execute("INSERT INTO preferences(key, value_json) VALUES ('k', '1')")
        raise RuntimeError("rollback")
    assert s.get_preferences() == {}
    assert s.set_preferences({"page_size": 20}) == {"page_size": 20}
    assert s.set_preferences({"page_size": None}) == {}
    with pytest.raises(ValueError):
        s.update_session("sim-x", cohort_id="other")  # not an updatable column
    con = sqlite3.connect(tmp_path / "t.db")
    assert con.execute("SELECT value FROM meta WHERE key='schema_version'").fetchone() == ("1",)


def test_preferences_endpoint(client):
    r = client.put("/api/v1/preferences", json={"page_size": 25, "unknown": 1})
    assert r.status_code == 422
    assert client.put("/api/v1/preferences", json={"page_size": 25}).json() == {"page_size": 25}
    assert client.get("/api/v1/preferences").json() == {"page_size": 25}


# --- CLI -----------------------------------------------------------------------------------
def test_cli_commands(tmp_path, capsys):
    from sepsis_synth.api.bootstrap import _clear, bootstrap
    from sepsis_synth.cli import main

    out = tmp_path / "openapi.json"
    assert main(["export-openapi", "--output", str(out), "--data-dir", str(tmp_path / "d")]) == 0
    doc = json.loads(out.read_text())
    assert "/api/v1/predict/batch" in doc["paths"]
    assert main(["serve", "--host", "0.0.0.0", "--data-dir", str(tmp_path)]) == 2
    assert "loopback" in capsys.readouterr().err
    (tmp_path / "boot" / "models" / "m").mkdir(parents=True)
    (tmp_path / "boot" / "keep.txt").write_text("user file")
    with pytest.raises(ValueError, match="already bootstrapped"):
        bootstrap(tmp_path / "boot", verbose=False)
    removed = _clear(tmp_path / "boot")
    assert removed == ["models/"] and (tmp_path / "boot" / "keep.txt").exists()


def test_nlp_report_exposes_stored_preprocessing_and_exploratory_sections(client):
    """Phase 8.7: sections present in the report are returned as stored; absent ones are
    reported unavailable (never synthesised)."""
    ex = client.get("/api/v1/analytics/reports/nlp-fixture/exploratory").json()
    assert ex["available"] and ex["data"]["corpus"]["top_unigrams"] == [["fever", 3]]
    for section in ("preprocessing_examples", "representations"):
        r = client.get(f"/api/v1/analytics/reports/nlp-fixture/{section}").json()
        assert r["available"] is False and r["data"] is None
    assert client.get("/api/v1/analytics/reports/sup-fixture/exploratory").status_code == 404
