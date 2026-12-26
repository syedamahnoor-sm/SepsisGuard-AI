"""Phase 7: model registry, integrity, provenance and trusted loading."""

from __future__ import annotations

import json
from dataclasses import replace

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from sepsis_synth.api.registry import ModelRegistry
from sepsis_synth.config import PATIENT_ID
from sepsis_synth.persistence import load_artifact
from sepsis_synth.provenance import (
    BACKGROUND_FILE,
    SPLIT_FILE,
    save_artifact_with_provenance,
    verify_provenance,
)


def test_bootstrap_models_have_deep_verified_provenance(api_base):
    assert set(api_base["statuses"].values()) == {"verified"}


def test_list_and_detail(client):
    body = client.get("/api/v1/models").json()
    ids = {m["model_id"]: m for m in body["items"]}
    assert set(ids) == {"lr-t", "xgb-t", "knn-t", "legacy-lr", "legacy-rf"}
    assert ids["lr-t"]["provenance_status"] == "verified"
    assert ids["legacy-lr"]["provenance_status"] == "unverifiable"
    assert ids["lr-t"]["algorithm"] == "logistic_regression"
    assert ids["lr-t"]["loaded"] is False  # lazy: nothing unpickled at discovery
    d = client.get("/api/v1/models/legacy-lr").json()
    assert d["provenance"]["status"] == "unverifiable"
    assert "cannot be verified" in d["provenance"]["reasons"][0]
    d = client.get("/api/v1/models/lr-t").json()
    assert d["feature_schema"]["feature_columns"]
    assert d["provenance"]["summary"]["n_patients"]["train"] > 0
    assert d["evaluation_summary"]["validation_metrics"]["auroc"] is not None


def test_lazy_load_and_cache(client, api_env):
    obs = api_env.data.observations
    pid = obs[PATIENT_ID].iloc[0]
    from api_support import obs_records

    rows = obs_records(obs[obs[PATIENT_ID] == pid], 3)
    client.post(
        "/api/v1/predict/history",
        json={"model_id": "lr-t", "patient_id": pid, "observations": rows},
    )
    ids = {m["model_id"]: m["loaded"] for m in client.get("/api/v1/models").json()["items"]}
    assert ids["lr-t"] is True and ids["xgb-t"] is False


def test_deep_provenance_check_via_api(client):
    d = client.get("/api/v1/models/lr-t", params={"deep_provenance": True}).json()
    assert d["provenance"]["status"] == "verified" and d["provenance"]["deep"] is True
    assert d["provenance"]["checks"]["deep_background_values"] is True


@pytest.mark.parametrize("bad", ["UPPER", "a" * 65, "..", "a.b", "-x", "lr t"])
def test_invalid_model_ids_rejected(client, bad):
    r = client.get(f"/api/v1/models/{bad}")
    assert r.status_code in (404, 422)
    r = client.post("/api/v1/predict", json={"model_id": bad, "observation": {}})
    assert r.status_code == 422


@pytest.mark.parametrize(
    "path",
    ["/api/v1/models/..%2F..%2Fetc", "/api/v1/models/%2e%2e", "/api/v1/explain/global/..%2Fmodels"],
)
def test_path_traversal_rejected(client, path):
    r = client.get(path)
    assert r.status_code in (404, 422)
    assert "root:" not in r.text


def test_unknown_model_404(client):
    r = client.get("/api/v1/models/nope")
    assert r.status_code == 404 and r.json()["error"]["code"] == "model_not_found"


def test_tampered_model_file_is_unavailable(api_env):
    p = api_env.root / "models" / "lr-t" / "model.joblib"
    p.write_bytes(p.read_bytes() + b"tamper")
    with TestClient(api_env.app()) as c:
        m = c.get("/api/v1/models/lr-t").json()
        assert m["status"] == "integrity_failed"
        r = c.post("/api/v1/predict", json={"model_id": "lr-t", "observation": {}})
        assert r.status_code in (422, 503)
        ready = c.get("/api/v1/ready").json()
        assert ready["status"] == "degraded"
        assert {"model_id": "lr-t", "status": "integrity_failed"} in ready["components"]["models"][
            "unavailable"
        ]


def test_tampered_after_discovery_is_refused_at_load(api_env):
    """The hash is checked again when the pickle is actually loaded."""
    from api_support import obs_records

    app = api_env.app()
    with TestClient(app) as c:
        p = api_env.root / "models" / "xgb-t" / "model.joblib"
        p.write_bytes(p.read_bytes() + b"x")
        obs = api_env.data.observations
        pid = obs[PATIENT_ID].iloc[0]
        r = c.post(
            "/api/v1/predict/history",
            json={
                "model_id": "xgb-t",
                "patient_id": pid,
                "observations": obs_records(obs[obs[PATIENT_ID] == pid], 2),
            },
        )
        assert r.status_code == 503 and r.json()["error"]["code"] == "model_unavailable"


def test_symlinked_and_odd_directories_are_ignored(api_env, tmp_path):
    from api_support import make_directory_link

    outside = tmp_path / "outside_model"
    import shutil

    shutil.copytree(api_env.root / "models" / "lr-t", outside)
    make_directory_link(outside, api_env.root / "models" / "linked")
    shutil.copytree(api_env.root / "models" / "lr-t", api_env.root / "models" / "Bad.Name")
    reg = ModelRegistry(api_env.root / "models")
    reg.refresh()
    ids = {e.model_id for e in reg.entries()}
    assert "linked" not in ids and "Bad.Name" not in ids


def test_unsupported_schema_and_algorithm(api_env):
    meta_path = api_env.root / "models" / "legacy-lr" / "metadata.json"
    meta = json.loads(meta_path.read_text())
    meta_path.write_text(json.dumps({**meta, "artifact_schema_version": "9.9"}))
    reg = ModelRegistry(api_env.root / "models")
    reg.refresh()
    e = {x.model_id: x for x in reg.entries()}["legacy-lr"]
    assert e.status == "invalid" and "schema" in e.reason


def test_tampered_background_fails_provenance(api_env):
    bg = api_env.root / "models" / "lr-t" / BACKGROUND_FILE
    bg.write_text(bg.read_text().replace("SYN-", "SYN-", 1) + "\n")
    rep = verify_provenance(api_env.root / "models" / "lr-t")
    assert rep.status == "failed" and rep.checks["background_sha256"] is False


def test_tampered_split_fails_provenance(api_env):
    sp = api_env.root / "models" / "lr-t" / SPLIT_FILE
    doc = json.loads(sp.read_text())
    doc["patient_ids"]["train"].append("SYN-99999")
    sp.write_text(json.dumps(doc))
    assert verify_provenance(api_env.root / "models" / "lr-t").status == "failed"


def test_background_from_non_training_patients_is_refused(api_env, tmp_path):
    data = api_env.data
    art = load_artifact(api_env.root / "models" / "lr-t")
    test_rows = data.splits.test.head(5)
    with pytest.raises(ValueError, match="non-training"):
        save_artifact_with_provenance(
            art,
            tmp_path / "m",
            splits=data.splits,
            background=test_rows,
            generator=None,
            split_params={},
            training_seed=1,
        )


def test_deep_check_detects_altered_background_values(api_env):
    """File-level checks pass after hashes are rewritten, but the deep check regenerates
    the training cohort and finds values that did not come from it."""
    from sepsis_synth.persistence import _sha256

    d = api_env.root / "models" / "lr-t"
    bg = pd.read_csv(d / BACKGROUND_FILE)
    col = bg.columns[3]
    bg[col] = bg[col] + 1.0
    bg.to_csv(d / BACKGROUND_FILE, index=False, float_format="%.17g")
    meta = json.loads((d / "metadata.json").read_text())
    meta["provenance"]["background_sha256"] = _sha256(d / BACKGROUND_FILE)
    (d / "metadata.json").write_text(json.dumps(meta))
    assert verify_provenance(d).status == "verified"
    deep = verify_provenance(d, deep=True)
    assert deep.status == "failed" and deep.checks["deep_background_values"] is False


def test_run_experiment_saves_provenance(tmp_path):
    from sepsis_synth.experiment import QUICK, run_experiment
    from sepsis_synth.tuning import SearchConfig

    cfg = replace(
        QUICK,
        generator=replace(QUICK.generator, n_patients=50, hours=30),
        algorithms=("logistic_regression",),
        search=SearchConfig(cv_folds=2),
        calibration_methods=("none",),
        n_jobs=1,
    )
    report = run_experiment(cfg, output_dir=tmp_path, make_plots=False)
    rep = verify_provenance(report["artifacts"]["model_dir"], deep=True)
    assert rep.status == "verified", rep.reasons
    split = json.loads((tmp_path / "model" / SPLIT_FILE).read_text())
    bg = pd.read_csv(tmp_path / "model" / BACKGROUND_FILE)
    assert set(bg[PATIENT_ID]) <= set(split["patient_ids"]["train"])


def test_explain_cli_uses_verified_stored_background(api_env, tmp_path, capsys):
    """Backward-compatible CLI: no --background needed when provenance is verified."""
    from sepsis_synth.cli import main
    from sepsis_synth.export import write_csv

    data = api_env.data
    test_ids = sorted(data.splits.patient_ids()["test"])
    obs = data.observations[data.observations[PATIENT_ID].isin(test_ids)]
    write_csv(obs, tmp_path / "test_obs.csv")
    rc = main(
        [
            "explain-prediction",
            "--model",
            str(api_env.root / "models" / "lr-t"),
            "--input",
            str(tmp_path / "test_obs.csv"),
            "--patient-id",
            test_ids[0],
            "--output",
            str(tmp_path / "x.json"),
        ]
    )
    assert rc == 0, capsys.readouterr().err
    rc = main(
        [
            "explain-prediction",
            "--model",
            str(api_env.root / "models" / "legacy-lr"),
            "--input",
            str(tmp_path / "test_obs.csv"),
            "--patient-id",
            test_ids[0],
            "--output",
            str(tmp_path / "y.json"),
        ]
    )
    assert rc == 2 and "--background" in capsys.readouterr().err
