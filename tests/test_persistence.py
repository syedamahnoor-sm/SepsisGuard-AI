from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from sepsis_synth import (
    FeatureConfig,
    GeneratorConfig,
    ModelArtifact,
    build_features,
    generate_patient_data,
    get_feature_columns,
    load_artifact,
    make_estimator,
    save_artifact,
)
from sepsis_synth.calibration import fit_calibrator
from sepsis_synth.persistence import (
    SECURITY_NOTE,
    ArtifactIntegrityError,
    FeatureSchemaError,
    default_risk_bands,
    validate_risk_bands,
)


@pytest.fixture(scope="module")
def obs():
    return generate_patient_data(
        GeneratorConfig(n_patients=30, hours=16, seed=9, lab_interval_hours=4)
    )


@pytest.fixture(scope="module")
def artifact(obs):
    cfg = FeatureConfig(windows=(3, 6))
    feats = build_features(obs, cfg)
    cols = get_feature_columns(feats)
    pipe = make_estimator("logistic_regression").fit(feats[cols], feats["risk_label"])
    raw = pipe.predict_proba(feats[cols])[:, 1]
    cal = fit_calibrator("sigmoid", raw, feats["risk_label"])
    return ModelArtifact(
        name="logistic_regression",
        pipeline=pipe,
        calibrator=cal,
        threshold=0.4,
        feature_columns=cols,
        feature_config=cfg.to_dict(),
        metadata={"seed": 9},
    )


def test_round_trip_predictions_identical(artifact, obs, tmp_path):
    save_artifact(artifact, tmp_path / "m")
    loaded = load_artifact(tmp_path / "m")
    a = artifact.predict_observations(obs)
    b = loaded.predict_observations(obs)
    pd.testing.assert_frame_equal(a, b)
    assert loaded.threshold == 0.4 and loaded.name == "logistic_regression"
    assert loaded.feature_columns == artifact.feature_columns


def test_metadata_contents(artifact, tmp_path):
    save_artifact(artifact, tmp_path / "m")
    meta = json.loads((tmp_path / "m" / "metadata.json").read_text())
    assert len(meta["model_sha256"]) == 64
    assert meta["security_note"] == SECURITY_NOTE
    assert {"scikit-learn", "xgboost", "numpy", "pandas", "python", "sepsis_synth"} <= set(
        meta["library_versions"]
    )
    assert meta["calibration"]["method"] == "sigmoid"
    assert meta["n_features"] == len(artifact.feature_columns)
    assert meta["seed"] == 9
    assert meta["risk_bands"][-1] == ["high", "inf"]


def test_tampered_model_is_rejected(artifact, tmp_path):
    save_artifact(artifact, tmp_path / "m")
    with (tmp_path / "m" / "model.joblib").open("ab") as fh:
        fh.write(b"tampered")
    with pytest.raises(ArtifactIntegrityError):
        load_artifact(tmp_path / "m")


def test_caller_metadata_cannot_override_hash(artifact, tmp_path):
    artifact.metadata["model_sha256"] = "0" * 64
    try:
        save_artifact(artifact, tmp_path / "m")
        load_artifact(tmp_path / "m")  # must not raise: real hash written last
    finally:
        artifact.metadata.pop("model_sha256")


def test_missing_files(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_artifact(tmp_path / "nothing")


def test_version_mismatch_warns(artifact, tmp_path):
    save_artifact(artifact, tmp_path / "m")
    path = tmp_path / "m" / "metadata.json"
    meta = json.loads(path.read_text())
    meta["library_versions"]["scikit-learn"] = "0.0.1"
    path.write_text(json.dumps(meta))
    with pytest.warns(UserWarning, match="library versions differ"):
        load_artifact(tmp_path / "m")


def test_schema_validation(artifact, obs):
    feats = build_features(obs, FeatureConfig(windows=(3, 6)))
    with pytest.raises(FeatureSchemaError, match="missing"):
        artifact.predict_features(feats.drop(columns=artifact.feature_columns[:2]))
    bad = feats.copy()
    bad[artifact.feature_columns[0]] = "x"
    with pytest.raises(FeatureSchemaError, match="non-numeric"):
        artifact.predict_features(bad)
    # Extra columns are ignored; column order does not matter.
    shuffled = feats[list(reversed(feats.columns))].assign(extra=1.0)
    np.testing.assert_allclose(artifact.predict_proba(shuffled), artifact.predict_proba(feats))


def test_single_patient_matches_batch(artifact, obs):
    batch = artifact.predict_observations(obs)
    single = artifact.predict_observations(obs, patient_ids=["SYN-00003"])
    expected = batch[batch["patient_id"] == "SYN-00003"].reset_index(drop=True)
    pd.testing.assert_frame_equal(single, expected)
    with pytest.raises(KeyError):
        artifact.predict_observations(obs, patient_ids=["SYN-99999"])


def test_prediction_output(artifact, obs):
    preds = artifact.predict_observations(obs)
    assert list(preds.columns) == [
        "patient_id",
        "timestamp",
        "probability",
        "risk_category",
        "alert",
    ]
    assert preds["probability"].between(0, 1).all()
    assert (preds["alert"] == (preds["probability"] >= 0.4)).all()
    assert set(preds["risk_category"]) <= {"low", "moderate", "high"}


def test_risk_categories(artifact):
    cats = artifact.risk_category([0.0, 0.19, 0.2, 0.39, 0.4, 1.0])
    assert cats.tolist() == ["low", "low", "moderate", "moderate", "high", "high"]
    custom = ModelArtifact(
        name="x",
        pipeline=artifact.pipeline,
        calibrator=artifact.calibrator,
        threshold=0.5,
        feature_columns=artifact.feature_columns,
        feature_config=artifact.feature_config,
        risk_bands=[("green", 0.1), ("amber", 0.3), ("red", 0.6), ("black", 1.0)],
    )
    assert custom.risk_category([0.05, 0.2, 0.5, 1.0]).tolist() == [
        "green",
        "amber",
        "red",
        "black",
    ]


def test_risk_band_validation(artifact):
    assert default_risk_bands(0.4)[0] == ("low", 0.2)
    with pytest.raises(ValueError):
        validate_risk_bands([])
    with pytest.raises(ValueError):
        validate_risk_bands([("a", 0.5), ("b", 0.3), ("c", 1.0)])
    with pytest.raises(ValueError):
        validate_risk_bands([("a", 0.5), ("b", 0.9)])
    with pytest.raises(ValueError):
        ModelArtifact(
            name="x",
            pipeline=None,
            calibrator=artifact.calibrator,
            threshold=1.2,
            feature_columns=[],
            feature_config={},
        )
