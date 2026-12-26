"""Individual explanations, trajectories, temporal leakage and the 6.0 response schema."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from sepsis_synth.config import HEART_RATE, LACTATE, PATIENT_ID, TIMESTAMP
from sepsis_synth.evaluation import to_jsonable
from sepsis_synth.explain_local import (
    EXPLANATION_SCHEMA_VERSION,
    REQUIRED_PREDICTION_KEYS,
    PredictionExplainer,
    response_json_schema,
    validate_response,
)


@pytest.fixture(scope="module")
def lr_explainer(xai_artifacts, xai_background):
    return PredictionExplainer(xai_artifacts("logistic_regression"), xai_background, top_k=6)


@pytest.fixture(scope="module")
def xgb_explainer(xai_artifacts, xai_background):
    return PredictionExplainer(xai_artifacts("xgboost"), xai_background, top_k=6)


def _test_patient(data, positive=True):
    meta = data.patients.set_index(PATIENT_ID)
    ids = sorted(data.splits.test[PATIENT_ID].unique())
    return next(p for p in ids if bool(meta.loc[p, "deteriorates"]) == positive)


def test_prediction_response_schema_and_content(xai_data, lr_explainer):
    rows = xai_data.splits.test.iloc[:5]
    out = lr_explainer.explain_features(rows)
    assert len(out) == 5
    r = out[0]
    validate_response(r)
    assert r["schema_version"] == EXPLANATION_SCHEMA_VERSION == "6.0"
    assert all(k in r for k in REQUIRED_PREDICTION_KEYS)
    assert r["patient_id"] == rows[PATIENT_ID].iloc[0]
    assert pd.Timestamp(r["timestamp"]) == rows[TIMESTAMP].iloc[0]
    p = r["prediction"]
    art = lr_explainer.artifact
    assert p["calibrated_probability"] == pytest.approx(art.predict_proba(rows.iloc[[0]])[0])
    assert p["alert"] == (p["calibrated_probability"] >= art.threshold)
    assert p["risk_category"] == art.risk_category([p["calibrated_probability"]])[0]
    assert p["model_score_space"] == r["explanation"]["explained_output"] == "log_odds"
    ex = r["explanation"]
    assert abs(ex["base_value"] + ex["contributions_sum"] - ex["model_output"]) < 1e-8
    # Ordering and signs.
    mags = [abs(c["contribution"]) for c in r["top_contributions"]]
    assert mags == sorted(mags, reverse=True) and len(mags) == 6
    assert all(
        c["contribution"] > 0 and c["direction"] == "increases" for c in r["positive_contributions"]
    )
    assert all(
        c["contribution"] < 0 and c["direction"] == "decreases" for c in r["negative_contributions"]
    )
    # Group contributions add up to the same total.
    assert sum(r["group_contributions"].values()) == pytest.approx(ex["contributions_sum"])
    assert r["model"]["explanation_method"] == "linear"
    assert {"shap", "scikit_learn", "sepsis_synth", "schema"} <= set(r["versions"])


def test_observed_values_and_missing_indicators(xai_data, lr_explainer):
    rows = xai_data.splits.test
    row = rows[rows[f"{LACTATE}_missing"] == 1].iloc[[0]]
    r = lr_explainer.explain_features(row)[0]
    assert r["missing_indicators"][LACTATE] is True
    assert f"{LACTATE}_last" in r["missing_features"]
    for c in r["top_contributions"]:
        raw = row[c["feature"]].iloc[0]
        assert c["is_missing"] == bool(pd.isna(raw))
        if not c["is_missing"]:
            assert c["value"] == pytest.approx(float(raw))
        else:
            assert c["value"] is None and "missing" in c["description"]


def test_language_is_not_diagnostic_or_causal(xai_data, lr_explainer):
    r = lr_explainer.explain_features(xai_data.splits.test.iloc[:1])[0]
    assert "not causes" in r["disclaimer"] and "diagnos" in r["disclaimer"]
    text = " ".join([r["summary"], *(c["description"] for c in r["top_contributions"])]).lower()
    for banned in ("diagnosis", "causes", "caused", "sepsis", "has sepsis"):
        assert banned not in text


def test_response_is_strict_json_serialisable(xai_data, xgb_explainer):
    r = xgb_explainer.explain_features(xai_data.splits.test.iloc[:2])[1]
    s = json.dumps(to_jsonable(r), allow_nan=False)
    back = json.loads(s)
    validate_response(back)
    assert back["explanation"]["calibrated_output"]["space"] == "calibrated_log_odds"


def test_calibrated_block_matches_calibrated_probability(xai_data, xgb_explainer):
    from scipy.special import logit

    for r in xgb_explainer.explain_features(xai_data.splits.test.iloc[:10]):
        cal = r["explanation"]["calibrated_output"]
        if cal["exact"]:
            lo = cal["base_value"] + cal["scale"] * r["explanation"]["contributions_sum"]
            assert lo == pytest.approx(logit(r["prediction"]["calibrated_probability"]), abs=1e-4)


def test_probability_space_model_reports_non_exact_calibration(xai_data, xai_artifacts):
    ex = PredictionExplainer(xai_artifacts("random_forest"))  # no background needed
    r = ex.explain_features(xai_data.splits.test.iloc[:1])[0]
    assert r["explanation"]["explained_output"] == "probability"
    assert r["explanation"]["calibrated_output"]["exact"] is False
    assert r["model"]["background_size"] == 0


def test_explainer_input_validation(xai_artifacts, xai_background, xai_data):
    with pytest.raises(ValueError, match="background"):
        PredictionExplainer(xai_artifacts("logistic_regression"))
    with pytest.raises(ValueError, match="top_k"):
        PredictionExplainer(xai_artifacts("xgboost"), xai_background, top_k=0)
    with pytest.raises(ValueError, match="no rows"):
        PredictionExplainer(xai_artifacts("xgboost"), xai_background.iloc[:0])
    ex = PredictionExplainer(xai_artifacts("random_forest"))
    assert ex.explain_features(xai_data.splits.test.iloc[:0]) == []
    with pytest.raises(KeyError):
        ex.explain_observations(xai_data.observations, "NO-SUCH-PATIENT")
    pid = xai_data.observations[PATIENT_ID].iloc[0]
    with pytest.raises(ValueError, match="no observations"):
        ex.explain_observations(xai_data.observations, pid, "1990-01-01")
    from sepsis_synth.persistence import FeatureSchemaError

    with pytest.raises(FeatureSchemaError):
        ex.explain_features(xai_data.splits.test.iloc[:1].drop(columns=["lactate_last"]))


def test_explain_observations_uses_only_history_up_to_timestamp(xai_data, lr_explainer):
    obs = xai_data.observations
    pid = _test_patient(xai_data)
    times = obs.loc[obs[PATIENT_ID] == pid, TIMESTAMP]
    t = times.iloc[len(times) // 2]
    a = lr_explainer.explain_observations(obs, pid, t)
    # Corrupt every later observation drastically: the explanation at t must not change.
    later = (obs[PATIENT_ID] == pid) & (obs[TIMESTAMP] > t)
    obs2 = obs.copy()
    obs2.loc[later, [HEART_RATE, LACTATE]] = [190.0, 15.0]
    b = lr_explainer.explain_observations(obs2, pid, t)
    assert pd.Timestamp(a["timestamp"]) == t
    assert a["prediction"] == b["prediction"]
    assert a["top_contributions"] == b["top_contributions"]


@pytest.mark.parametrize("which", ["logistic_regression", "xgboost", "random_forest"])
def test_trajectory_has_no_dependence_on_future_data(
    which, xai_data, xai_artifacts, xai_background
):
    ex = PredictionExplainer(xai_artifacts(which), xai_background)
    obs = xai_data.observations
    pid = _test_patient(xai_data)
    full = ex.trajectory(obs, pid, patients=xai_data.patients)
    validate_response(full)
    cut = full["points"][len(full["points"]) // 2]["timestamp"]
    part = ex.trajectory(obs, pid, until=cut)
    n = len(part["points"])
    assert 1 < n < len(full["points"])
    for p, q in zip(full["points"][:n], part["points"], strict=True):
        assert p["probability"] == pytest.approx(q["probability"], abs=1e-12)
        assert p["top_features"] == q["top_features"]
        assert p["alert_event"] == q["alert_event"]
        assert p["missing_signals"] == q["missing_signals"]
    assert set(part["alert_events"]) <= set(full["alert_events"])


def test_trajectory_content_and_retrospective_separation(xai_data, xgb_explainer):
    obs = xai_data.observations
    pid = _test_patient(xai_data)
    with_meta = xgb_explainer.trajectory(obs, pid, patients=xai_data.patients)
    without = xgb_explainer.trajectory(obs, pid)
    assert "retrospective" not in without
    retro = with_meta["retrospective"]
    assert retro["available"] and retro["deteriorates"] is True and retro["onset_time"]
    assert "never an input" in retro["note"]
    # Outcome information has no effect on the computed risks or contributions.
    assert [p["probability"] for p in with_meta["points"]] == [
        p["probability"] for p in without["points"]
    ]
    assert with_meta["contribution_matrix"] == without["contribution_matrix"]
    pts = with_meta["points"]
    n_obs = (obs[PATIENT_ID] == pid).sum()
    assert len(pts) == n_obs
    assert all(p["above_threshold"] == (p["probability"] >= with_meta["threshold"]) for p in pts)
    assert all(not p["alert_event"] or p["above_threshold"] for p in pts)
    assert pts[0]["largest_contribution_change"] is None
    assert (
        pts[1]["largest_contribution_change"]["feature"] in xgb_explainer.artifact.feature_columns
    )
    mat = with_meta["contribution_matrix"]
    assert len(mat["values"]) == len(mat["features"]) and len(mat["values"][0]) == len(pts)
    assert len(with_meta["group_matrix"]["values"][0]) == len(pts)
    json.dumps(to_jsonable(with_meta), allow_nan=False)


def test_alert_cooldown_respected(xai_data, xgb_explainer):
    obs = xai_data.observations
    pid = _test_patient(xai_data)
    tr = xgb_explainer.trajectory(obs, pid, cooldown_hours=6.0)
    times = pd.to_datetime(tr["alert_events"])
    assert all(np.diff(times.values) >= np.timedelta64(6, "h"))


def test_validate_response_rejects_malformed(xai_data, lr_explainer):
    good = lr_explainer.explain_features(xai_data.splits.test.iloc[:1])[0]
    for mutate, msg in [
        (lambda r: r.update(schema_version="5.0"), "schema_version"),
        (lambda r: r.update(type="other"), "type"),
        (lambda r: r.pop("disclaimer"), "missing"),
        (lambda r: r["explanation"].update(contributions_sum=99.0), "add up"),
        (lambda r: r["prediction"].update(calibrated_probability=1.5), "range"),
        (lambda r: r["top_contributions"][0].pop("group"), "group"),
    ]:
        bad = json.loads(json.dumps(to_jsonable(good)))
        mutate(bad)
        with pytest.raises(ValueError, match=msg):
            validate_response(bad)


def test_json_schema_describes_required_fields():
    s = response_json_schema()
    assert s["properties"]["schema_version"]["const"] == "6.0"
    assert set(s["required"]) == set(REQUIRED_PREDICTION_KEYS)
    item = s["properties"]["top_contributions"]["items"]
    assert {"feature", "contribution", "is_missing"} <= set(item["required"])
