"""SHAP generation, additivity, output spaces, calibration limits and name alignment."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit, logit
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline

from sepsis_synth.calibration import Calibrator
from sepsis_synth.explain_shap import (
    EXPLAINERS,
    OUTPUT_SPACE,
    UnsupportedModelError,
    algorithm_of,
    explain,
    model_output,
    sample_background,
    uncalibrated_probability,
)

ALL = list(EXPLAINERS)


def _rows(data, n=12):
    return data.splits.test.iloc[:n]


@pytest.mark.parametrize("name", ALL)
def test_additivity_in_declared_output_space(name, xai_data, xai_artifacts, xai_background):
    art = xai_artifacts(name)
    cols = art.feature_columns
    n = 3 if EXPLAINERS[name] == "permutation" else 12
    bg = (
        xai_background[cols].iloc[:25]
        if EXPLAINERS[name] == "permutation"
        else (xai_background[cols])
    )
    e = explain(art.pipeline, _rows(xai_data, n)[cols], bg)
    assert e.algorithm == name and e.output_space == OUTPUT_SPACE[name]
    assert e.values.shape == (n, len(cols))
    recon = e.base_values + e.values.sum(axis=1)
    np.testing.assert_allclose(recon, e.output, atol=5e-5)
    assert e.additivity_max_error < 5e-5


@pytest.mark.parametrize("name", ALL)
def test_output_space_matches_uncalibrated_pipeline_probability(name, xai_data, xai_artifacts):
    art = xai_artifacts(name)
    X = _rows(xai_data)[art.feature_columns]
    score = model_output(art.pipeline, X)
    p = uncalibrated_probability(score, OUTPUT_SPACE[name])
    np.testing.assert_allclose(p, art.pipeline.predict_proba(X)[:, 1], atol=1e-5)
    # ...and the artifact's calibrated probability is the calibrator applied to it.
    np.testing.assert_allclose(art.calibrator.transform(p), art.predict_proba(X), atol=1e-5)


def test_linear_contributions_align_with_feature_names(xai_data, xai_artifacts, xai_background):
    """LR SHAP for feature j is coef_j * (z_j - mean_background z_j) on the scaled input."""
    art = xai_artifacts("logistic_regression")
    cols = art.feature_columns
    X = _rows(xai_data)[cols]
    e = explain(art.pipeline, X, xai_background[cols])
    assert e.feature_names == cols
    pre = art.pipeline[:-1]
    z, zb = pre.transform(X), pre.transform(xai_background[cols])
    coef = art.pipeline.named_steps["clf"].coef_.ravel()
    np.testing.assert_allclose(e.values, coef * (z - zb.mean(axis=0)), atol=1e-9)
    frame = e.frame()
    assert list(frame.columns) == cols
    j = cols.index("lactate_last")
    np.testing.assert_allclose(frame["lactate_last"], e.values[:, j])


def test_tree_feature_order_follows_input_columns(xai_data, xai_artifacts):
    """Contributions are attached to the right names: a feature the model never splits on
    gets zero for every row."""
    art = xai_artifacts("decision_tree")
    e = explain(art.pipeline, _rows(xai_data)[art.feature_columns], None)
    used = set(np.flatnonzero(art.pipeline.named_steps["clf"].tree_.feature >= 0))
    split_feats = {
        art.feature_columns[i]
        for i in art.pipeline.named_steps["clf"].tree_.feature[list(used)]
        if i >= 0
    }
    unused = [c for c in art.feature_columns if c not in split_feats]
    assert unused
    assert np.allclose(e.frame()[unused].to_numpy(), 0.0)


def test_xgboost_background_is_not_silently_subsampled(xai_data, xai_artifacts):
    """Regression: SHAP subsamples a bare background array to 100 rows. The base value of
    interventional tree SHAP must equal the mean margin over the *whole* background."""
    from sepsis_synth.explain_shap import sample_background

    art = xai_artifacts("xgboost")
    cols = art.feature_columns
    bg = sample_background(xai_data.splits.train, 300, 1, columns=cols)
    assert len(bg) == 300
    e = explain(art.pipeline, _rows(xai_data, 4)[cols], bg)
    assert e.background_size == 300
    np.testing.assert_allclose(e.base_values[0], model_output(art.pipeline, bg).mean(), atol=1e-4)


@pytest.mark.parametrize("name", ["logistic_regression", "xgboost", "hist_gradient_boosting"])
def test_platt_calibrated_log_odds_are_exact_for_logit_space_models(
    name, xai_data, xai_artifacts, xai_background
):
    art = xai_artifacts(name)
    cols = art.feature_columns
    X = _rows(xai_data, 20)[cols]
    e = explain(art.pipeline, X, xai_background[cols])
    cal = e.calibrated(art.calibrator)
    assert cal["space"] == "calibrated_log_odds"
    p = np.clip(art.predict_proba(X), 1e-15, 1 - 1e-15)
    ok = cal["exact_rows"]
    assert ok.any()
    recon = cal["base_values"] + cal["values"].sum(axis=1)
    np.testing.assert_allclose(recon[ok], logit(p)[ok], atol=1e-4)
    np.testing.assert_allclose(cal["values"], art.calibrator.params["a"] * e.values)


@pytest.mark.parametrize("name", ["random_forest", "decision_tree", "knn"])
def test_probability_space_models_never_claim_calibrated_exactness(
    name, xai_data, xai_artifacts, xai_background
):
    art = xai_artifacts(name)
    cols = art.feature_columns
    bg = None if EXPLAINERS[name] == "tree_path_dependent" else xai_background[cols].iloc[:20]
    e = explain(art.pipeline, _rows(xai_data, 3)[cols], bg)
    cal = e.calibrated(art.calibrator)
    assert cal["exact"] is False and "non-linear" in cal["reason"]
    assert "values" not in cal


def test_isotonic_and_clipped_rows_are_not_exact(xai_data, xai_artifacts, xai_background):
    art = xai_artifacts("logistic_regression")
    cols = art.feature_columns
    e = explain(art.pipeline, _rows(xai_data, 6)[cols], xai_background[cols])
    iso = e.calibrated(Calibrator("isotonic"))
    assert iso["exact"] is False
    # Force one row beyond the calibrator's clip: that row (only) is reported non-exact.
    e.output = e.output.copy()
    e.output[0] = -30.0
    e.values = e.values.copy()
    e.values[0] += (-30.0 - e.base_values[0] - e.values[0].sum()) / len(cols)
    cal = e.calibrated(art.calibrator)
    assert not cal["exact"] and not cal["exact_rows"][0] and cal["exact_rows"][1:].all()
    assert cal["n_clipped"] == 1 and "clip" in cal["reason"]


def test_uncalibrated_probability_spaces():
    s = np.array([-2.0, 0.0, 3.0])
    np.testing.assert_allclose(uncalibrated_probability(s, "log_odds"), expit(s))
    np.testing.assert_allclose(uncalibrated_probability(s, "decision_score"), expit(s))
    np.testing.assert_allclose(uncalibrated_probability(s, "probability"), s)


def test_background_rules(xai_data, xai_artifacts, xai_background):
    art = xai_artifacts("logistic_regression")
    cols = art.feature_columns
    X = _rows(xai_data, 2)[cols]
    with pytest.raises(ValueError, match="background"):
        explain(art.pipeline, X, None)
    with pytest.raises(ValueError, match="columns"):
        explain(art.pipeline, X, xai_background[cols[::-1]])
    with pytest.raises(ValueError, match="no rows"):
        explain(art.pipeline, X.iloc[:0], xai_background[cols])
    # Path-dependent trees need none, and ignore nothing from test data.
    rf = xai_artifacts("random_forest")
    assert explain(rf.pipeline, X, None).background_size == 0


def test_sample_background_is_reproducible_and_training_only(xai_data):
    train = xai_data.splits.train
    a = sample_background(train, 40, 3)
    b = sample_background(train, 40, 3)
    c = sample_background(train, 40, 4)
    pd.testing.assert_frame_equal(a, b)
    assert not a.index.equals(c.index)
    assert set(a.index) <= set(train.index)
    assert len(sample_background(train, 10**6, 3)) == len(train)
    with pytest.raises(ValueError):
        sample_background(train, 0, 3)


def test_unsupported_model_is_rejected_gracefully(xai_data):
    X, y = xai_data.xy("train")
    pipe = Pipeline([("clf", GaussianNB())]).fit(X.fillna(0), y)
    with pytest.raises(UnsupportedModelError):
        algorithm_of(pipe)
    with pytest.raises(ValueError):  # UnsupportedModelError is a ValueError (CLI exit 2)
        explain(pipe, X.fillna(0).iloc[:2], X.fillna(0).iloc[:5])


def test_mean_abs_is_sorted_and_named(xai_data, xai_artifacts):
    art = xai_artifacts("hist_gradient_boosting")
    e = explain(art.pipeline, _rows(xai_data, 30)[art.feature_columns], None)
    m = e.mean_abs()
    assert list(m.index) != [] and m.is_monotonic_decreasing
    assert set(m.index) == set(art.feature_columns)
    np.testing.assert_allclose(m.sum(), np.abs(e.values).mean(axis=0).sum())
