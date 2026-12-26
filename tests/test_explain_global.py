"""Feature groups, permutation importance and model-specific importance."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from sepsis_synth.explain_global import (
    GROUPS,
    TIMING_SHORTCUT,
    aggregate_groups,
    count_shortcut_columns,
    feature_group,
    feature_groups,
    feature_permutation_importance,
    group_permutation_importance,
    model_specific_importance,
)


def test_every_feature_has_exactly_one_group(xai_data):
    groups = feature_groups(xai_data.columns)
    flat = [c for cols in groups.values() for c in cols]
    assert sorted(flat) == sorted(xai_data.columns)
    assert set(groups) <= set(GROUPS)


@pytest.mark.parametrize(
    ("name", "group"),
    [
        ("hours_since_admission", "admission_timing"),
        ("age", "static"),
        ("heart_rate_last", "cardiovascular"),
        ("mean_arterial_pressure_mean_6h", "cardiovascular"),
        ("respiratory_rate_min_3h", "respiratory"),
        ("oxygen_saturation_last", "respiratory"),
        ("temperature_max_12h", "temperature"),
        ("lactate_last", "laboratory"),
        ("wbc_count_last", "laboratory"),
        ("wbc_count_count", "missingness_frequency"),
        ("lactate_missing", "missingness_frequency"),
        ("heart_rate_hours_since", "missingness_frequency"),
        ("lactate_delta", "temporal_trends"),
        ("heart_rate_trend_6h", "temporal_trends"),
        ("temperature_std_12h", "temporal_trends"),
    ],
)
def test_feature_group_rules(name, group):
    assert feature_group(name) == group


def test_count_shortcuts_exclude_wbc_level(xai_data):
    counts = count_shortcut_columns(xai_data.columns)
    assert len(counts) == 9
    assert "wbc_count" not in counts and "wbc_count_count" in counts
    assert all(c.endswith("_count") for c in counts)
    assert TIMING_SHORTCUT == ["hours_since_admission"]


def test_group_aggregation_preserves_row_totals():
    cols = ["heart_rate_last", "heart_rate_delta", "lactate_last", "age"]
    vals = np.array([[1.0, -0.5, 2.0, 0.1], [0.0, 0.3, -1.0, -0.2]])
    g = aggregate_groups(vals, cols)
    np.testing.assert_allclose(g.sum(axis=1), vals.sum(axis=1))
    assert g.loc[0, "cardiovascular"] == 1.0 and g.loc[0, "temporal_trends"] == -0.5
    with pytest.raises(ValueError):
        aggregate_groups(vals, cols[:3])


def test_permutation_importance_variability_and_reproducibility(xai_data, xai_artifacts):
    art = xai_artifacts("logistic_regression")
    X, y = xai_data.xy("validation", art.feature_columns)
    a = feature_permutation_importance(art.pipeline, X, y, n_repeats=3, seed=1, max_rows=400)
    b = feature_permutation_importance(art.pipeline, X, y, n_repeats=3, seed=1, max_rows=400)
    pd.testing.assert_frame_equal(a, b)
    assert {"mean", "std", "group"} <= set(a.columns)
    assert (a["std"] >= 0).all() and a["mean"].is_monotonic_decreasing
    assert 0 < a.attrs["baseline_auprc"] <= 1 and a.attrs["n_rows"] <= 400
    assert set(a.index) == set(art.feature_columns)


def test_group_permutation_importance_covers_groups(xai_data, xai_artifacts):
    art = xai_artifacts("hist_gradient_boosting")
    X, y = xai_data.xy("validation", art.feature_columns)
    g = group_permutation_importance(art.pipeline, X, y, n_repeats=2, seed=1, max_rows=400)
    assert set(g.index) == set(feature_groups(art.feature_columns))
    assert (g["std"] >= 0).all()
    assert g["n_features"].sum() == len(art.feature_columns)


def test_permutation_importance_rejects_single_class(xai_data, xai_artifacts):
    art = xai_artifacts("logistic_regression")
    X, _ = xai_data.xy("validation", art.feature_columns)
    with pytest.raises(ValueError):
        feature_permutation_importance(art.pipeline, X, np.zeros(len(X)), n_repeats=2)


def test_model_specific_importance(xai_artifacts):
    lr = model_specific_importance(
        xai_artifacts("logistic_regression").pipeline,
        xai_artifacts("logistic_regression").feature_columns,
    )
    assert lr["available"] and "coefficient_per_sd" in lr["table"].columns
    np.testing.assert_allclose(
        lr["table"]["odds_ratio_per_sd"], np.exp(lr["table"]["coefficient_per_sd"])
    )
    rf_art = xai_artifacts("random_forest")
    rf = model_specific_importance(rf_art.pipeline, rf_art.feature_columns)
    assert rf["available"] and abs(rf["table"]["impurity_importance"].sum() - 1) < 1e-6
    assert "impurity" in rf["caveat"].lower()
    xgb_art = xai_artifacts("xgboost")
    xg = model_specific_importance(xgb_art.pipeline, xgb_art.feature_columns)
    assert xg["available"] and {"gain", "weight", "cover"} <= set(xg["table"].columns)
    assert set(xg["table"].index) <= set(xgb_art.feature_columns)
    hgb_art = xai_artifacts("hist_gradient_boosting")
    hg = model_specific_importance(hgb_art.pipeline, hgb_art.feature_columns)
    assert hg["available"] is False and hg["reason"]
