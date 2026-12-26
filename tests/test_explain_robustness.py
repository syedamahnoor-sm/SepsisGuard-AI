"""Robustness checks and regressions found while running the Phase 6 experiment."""

from __future__ import annotations

import numpy as np
import pytest

from sepsis_synth import explain_robustness as rb
from sepsis_synth.config import LABEL, PATIENT_ID, TIMESTAMP
from sepsis_synth.explain_global import (
    feature_permutation_importance,
    group_permutation_importance,
)
from sepsis_synth.explain_local import PredictionExplainer
from sepsis_synth.explain_shap import explain, model_output


def test_deterministic_explainers_are_exactly_repeatable(xai_data, xai_artifacts, xai_background):
    r = rb.repeatability(xai_artifacts("xgboost"), xai_data.splits.test.iloc[:10], xai_background)
    assert r["same_seed_max_abs_diff"] == 0 and r["different_seed_max_abs_diff"] == 0


def test_permutation_explainer_is_seed_reproducible(xai_data, xai_artifacts, xai_background):
    r = rb.repeatability(
        xai_artifacts("knn"), xai_data.splits.test.iloc[:2], xai_background.iloc[:15]
    )
    assert r["method"] == "permutation" and r["same_seed_max_abs_diff"] == 0


def test_background_sensitivity(xai_data, xai_artifacts):
    r = rb.background_sensitivity(
        xai_artifacts("logistic_regression"),
        xai_data.splits.test.iloc[:20],
        xai_data.splits.train,
        sizes=(10, 50),
        n_draws=2,
    )
    assert r["applicable"] and len(r["draws"]) == 4
    assert all(-1 <= d["spearman_global_vs_ref"] <= 1 for d in r["draws"])
    na = rb.background_sensitivity(
        xai_artifacts("random_forest"), xai_data.splits.test.iloc[:5], xai_data.splits.train
    )
    assert na["applicable"] is False and "path-dependent" in na["reason"]


def test_seed_stability(xai_data, xai_artifacts, xai_background):
    from sepsis_synth.explain_models import fit_artifact

    r = rb.seed_stability(
        lambda n, s: fit_artifact(n, xai_data, seed=s, calibration="none"),
        ["decision_tree"],
        (1, 2),
        xai_data.splits.test.iloc[:20],
        xai_background,
    )
    d = r["decision_tree"]
    assert len(d["top5_per_seed"]) == 2 and -1 <= d["spearman_mean"] <= 1


def test_correlation_effects(xai_data, xai_artifacts):
    art = xai_artifacts("logistic_regression")
    X, y = xai_data.xy("validation", art.feature_columns)
    pi = feature_permutation_importance(art.pipeline, X, y, n_repeats=2, max_rows=300)
    gpi = group_permutation_importance(art.pipeline, X, y, n_repeats=2, max_rows=300)
    r = rb.correlation_effects(X, pi, gpi)
    assert "temperature" in r["by_group"]
    t = r["by_group"]["temperature"]
    assert 0 <= t["median_abs_correlation"] <= t["max_abs_correlation"] <= 1


def test_missing_and_unusual_sums_every_feature_of_a_signal(
    xai_data, xai_artifacts, xai_background
):
    """Regression: the signal-level contribution must sum over *all* features derived
    from the signal (not only those that happen to be in the top-k list)."""
    ex = PredictionExplainer(xai_artifacts("logistic_regression"), xai_background, top_k=3)
    pos = xai_data.splits.test[xai_data.splits.test[LABEL] == 1].iloc[0]
    r = rb.missing_and_unusual(ex, xai_data.observations, pos[PATIENT_ID], pos[TIMESTAMP])
    m = r["missing_lactate_12h"]
    assert m["missing_features_after"] >= m["missing_features_before"]
    # Recompute the lactate total independently from a full SHAP vector.
    obs = xai_data.observations
    o = obs[(obs[PATIENT_ID] == pos[PATIENT_ID]) & (obs[TIMESTAMP] <= pos[TIMESTAMP])]
    row = ex._patient_features(o, pos[PATIENT_ID], None).iloc[[-1]]
    full = ex.shap(row).frame().iloc[0]
    expected = full[[c for c in full.index if c.startswith("lactate_")]].sum()
    assert m["signal_contribution_before"]["lactate"] == pytest.approx(expected)
    u = r["unusual_valid_values"]
    assert set(u["signal_contribution_after"]) == {"heart_rate", "temperature"}
    assert u["additivity_error_after"] < 1e-6


def test_model_disagreement_reports_honestly(xai_data, xai_artifacts, xai_background):
    a, b = xai_artifacts("logistic_regression"), xai_artifacts("xgboost")
    r = rb.model_disagreement(
        a, b, xai_data.splits.test.iloc[:80], xai_background, xai_background, tol=0.05
    )
    assert r["models"] == ["logistic_regression", "xgboost"] and r["same_output_space"]
    if r["n_similar_risk"]:
        assert 0 <= r["top5_jaccard_mean"] <= 1
        ex = r["example"]
        assert abs(ex["p_a"] - ex["p_b"]) <= 0.05


def test_xgboost_margin_is_float64_for_calibrated_exactness(
    xai_data, xai_artifacts, xai_background
):
    """Regression: a float32 margin lost tail precision in expit/logit and pushed the
    calibrated-space error above tolerance."""
    art = xai_artifacts("xgboost")
    X = xai_data.splits.test[art.feature_columns]
    assert model_output(art.pipeline, X.iloc[:3]).dtype == np.float64
    e = explain(art.pipeline, X, xai_background[art.feature_columns])
    cal = e.calibrated(art.calibrator)
    assert cal["max_error"] < 1e-4
    assert cal["exact_rows"].sum() == len(X) - cal["n_clipped"]


def test_nlp_probes_negated_and_historical_are_distinct():
    from dataclasses import replace

    from sepsis_synth.experiment import PHASE3_GENERATOR
    from sepsis_synth.explain_experiment import ExplainConfig, _nlp_section

    r = _nlp_section(ExplainConfig(generator=replace(PHASE3_GENERATOR, n_patients=20)))
    notes = r["note_explanations"]
    assert notes["negated"]["text"] != notes["historical"]["text"]
    # The probes are drawn from generator flags: negation without history, and vice versa.
    from sepsis_synth.nlp_experiment import QUICK as NLP_QUICK
    from sepsis_synth.text_generator import generate_text_dataset

    df = generate_text_dataset(replace(NLP_QUICK.text, seed=42))
    flags = df.drop_duplicates("text").set_index("text")[["has_negation", "has_history"]]
    neg = flags.loc[notes["negated"]["text"]]
    hist = flags.loc[notes["historical"]["text"]]
    assert bool(neg["has_negation"]) and not bool(neg["has_history"])
    assert bool(hist["has_history"]) and not bool(hist["has_negation"])
