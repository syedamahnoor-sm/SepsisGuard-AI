"""Regression tests for the confirmed findings of the independent Phase 6 review."""

from __future__ import annotations

from dataclasses import replace

import pytest

from sepsis_synth import explain_experiment as ee
from sepsis_synth.config import PATIENT_ID
from sepsis_synth.experiment import PHASE3_GENERATOR
from sepsis_synth.explain_local import PredictionExplainer

TINY = replace(PHASE3_GENERATOR, n_patients=50, hours=30)


def _cfg(**kw):
    base = dict(
        generator=TINY,
        n_explain=40,
        n_explain_agnostic=4,
        agnostic_background=10,
        background_size=40,
        permutation_repeats=2,
        permutation_rows=300,
        ablation_seeds=(),
        include_nlp=False,
        include_multimodal=False,
        include_robustness=False,
    )
    return ee.ExplainConfig(**{**base, **kw})


def test_agnostic_models_explained_on_a_stratified_random_subset():
    """Finding 1: KNN/SVM used the first rows of an index-sorted sample (no positives,
    few patients). Finding 2: a KNN/SVM primary model crashed on a label-mask mismatch."""
    rep = ee.run_explain(_cfg(algorithms=("knn",), primary="knn"), make_plots=False)
    m = rep["models"]["knn"]
    assert m["n_explained"] == 4
    assert m["explained_positive_share"] == 0.5
    assert m["explained_patients"] >= 2
    by_label = rep["feature_groups"]["primary_mean_signed_by_label"]
    assert set(by_label) == {"0", "1"}


def test_trajectory_matrix_feature_choice_is_labelled_and_values_are_causal(
    xai_data, xai_artifacts, xai_background
):
    """Finding 3: the heatmap's feature choice uses the whole window. It is labelled as a
    retrospective display choice, and every displayed value is still causal."""
    ex = PredictionExplainer(xai_artifacts("logistic_regression"), xai_background)
    obs = xai_data.observations
    pid = sorted(xai_data.splits.test[PATIENT_ID].unique())[0]
    full = ex.trajectory(obs, pid)
    cut = full["points"][len(full["points"]) // 2]["timestamp"]
    part = ex.trajectory(obs, pid, until=cut)
    assert "retrospective display choice" in full["contribution_matrix"]["feature_selection"]
    n = len(part["points"])
    fm, pm = full["contribution_matrix"], part["contribution_matrix"]
    common = set(fm["features"]) & set(pm["features"])
    assert common
    for f in common:
        a = fm["values"][fm["features"].index(f)][:n]
        b = pm["values"][pm["features"].index(f)]
        assert a == pytest.approx(b, abs=1e-12)
    assert full["group_matrix"]["values"][0][:n] == pytest.approx(
        part["group_matrix"]["values"][0], abs=1e-12
    )


def test_background_sensitivity_reports_actual_reference_size(xai_data, xai_artifacts):
    """Finding 4: the reference size was hard-coded to 1000 even for small training sets."""
    from sepsis_synth.explain_robustness import background_sensitivity

    small_train = xai_data.splits.train.iloc[:300]
    r = background_sensitivity(
        xai_artifacts("logistic_regression"),
        xai_data.splits.test.iloc[:5],
        small_train,
        sizes=(20,),
        n_draws=1,
    )
    assert r["reference_background"] == 300
    assert "not disjoint" in r["sampling"]


@pytest.mark.parametrize(("seed", "reused"), [(42, True), (7, False)])
def test_ablation_reuses_cohort_only_when_it_matches_the_seed(seed, reused, monkeypatch):
    """Finding 5: with --seed N != 42 the first ablation seed was labelled 42 but used a
    split seeded with N."""
    calls = {}

    def fake(seeds, generator, algorithms=None, *, first_data=None):
        calls["first_data"] = first_data
        return {"summary": {}, "rows": []}

    monkeypatch.setattr(ee, "run_ablation", fake)
    gen = replace(TINY, seed=42)
    ee.run_explain(
        _cfg(
            generator=gen,
            seed=seed,
            ablation_seeds=(42, 11),
            algorithms=("decision_tree",),
            primary="decision_tree",
        ),
        make_plots=False,
    )
    assert (calls["first_data"] is not None) is reused


def test_xgboost_additivity_tolerance_is_float32_aware(xai_data, xai_artifacts, xai_background):
    """Found in CLI verification: XGBoost's float32 SHAP exceeded a float64-sized
    tolerance (1.06e-5 on a 72-patient model) and crashed explain-global."""
    from sepsis_synth.explain_shap import ADDITIVITY_RTOL, explain

    art = xai_artifacts("xgboost")
    cols = art.feature_columns
    e = explain(art.pipeline, xai_data.splits.test[cols], xai_background[cols])
    assert e.additivity_max_error <= ADDITIVITY_RTOL["xgboost"] * (abs(e.output).max() + 1)
    assert ADDITIVITY_RTOL["xgboost"] <= 1e-5  # still far tighter than SHAP's own 1e-2


def test_additivity_failure_is_a_clean_error(xai_data, xai_artifacts, monkeypatch):
    from sepsis_synth import explain_shap
    from sepsis_synth.explain_shap import AdditivityError, explain

    art = xai_artifacts("decision_tree")
    real = explain_shap.model_output
    monkeypatch.setattr(explain_shap, "model_output", lambda *a, **k: real(*a, **k) + 0.5)
    with pytest.raises(AdditivityError, match="additivity failed"):
        explain(art.pipeline, xai_data.splits.test.iloc[:3][art.feature_columns], None)
    assert issubclass(AdditivityError, ValueError)  # main() maps ValueError to exit 2
