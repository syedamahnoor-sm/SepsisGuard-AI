from __future__ import annotations

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.utils.class_weight import compute_sample_weight

from sepsis_synth import (
    ALGORITHMS,
    GeneratorConfig,
    build_features,
    generate_patient_data,
    get_feature_columns,
    make_estimator,
)
from sepsis_synth.algorithms import (
    EXTENDED_DISTRIBUTIONS,
    IMBALANCE_HANDLING,
    QUICK_GRIDS,
    SCALED_ALGORITHMS,
    BalancedSampleWeightClassifier,
    DecisionScoreClassifier,
    search_space,
)


@pytest.fixture(scope="module")
def data():
    obs = generate_patient_data(
        GeneratorConfig(
            n_patients=40,
            hours=24,
            seed=5,
            lab_interval_hours=6,
            pre_onset_signal=0.2,
            min_onset_hour=8,
        )
    )
    feats = build_features(obs)
    cols = get_feature_columns(feats)
    return feats[cols], feats["risk_label"].to_numpy()


def test_seven_algorithms():
    assert len(ALGORITHMS) == 7
    assert set(IMBALANCE_HANDLING) == set(ALGORITHMS)
    assert set(QUICK_GRIDS) == set(ALGORITHMS) == set(EXTENDED_DISTRIBUTIONS)


@pytest.mark.parametrize("name", ALGORITHMS)
def test_fit_predict_with_missing_values(data, name):
    x, y = data
    assert x.isna().any().any()
    model = make_estimator(name, seed=0, n_jobs=1).fit(x, y)
    p = model.predict_proba(x)[:, 1]
    assert p.shape == (len(x),)
    assert np.isfinite(p).all() and (p >= 0).all() and (p <= 1).all()
    assert set(np.unique(model.predict(x))) <= {0, 1}


@pytest.mark.parametrize("name", ALGORITHMS)
def test_preprocessing_per_algorithm(name):
    steps = dict(make_estimator(name).steps)
    if name in SCALED_ALGORITHMS:
        assert "scale" in steps and "impute" in steps
    else:
        assert "scale" not in steps and "impute" not in steps  # trees: no scaling


@pytest.mark.parametrize("name", ["random_forest", "decision_tree", "xgboost", "svm"])
def test_reproducible_with_seed(data, name):
    x, y = data
    a = make_estimator(name, seed=3, n_jobs=1).fit(x, y).predict_proba(x)
    b = make_estimator(name, seed=3, n_jobs=1).fit(x, y).predict_proba(x)
    np.testing.assert_array_equal(a, b)


def test_class_imbalance_settings():
    assert make_estimator("logistic_regression")["clf"].class_weight == "balanced"
    assert make_estimator("decision_tree")["clf"].class_weight == "balanced"
    assert make_estimator("random_forest")["clf"].class_weight == "balanced_subsample"
    assert make_estimator("svm")["clf"].estimator.class_weight == "balanced"
    assert make_estimator("hist_gradient_boosting")["clf"].class_weight == "balanced"
    assert isinstance(make_estimator("xgboost")["clf"], BalancedSampleWeightClassifier)


def test_balanced_weights_come_from_fit_data(data):
    """The XGBoost wrapper computes weights from the y it is fitted on (per fold)."""
    x, y = data
    seen = {}

    class Spy:
        def __init__(self):
            pass

        def get_params(self, deep=False):
            return {}

        def set_params(self, **kw):
            return self

        def fit(self, X, y, sample_weight=None):
            seen["w"] = sample_weight
            seen["y"] = np.asarray(y)
            self.classes_ = np.array([0, 1])
            return self

    subset = slice(0, 300)
    BalancedSampleWeightClassifier(Spy()).fit(x.iloc[subset], y[subset])
    np.testing.assert_allclose(seen["w"], compute_sample_weight("balanced", y[subset]))


def test_decision_score_is_monotone_in_decision_function(data):
    x, y = data
    model = make_estimator("svm").fit(x, y)
    clf = model["clf"]
    z = model[:-1].transform(x)
    order_df = np.argsort(clf.decision_function(z))
    p = clf.predict_proba(z)[:, 1]
    assert np.all(np.diff(p[order_df]) >= 0)
    assert isinstance(clf, DecisionScoreClassifier)


@pytest.mark.parametrize("name", ALGORITHMS)
def test_clone_and_set_params(name):
    est = make_estimator(name)
    space = search_space(name, "quick")
    params = {k: v[0] for k, v in space.items()}
    clone(est).set_params(**params)  # all grid keys are valid parameters


def test_search_space_budgets():
    for g in QUICK_GRIDS.values():
        assert int(np.prod([len(v) for v in g.values()])) <= 4
    with pytest.raises(ValueError):
        search_space("knn", "huge")
    with pytest.raises(ValueError):
        search_space("lasso", "quick")
    with pytest.raises(ValueError):
        make_estimator("lasso")
