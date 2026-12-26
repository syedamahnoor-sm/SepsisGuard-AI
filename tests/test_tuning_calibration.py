from __future__ import annotations

import numpy as np
import pytest
from scipy.special import expit, logit
from sklearn.model_selection import GridSearchCV

from sepsis_synth import (
    GeneratorConfig,
    build_features,
    generate_patient_data,
    get_feature_columns,
    make_estimator,
    split_by_patient,
)
from sepsis_synth.calibration import (
    ISOTONIC_MIN_SAMPLES,
    fit_calibrator,
    fit_calibrators,
    grouped_oof_probabilities,
    isotonic_feasible,
)
from sepsis_synth.tuning import SearchConfig, grouped_cv, tune_algorithm


@pytest.fixture(scope="module")
def splits():
    obs = generate_patient_data(
        GeneratorConfig(
            n_patients=60,
            hours=24,
            seed=12,
            pre_onset_signal=0.2,
            min_onset_hour=8,
            lab_interval_hours=6,
        )
    )
    feats = build_features(obs)
    return split_by_patient(feats, 0.6, 0.2, 0.2, seed=12, stratify=True), get_feature_columns(
        feats
    )


def _train(splits):
    s, cols = splits
    return s.train[cols], s.train["risk_label"].to_numpy(), s.train["patient_id"].to_numpy()


QUICK2 = SearchConfig(budget="quick", cv_folds=2)


class TestTuning:
    def test_result_contents(self, splits):
        x, y, g = _train(splits)
        res = tune_algorithm("decision_tree", x, y, g, QUICK2, seed=0)
        assert res.n_candidates == 4 and res.n_fits == 8
        assert set(res.best_params) == {"clf__max_depth", "clf__min_samples_leaf"}
        assert res.candidates[0]["rank"] == 1
        assert res.candidates[0]["mean_cv_score"] == pytest.approx(res.best_cv_score)
        assert 0 <= res.best_cv_score <= 1
        d = res.to_dict()
        assert d["best_params"] == res.best_params and d["search_seconds"] > 0

    def test_reproducible(self, splits):
        x, y, g = _train(splits)
        a = tune_algorithm("xgboost", x, y, g, QUICK2, seed=1, n_jobs_model=1)
        b = tune_algorithm("xgboost", x, y, g, QUICK2, seed=1, n_jobs_model=1)
        assert a.best_params == b.best_params
        assert [c["mean_cv_score"] for c in a.candidates] == [
            c["mean_cv_score"] for c in b.candidates
        ]

    def test_search_isolated_from_validation_and_test(self, splits):
        """Tuning takes only training data, so changing other splits cannot affect it."""
        s, _ = splits
        x, y, g = _train(splits)
        res = tune_algorithm("logistic_regression", x, y, g, QUICK2, seed=0)
        # Same training data -> identical outcome regardless of what validation/test hold.
        res2 = tune_algorithm("logistic_regression", x.copy(), y.copy(), g.copy(), QUICK2, seed=0)
        assert res.best_params == res2.best_params
        train_ids = set(g)
        assert train_ids.isdisjoint(set(s.validation["patient_id"]))
        assert train_ids.isdisjoint(set(s.test["patient_id"]))

    def test_cv_folds_are_patient_grouped(self, splits, monkeypatch):
        x, y, g = _train(splits)
        captured = {}
        original = GridSearchCV.fit

        def spy(self, X, y=None, **kw):
            captured["splits"] = list(self.cv.split(X, y, kw.get("groups")))
            return original(self, X, y, **kw)

        monkeypatch.setattr(GridSearchCV, "fit", spy)
        tune_algorithm("decision_tree", x, y, g, QUICK2, seed=0)
        assert len(captured["splits"]) == 2
        for tr, va in captured["splits"]:
            assert not set(g[tr]) & set(g[va])

    def test_fold_specific_preprocessing(self, splits):
        """Each fold's scaler is fit on that fold's training rows only."""
        x, y, g = _train(splits)
        means = []
        for tr, _ in grouped_cv(2, 0).split(x, y, g):
            est = make_estimator("logistic_regression").fit(x.iloc[tr], y[tr])
            means.append(est["scale"].mean_.copy())
        assert not np.allclose(means[0], means[1])

    def test_extended_random_search(self, splits):
        x, y, g = _train(splits)
        cfg = SearchConfig(budget="extended", cv_folds=2, n_iter=3)
        res = tune_algorithm("decision_tree", x, y, g, cfg, seed=0)
        assert res.n_candidates == 3

    def test_custom_space_and_errors(self, splits):
        x, y, g = _train(splits)
        res = tune_algorithm("knn", x, y, g, QUICK2, space={"clf__n_neighbors": [5]})
        assert res.best_params == {"clf__n_neighbors": 5}
        with pytest.raises(ValueError, match="patients"):
            tune_algorithm("knn", x.iloc[:5], y[:5], g[:5], SearchConfig(cv_folds=3))
        with pytest.raises(ValueError, match="both classes"):
            tune_algorithm("knn", x, np.zeros_like(y), g, QUICK2)
        with pytest.raises(ValueError):
            SearchConfig(budget="huge")
        with pytest.raises(ValueError):
            SearchConfig(cv_folds=1)


class TestCalibration:
    def test_oof_predictions_come_from_models_without_that_patient(self, splits):
        x, y, g = _train(splits)
        est = make_estimator("logistic_regression")
        oof = grouped_oof_probabilities(est, x, y, g, cv_folds=3, seed=4)
        for tr, va in grouped_cv(3, 4).split(x, y, g):
            model = make_estimator("logistic_regression").fit(x.iloc[tr], y[tr])
            np.testing.assert_allclose(oof[va], model.predict_proba(x.iloc[va])[:, 1])

    def test_oof_differs_from_in_sample(self, splits):
        x, y, g = _train(splits)
        est = make_estimator("decision_tree")
        oof = grouped_oof_probabilities(est, x, y, g, cv_folds=3, seed=0)
        in_sample = make_estimator("decision_tree").fit(x, y).predict_proba(x)[:, 1]
        assert not np.allclose(oof, in_sample)

    def test_platt_recovers_known_mapping(self):
        rng = np.random.default_rng(0)
        p = rng.uniform(0.01, 0.99, 20000)
        true = expit(0.5 * logit(p) - 1.0)
        y = (rng.uniform(size=p.size) < true).astype(int)
        cal = fit_calibrator("sigmoid", p, y)
        assert cal.params["a"] == pytest.approx(0.5, abs=0.05)
        assert cal.params["b"] == pytest.approx(-1.0, abs=0.05)

    def test_isotonic_monotone_and_bounded(self):
        rng = np.random.default_rng(1)
        p = rng.uniform(size=3000)
        y = (rng.uniform(size=p.size) < p**2).astype(int)
        cal = fit_calibrator("isotonic", p, y)
        q = cal.transform(np.sort(p))
        assert np.all(np.diff(q) >= 0) and q.min() >= 0 and q.max() <= 1

    def test_isotonic_requires_enough_data(self):
        y = np.array([0, 1] * 100)
        assert not isotonic_feasible(y)
        assert isotonic_feasible(np.r_[np.ones(60), np.zeros(ISOTONIC_MIN_SAMPLES)])
        with pytest.raises(ValueError, match="isotonic"):
            fit_calibrator("isotonic", np.linspace(0, 1, 200), y)
        cals, notes = fit_calibrators(np.linspace(0, 1, 200), y)
        assert set(cals) == {"none", "sigmoid"} and any("isotonic" in n for n in notes)

    def test_none_is_identity_and_errors(self):
        p = np.array([0.1, 0.7])
        np.testing.assert_array_equal(fit_calibrator("none", p, [0, 1]).transform(p), p)
        with pytest.raises(ValueError):
            fit_calibrator("beta", p, [0, 1])
        with pytest.raises(ValueError):
            fit_calibrator("sigmoid", p, [1, 1])
        with pytest.raises(ValueError):
            fit_calibrator("sigmoid", p, [1])

    def test_calibration_improves_brier_of_shifted_scores(self):
        rng = np.random.default_rng(2)
        true = rng.uniform(size=5000)
        y = (rng.uniform(size=true.size) < true).astype(int)
        distorted = expit(3 * logit(np.clip(true, 1e-3, 1 - 1e-3)) + 1)
        cal = fit_calibrator("sigmoid", distorted[:2500], y[:2500])
        before = np.mean((distorted[2500:] - y[2500:]) ** 2)
        after = np.mean((cal.transform(distorted[2500:]) - y[2500:]) ** 2)
        assert after < before
