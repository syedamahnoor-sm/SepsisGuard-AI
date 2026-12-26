from __future__ import annotations

import json

import numpy as np
import pytest

from sepsis_synth import (
    MODEL_NAMES,
    GeneratorConfig,
    build_features,
    generate_patient_data,
    get_feature_columns,
    make_model,
    run_baselines,
    split_by_patient,
)
from sepsis_synth.models import cross_validate_model


@pytest.fixture(scope="module")
def features():
    obs = generate_patient_data(
        GeneratorConfig(n_patients=60, hours=24, seed=31, missing_rate=0.1, lab_interval_hours=4)
    )
    return build_features(obs)


@pytest.fixture(scope="module")
def results(features):
    return run_baselines(features, seed=0, cv_folds=3)


def _strip_time(d):
    d = json.loads(json.dumps(d))
    d["metadata"].pop("generated_at")
    return d


class TestModels:
    @pytest.mark.parametrize("name", MODEL_NAMES)
    def test_fit_predict(self, features, name):
        cols = get_feature_columns(features)
        model = make_model(name, seed=0).fit(features[cols], features["risk_label"])
        prob = model.predict_proba(features[cols])[:, 1]
        assert prob.shape == (len(features),)
        assert ((prob >= 0) & (prob <= 1)).all()
        assert set(model.predict(features[cols])) <= {0, 1}

    def test_handles_missing_values(self, features):
        cols = get_feature_columns(features)
        assert features[cols].isna().any().any()  # NaNs present (e.g. rolling std)
        for name in MODEL_NAMES:
            make_model(name).fit(features[cols], features["risk_label"])

    def test_unknown_model(self):
        with pytest.raises(ValueError):
            make_model("random_forest")

    def test_class_weight_balanced_by_default(self):
        assert make_model("logistic_regression")["clf"].class_weight == "balanced"
        assert make_model("hist_gradient_boosting")["clf"].class_weight == "balanced"
        assert make_model("logistic_regression", class_weight=None)["clf"].class_weight is None

    @pytest.mark.parametrize("name", MODEL_NAMES)
    def test_training_reproducible(self, features, name):
        cols = get_feature_columns(features)
        p1 = make_model(name, seed=3).fit(features[cols], features["risk_label"])
        p2 = make_model(name, seed=3).fit(features[cols], features["risk_label"])
        np.testing.assert_array_equal(
            p1.predict_proba(features[cols]), p2.predict_proba(features[cols])
        )


class TestCrossValidation:
    def test_grouped_folds(self, features):
        train = split_by_patient(features, 0.6, 0.2, 0.2, seed=0).train
        cv = cross_validate_model(
            "logistic_regression", train, get_feature_columns(features), n_splits=3, seed=0
        )
        assert len(cv["folds"]) == 3
        assert sum(f["n_val_patients"] for f in cv["folds"]) == train["patient_id"].nunique()
        assert 0.5 < cv["auroc"]["mean"] <= 1.0

    def test_too_few_patients(self, features):
        two = features[features["patient_id"].isin(["SYN-00001", "SYN-00002"])]
        with pytest.raises(ValueError, match="patients"):
            cross_validate_model(
                "logistic_regression", two, get_feature_columns(features), n_splits=3
            )
        with pytest.raises(ValueError):
            cross_validate_model(
                "logistic_regression", two, get_feature_columns(features), n_splits=1
            )

    def test_rejects_label_as_feature(self, features):
        with pytest.raises(ValueError):
            cross_validate_model("logistic_regression", features, ["risk_label"])


class TestRunBaselines:
    def test_structure(self, results):
        d = results.to_dict()
        assert set(d) == {"metadata", "data", "leakage_checks", "models", "warnings"}
        assert d["warnings"] == []
        assert "synthetic" in d["metadata"]["disclaimer"]
        assert set(d["models"]) == set(MODEL_NAMES)
        for res in d["models"].values():
            for key in (
                "accuracy",
                "precision",
                "recall",
                "f1",
                "specificity",
                "auroc",
                "auprc",
                "brier",
                "confusion_matrix",
            ):
                assert key in res["test"]
            assert res["threshold"]["selected_on"] == "validation"
            assert len(res["calibration_test"]["bins"]) == 10
            assert res["cross_validation"]["n_splits"] == 3
        json.dumps(d, allow_nan=False)

    def test_no_patient_overlap_or_label_leakage(self, results):
        lc = results.to_dict()["leakage_checks"]
        assert lc["patient_overlap_train_validation"] == 0
        assert lc["patient_overlap_train_test"] == 0
        assert lc["patient_overlap_validation_test"] == 0
        assert lc["label_in_features"] is False
        assert "risk_label" not in results.to_dict()["data"]["feature_columns"]

    def test_split_sizes_recorded(self, results, features):
        s = results.to_dict()["data"]["splits"]
        assert sum(v["n_patients"] for v in s.values()) == features["patient_id"].nunique()
        assert sum(v["n_rows"] for v in s.values()) == len(features)

    def test_threshold_selected_on_validation_only(self, features, results):
        """Changing test labels must not change the chosen threshold or validation metrics."""
        splits = split_by_patient(features, 0.6, 0.2, 0.2, seed=0)
        test_ids = set(splits.test["patient_id"])
        flipped = features.copy()
        mask = flipped["patient_id"].isin(test_ids)
        flipped.loc[mask, "risk_label"] = 1 - flipped.loc[mask, "risk_label"]
        other = run_baselines(flipped, seed=0, cv_folds=3).to_dict()
        base = results.to_dict()
        for name in MODEL_NAMES:
            assert other["models"][name]["threshold"] == base["models"][name]["threshold"]
            assert other["models"][name]["validation"] == base["models"][name]["validation"]
            assert other["models"][name]["test"] != base["models"][name]["test"]

    def test_reproducible(self, features, results):
        again = run_baselines(features, seed=0, cv_folds=3)
        assert _strip_time(again.to_dict()) == _strip_time(results.to_dict())

    def test_models_learn_signal(self, results):
        for res in results.to_dict()["models"].values():
            assert res["test"]["auroc"] > 0.6

    def test_fixed_threshold(self, features):
        r = run_baselines(
            features, models=["logistic_regression"], seed=0, cv_folds=2, threshold=0.3
        ).to_dict()
        res = r["models"]["logistic_regression"]
        assert res["threshold"] == {"value": 0.3, "method": "fixed", "selected_on": "fixed"}
        assert res["test"]["threshold"] == 0.3

    def test_comparison_table(self, results):
        table = results.comparison_table()
        assert list(table.index) == list(MODEL_NAMES)
        assert {"auroc", "auprc", "brier", "ece", "specificity"} <= set(table.columns)

    def test_fitted_models_returned(self, results, features):
        cols = get_feature_columns(features)
        for model in results.models.values():
            assert model.predict_proba(features[cols].head()).shape == (5, 2)

    def test_errors(self, features):
        with pytest.raises(ValueError):
            run_baselines(features, models=["svm"])
        with pytest.raises(KeyError):
            run_baselines(features.drop(columns="risk_label"))
        with pytest.raises(ValueError):
            run_baselines(features, feature_columns=["heart_rate_last", "risk_label"])
        negatives = features.assign(risk_label=0)
        with pytest.raises(ValueError, match="both classes"):
            run_baselines(negatives, cv_folds=2)
        tiny = features[features["patient_id"].isin(["SYN-00001", "SYN-00002"])]
        with pytest.raises(ValueError):
            run_baselines(tiny, cv_folds=2)
