"""Phase 4 anomaly detection."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from sepsis_synth.anomaly import (
    ANOMALY_METHODS,
    AnomalyConfig,
    evaluate_anomalies,
    fit_detector,
    split_invalid_rows,
)


@pytest.fixture(scope="module")
def frames():
    rng = np.random.default_rng(0)
    n = 800
    train = pd.DataFrame({"heart_rate": rng.normal(80, 5, n), "lactate": rng.normal(1.2, 0.2, n)})
    test = pd.DataFrame(
        {"heart_rate": rng.normal(80, 5, 200), "lactate": rng.normal(1.2, 0.2, 200)}
    )
    test.loc[:9, "heart_rate"] = np.linspace(150, 195, 10)  # ten distinct extreme readings
    return train, test


IQR_CFG = AnomalyConfig(iqr_signals=("heart_rate", "lactate"))


@pytest.mark.parametrize("method", ANOMALY_METHODS)
def test_detects_planted_outliers(frames, method):
    train, test = frames
    det = fit_detector(method, train, IQR_CFG, seed=0)
    scores = det.score(test)
    # Planted rows rank near the top. Isolation Forest scores saturate beyond the training
    # range, so it is not required to put every planted row above every normal one.
    truth = np.r_[np.ones(10), np.zeros(len(scores) - 10)]
    assert roc_auc_score(truth, scores) > 0.97
    assert det.flag(test)[:10].all()


@pytest.mark.parametrize("method", ["isolation_forest", "lof"])
def test_contamination_threshold_on_training_scores(frames, method):
    train, _ = frames
    det = fit_detector(method, train, AnomalyConfig(contamination=0.05), seed=0)
    assert np.mean(det.train_scores > det.threshold) == pytest.approx(0.05, abs=0.01)
    fixed = fit_detector(method, train, AnomalyConfig(threshold=123.0), seed=0)
    assert fixed.threshold == 123.0 and not fixed.flag(train).any()


def test_lof_training_scores_are_in_sample_lof(frames):
    train, _ = frames
    det = fit_detector("lof", train, seed=0)
    np.testing.assert_allclose(det.train_scores, -det.model.negative_outlier_factor_)


def test_isolation_forest_reproducible(frames):
    train, test = frames
    a = fit_detector("isolation_forest", train, seed=3).score(test)
    b = fit_detector("isolation_forest", train, seed=3).score(test)
    np.testing.assert_array_equal(a, b)


def test_iqr_scores_exact():
    train = pd.DataFrame({"x": [0.0, 1.0, 2.0, 3.0, 4.0]})  # q1=1, q3=3, IQR=2
    det = fit_detector("iqr", train, AnomalyConfig(iqr_signals=("x",), iqr_k=1.5))
    test = pd.DataFrame({"x": [2.0, 3.0, 7.0, -3.0, np.nan]})
    np.testing.assert_allclose(det.score(test), [0.0, 0.0, 2.0, 2.0, 0.0])
    assert det.flag(test).tolist() == [False, False, True, True, False]


def test_fit_uses_training_rows_only(frames):
    train, test = frames
    det = fit_detector("iqr", train, IQR_CFG)
    fences = det.fences.copy()
    det.score(test * 10)
    pd.testing.assert_frame_equal(det.fences, fences)


def test_split_invalid_rows():
    df = pd.DataFrame({"heart_rate": [80.0, 400.0, np.nan], "lactate": [1.0, 1.0, 50.0]})
    valid, invalid = split_invalid_rows(df)
    assert len(valid) == 1 and len(invalid) == 2


def test_evaluate_against_artifacts_and_labels():
    meta = pd.DataFrame(
        {
            "patient_id": ["A", "A", "B", "B", "C", "C"],
            "is_artifact": [True, False, True, False, False, False],
            "risk_label": [0, 0, 0, 1, 1, 0],
        }
    )
    scores = np.array([0.9, 0.1, 0.4, 0.8, 0.2, 0.3])
    flags = scores > 0.5
    ev = evaluate_anomalies(scores, flags, meta)
    art = ev["vs_artifacts"]
    assert art["precision"] == 0.5 and art["recall"] == 0.5 and art["f1"] == 0.5
    assert art["auroc"] == pytest.approx(0.875)
    assert ev["n_flagged"] == 2 and ev["n_patients_with_flag"] == 2
    lab = ev["vs_sepsis_label"]
    assert lab["flag_rate_label_1"] == 0.5 and lab["flag_rate_label_0"] == 0.25
    assert lab["flag_rate_label_0_excluding_artifacts"] == 0.0
    assert "not sepsis" in lab["note"]
    plain = evaluate_anomalies(scores, flags, meta[["patient_id"]])
    assert plain["vs_artifacts"] is None and plain["vs_sepsis_label"] is None
    with pytest.raises(ValueError):
        evaluate_anomalies(scores[:3], flags, meta)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"contamination": 0},
        {"contamination": 0.6},
        {"iqr_k": 0},
        {"n_neighbors": 0},
        {"iqr_signals": ()},
    ],
)
def test_invalid_config(kwargs):
    with pytest.raises(ValueError):
        AnomalyConfig(**kwargs)


def test_invalid_inputs(frames):
    train, _ = frames
    with pytest.raises(ValueError):
        fit_detector("one_class_svm", train)
    with pytest.raises(ValueError):
        fit_detector("lof", train.iloc[:1])
    with pytest.raises(KeyError):
        fit_detector("iqr", train)  # default signals absent from this frame
    with pytest.raises(ValueError, match="no observed"):
        fit_detector(
            "iqr", pd.DataFrame({"x": [np.nan, np.nan]}), AnomalyConfig(iqr_signals=("x",))
        )
