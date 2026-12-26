from __future__ import annotations

import json

import numpy as np
import pytest
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from sepsis_synth import calibration_summary, classification_metrics, select_threshold
from sepsis_synth.evaluation import confusion_counts, to_jsonable

Y = np.array([0, 0, 0, 0, 1, 1, 1, 0, 1, 0])
P = np.array([0.1, 0.4, 0.35, 0.8, 0.7, 0.9, 0.3, 0.2, 0.6, 0.55])


def test_metrics_match_sklearn():
    m = classification_metrics(Y, P, threshold=0.5)
    pred = (P >= 0.5).astype(int)
    assert m["confusion_matrix"] == {"tn": 4, "fp": 2, "fn": 1, "tp": 3}
    assert m["accuracy"] == pytest.approx(accuracy_score(Y, pred))
    assert m["precision"] == pytest.approx(precision_score(Y, pred))
    assert m["recall"] == pytest.approx(recall_score(Y, pred))
    assert m["f1"] == pytest.approx(f1_score(Y, pred))
    assert m["specificity"] == pytest.approx(4 / 6)
    assert m["auroc"] == pytest.approx(roc_auc_score(Y, P))
    assert m["auprc"] == pytest.approx(average_precision_score(Y, P))
    assert m["brier"] == pytest.approx(brier_score_loss(Y, P))
    assert m["n"] == 10 and m["n_positive"] == 4 and m["prevalence"] == pytest.approx(0.4)


def test_threshold_changes_predictions():
    low = classification_metrics(Y, P, threshold=0.0)
    high = classification_metrics(Y, P, threshold=1.0)
    assert low["recall"] == 1.0 and low["specificity"] == 0.0
    assert high["confusion_matrix"]["tp"] == 0
    assert high["precision"] is None  # no positive predictions
    assert high["f1"] == 0.0  # positives exist but none are found
    # Threshold-free metrics are unaffected.
    assert low["auroc"] == high["auroc"]


def test_f1_zero_without_true_positives_regression():
    """Regression: F1 was None (not 0) when precision and recall were both 0."""
    m = classification_metrics([1, 0, 0, 0], [0.1, 0.6, 0.7, 0.8], 0.5)
    assert m["precision"] == 0.0 and m["recall"] == 0.0
    assert m["f1"] == 0.0
    assert m["f1"] == pytest.approx(f1_score([1, 0, 0, 0], [0, 1, 1, 1], zero_division=0))
    # Undefined only with no positives and no positive predictions.
    assert classification_metrics([0, 0], [0.1, 0.2])["f1"] is None


@pytest.mark.parametrize("p", [0.29, 0.3, 0.57, 0.7, 0.99])
def test_calibration_bin_edges_regression(p):
    """Regression: p * n_bins float truncation put edge values in the bin below."""
    c = calibration_summary([1], [p], n_bins=100)
    (b,) = [b for b in c["bins"] if b["count"]]
    assert b["lower"] <= p < b["upper"]


def test_single_class_metrics():
    m = classification_metrics([0, 0, 0], [0.1, 0.6, 0.2])
    assert m["auroc"] is None and m["auprc"] is None and m["recall"] is None
    assert m["specificity"] == pytest.approx(2 / 3)
    m1 = classification_metrics([1, 1], [0.9, 0.2])
    assert m1["auroc"] is None and m1["auprc"] == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("y", "p"),
    [
        ([0, 1], [0.2]),
        ([], []),
        ([0, 2], [0.1, 0.2]),
        ([0, 1], [0.1, 1.2]),
        ([0, 1], [0.1, np.nan]),
    ],
)
def test_invalid_inputs(y, p):
    with pytest.raises(ValueError):
        classification_metrics(y, p)


def test_invalid_threshold():
    with pytest.raises(ValueError):
        classification_metrics(Y, P, threshold=1.5)


def test_confusion_counts():
    assert confusion_counts([1, 0, 1, 0], [1, 1, 0, 0]) == {"tn": 1, "fp": 1, "fn": 1, "tp": 1}


class TestThresholdSelection:
    def test_f1_threshold_is_optimal(self):
        thr = select_threshold(Y, P, "f1")
        best = classification_metrics(Y, P, thr)["f1"]
        for t in np.unique(P):
            f1 = classification_metrics(Y, P, t)["f1"] or 0.0
            assert best >= f1 - 1e-12

    def test_youden_threshold_is_optimal(self):
        thr = select_threshold(Y, P, "youden")

        def j(t):
            m = classification_metrics(Y, P, t)
            return m["recall"] + m["specificity"] - 1

        assert all(j(thr) >= j(t) - 1e-12 for t in np.unique(P))

    def test_recall_target(self):
        thr = select_threshold(Y, P, "recall", target_recall=0.75)
        assert classification_metrics(Y, P, thr)["recall"] >= 0.75
        # Highest such threshold: nudging it up drops recall below target.
        assert classification_metrics(Y, P, thr + 1e-6)["recall"] < 0.75
        assert (
            classification_metrics(Y, P, select_threshold(Y, P, "recall", target_recall=1.0))[
                "recall"
            ]
            == 1.0
        )

    def test_perfect_separation(self):
        y = np.array([0, 0, 1, 1])
        p = np.array([0.1, 0.2, 0.8, 0.9])
        assert classification_metrics(y, p, select_threshold(y, p))["f1"] == 1.0

    def test_single_class_fallback(self):
        assert select_threshold([0, 0, 0], [0.2, 0.3, 0.9]) == 0.5

    def test_invalid_method(self):
        with pytest.raises(ValueError):
            select_threshold(Y, P, "accuracy")  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            select_threshold(Y, P, "recall", target_recall=0)


class TestCalibration:
    def test_bins_and_ece(self):
        y = np.array([0, 0, 1, 1])
        p = np.array([0.05, 0.15, 0.85, 0.95])
        c = calibration_summary(y, p, n_bins=2)
        assert [b["count"] for b in c["bins"]] == [2, 2]
        assert c["bins"][0]["mean_predicted"] == pytest.approx(0.1)
        assert c["bins"][0]["observed_rate"] == 0.0
        assert c["expected_calibration_error"] == pytest.approx(0.1)
        assert c["max_calibration_error"] == pytest.approx(0.1)

    def test_perfectly_calibrated(self):
        rng = np.random.default_rng(0)
        p = rng.uniform(size=200_000)
        y = (rng.uniform(size=p.size) < p).astype(int)
        assert calibration_summary(y, p)["expected_calibration_error"] < 0.01

    def test_empty_bins_and_edge_probability(self):
        c = calibration_summary([0, 1], [0.0, 1.0], n_bins=5)
        assert c["bins"][4]["count"] == 1  # p == 1.0 falls into the last bin
        assert c["bins"][2]["mean_predicted"] is None
        assert c["expected_calibration_error"] == 0.0

    def test_invalid_bins(self):
        with pytest.raises(ValueError):
            calibration_summary(Y, P, n_bins=0)


def test_to_jsonable_round_trip():
    obj = {
        "a": np.float64(0.5),
        "b": np.int64(3),
        "c": np.array([1.0, np.nan]),
        "d": (np.bool_(True), float("inf")),
        1: None,
    }
    out = to_jsonable(obj)
    assert out == {"a": 0.5, "b": 3, "c": [1.0, None], "d": [True, None], "1": None}
    json.dumps(out, allow_nan=False)
