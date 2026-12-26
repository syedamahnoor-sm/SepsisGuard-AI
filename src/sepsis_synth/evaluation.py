"""Classification metrics, threshold selection and calibration assessment.

All results computed on data from this package describe performance on *synthetic* data
only and are not evidence of clinical effectiveness.
"""

from __future__ import annotations

import math
from typing import Any, Literal

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

ThresholdMethod = Literal["f1", "youden", "recall"]
THRESHOLD_METHODS: tuple[str, ...] = ("f1", "youden", "recall")
DEFAULT_THRESHOLD = 0.5


def _as_arrays(y_true, y_prob) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(y_true)
    p = np.asarray(y_prob, dtype=float)
    if y.ndim != 1 or p.ndim != 1:
        raise ValueError("y_true and y_prob must be 1-dimensional")
    if len(y) != len(p):
        raise ValueError(f"length mismatch: {len(y)} labels vs {len(p)} probabilities")
    if len(y) == 0:
        raise ValueError("cannot evaluate empty inputs")
    if not np.isin(y, [0, 1]).all():
        raise ValueError("y_true must contain only 0/1 labels")
    if np.isnan(p).any() or (p < 0).any() or (p > 1).any():
        raise ValueError("y_prob must contain probabilities in [0, 1]")
    return y.astype(int), p


def _safe_div(num: float, den: float) -> float | None:
    return float(num / den) if den else None


def confusion_counts(y_true, y_pred) -> dict[str, int]:
    """Return ``{"tn", "fp", "fn", "tp"}`` counts for binary labels."""
    y = np.asarray(y_true).astype(int)
    p = np.asarray(y_pred).astype(int)
    return {
        "tn": int(((y == 0) & (p == 0)).sum()),
        "fp": int(((y == 0) & (p == 1)).sum()),
        "fn": int(((y == 1) & (p == 0)).sum()),
        "tp": int(((y == 1) & (p == 1)).sum()),
    }


def classification_metrics(y_true, y_prob, threshold: float = DEFAULT_THRESHOLD) -> dict[str, Any]:
    """Compute threshold-dependent and threshold-free metrics.

    A row is predicted positive when ``probability >= threshold``. Metrics that are
    undefined for the given data (e.g. AUROC with a single class, precision with no
    positive predictions) are returned as ``None``. F1 is 0 when there are no true
    positives but at least one positive label or prediction.
    """
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be between 0 and 1")
    y, p = _as_arrays(y_true, y_prob)
    pred = (p >= threshold).astype(int)
    cm = confusion_counts(y, pred)
    tn, fp, fn, tp = cm["tn"], cm["fp"], cm["fn"], cm["tp"]
    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)
    # F1 = 2TP / (2TP + FP + FN): 0 when there are errors but no true positives; undefined
    # only when there are neither positives nor positive predictions.
    f1 = _safe_div(2 * tp, 2 * tp + fp + fn)
    both_classes = len(np.unique(y)) == 2
    return {
        "threshold": float(threshold),
        "n": len(y),
        "n_positive": int(y.sum()),
        "prevalence": float(y.mean()),
        "accuracy": float((tp + tn) / len(y)),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "specificity": _safe_div(tn, tn + fp),
        "balanced_accuracy": (
            (recall + _safe_div(tn, tn + fp)) / 2 if recall is not None and (tn + fp) > 0 else None
        ),
        "auroc": float(roc_auc_score(y, p)) if both_classes else None,
        "auprc": float(average_precision_score(y, p)) if y.sum() > 0 else None,
        "brier": float(np.mean((p - y) ** 2)),
        "confusion_matrix": cm,
    }


def select_threshold(
    y_true,
    y_prob,
    method: ThresholdMethod = "f1",
    *,
    target_recall: float = 0.8,
) -> float:
    """Choose a classification threshold. Call this with **validation** data only.

    Methods:
        * ``"f1"``: maximise F1.
        * ``"youden"``: maximise sensitivity + specificity - 1.
        * ``"recall"``: the highest threshold whose recall is >= ``target_recall``.

    Falls back to 0.5 if the labels contain a single class.
    """
    if method not in THRESHOLD_METHODS:
        raise ValueError(f"method must be one of {THRESHOLD_METHODS}, got {method!r}")
    if not 0.0 < target_recall <= 1.0:
        raise ValueError("target_recall must be in (0, 1]")
    y, p = _as_arrays(y_true, y_prob)
    if len(np.unique(y)) < 2:
        return DEFAULT_THRESHOLD

    if method == "youden":
        fpr, tpr, thresholds = roc_curve(y, p)
        finite = np.isfinite(thresholds)
        j = tpr[finite] - fpr[finite]
        return float(np.clip(thresholds[finite][int(np.argmax(j))], 0.0, 1.0))

    precision, recall, thresholds = precision_recall_curve(y, p)
    precision, recall = precision[:-1], recall[:-1]
    if method == "f1":
        with np.errstate(invalid="ignore", divide="ignore"):
            f1 = np.where(
                precision + recall > 0, 2 * precision * recall / (precision + recall), 0.0
            )
        return float(thresholds[int(np.argmax(f1))])
    meets = np.flatnonzero(recall >= target_recall)
    return float(thresholds[meets[-1]]) if len(meets) else float(thresholds[0])


def calibration_summary(y_true, y_prob, n_bins: int = 10) -> dict[str, Any]:
    """Reliability-diagram data and calibration error for predicted probabilities.

    Uses equal-width probability bins. Returns per-bin counts, mean predicted probability
    and observed positive rate, plus expected (ECE) and maximum (MCE) calibration error.
    """
    if not isinstance(n_bins, int) or n_bins < 1:
        raise ValueError("n_bins must be a positive integer")
    y, p = _as_arrays(y_true, y_prob)
    # Compare against the same edges reported as "lower"/"upper" (b / n_bins) rather than
    # truncating p * n_bins, which misbins values on an edge (e.g. 0.29 * 100 = 28.999...).
    edges = np.arange(n_bins + 1) / n_bins
    idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, n_bins - 1)
    bins = []
    ece = 0.0
    mce = 0.0
    for b in range(n_bins):
        in_bin = idx == b
        count = int(in_bin.sum())
        entry: dict[str, Any] = {
            "lower": b / n_bins,
            "upper": (b + 1) / n_bins,
            "count": count,
            "mean_predicted": None,
            "observed_rate": None,
        }
        if count:
            mean_pred = float(p[in_bin].mean())
            observed = float(y[in_bin].mean())
            gap = abs(observed - mean_pred)
            ece += count / len(y) * gap
            mce = max(mce, gap)
            entry.update(mean_predicted=mean_pred, observed_rate=observed)
        bins.append(entry)
    return {
        "n_bins": n_bins,
        "bins": bins,
        "expected_calibration_error": float(ece),
        "max_calibration_error": float(mce),
        "mean_predicted": float(p.mean()),
        "observed_rate": float(y.mean()),
    }


def to_jsonable(obj: Any) -> Any:
    """Recursively convert numpy/pandas scalars and NaN/inf into JSON-safe values."""
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [to_jsonable(v) for v in obj.tolist()]
    if isinstance(obj, np.bool_ | bool):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating | float):
        value = float(obj)
        return value if math.isfinite(value) else None
    return obj
