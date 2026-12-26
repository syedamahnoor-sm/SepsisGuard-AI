"""Probability calibration fitted on patient-grouped out-of-fold predictions.

The calibration map is learned from **out-of-fold** probabilities on the training split:
each training patient's predictions come from a model that never saw that patient
(``StratifiedGroupKFold``). The map is then applied to the final model, which is refit on
the whole training split. Validation data is only used to *compare* calibration methods,
and test data is never used. This follows sklearn's ``CalibratedClassifierCV`` with
``ensemble=False``, but with patient-grouped folds.

Methods:

* ``"none"``: identity.
* ``"sigmoid"``: Platt scaling on the log-odds, ``p' = sigmoid(a * logit(p) + b)``.
* ``"isotonic"``: monotone step function. Only fitted when there is enough data: at
  least :data:`ISOTONIC_MIN_SAMPLES` rows and :data:`ISOTONIC_MIN_POSITIVES` positives.
  Isotonic regression overfits small samples.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.base import clone
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import cross_val_predict

from sepsis_synth.tuning import grouped_cv

CALIBRATION_METHODS: tuple[str, ...] = ("none", "sigmoid", "isotonic")
ISOTONIC_MIN_SAMPLES = 1000
ISOTONIC_MIN_POSITIVES = 50
_EPS = 1e-6


def grouped_oof_probabilities(
    estimator: Any, X, y, groups, *, cv_folds: int = 3, seed: int = 42
) -> np.ndarray:
    """Out-of-fold positive-class probabilities from patient-grouped CV on training data."""
    cv = grouped_cv(cv_folds, seed)
    proba = cross_val_predict(clone(estimator), X, y, groups=groups, cv=cv, method="predict_proba")
    return proba[:, 1]


@dataclass
class Calibrator:
    """A fitted probability map. ``transform`` takes and returns 1-D probabilities."""

    method: str
    params: dict[str, float] = field(default_factory=dict)
    isotonic: IsotonicRegression | None = None

    def transform(self, p) -> np.ndarray:
        p = np.asarray(p, dtype=float)
        if self.method == "none":
            return p
        if self.method == "sigmoid":
            z = logit(np.clip(p, _EPS, 1 - _EPS))
            return expit(self.params["a"] * z + self.params["b"])
        if self.method == "isotonic":
            assert self.isotonic is not None
            return np.clip(self.isotonic.predict(p), 0.0, 1.0)
        raise ValueError(f"unknown calibration method {self.method!r}")

    def describe(self) -> dict[str, Any]:
        return {"method": self.method, **self.params}


def isotonic_feasible(y) -> bool:
    y = np.asarray(y)
    return len(y) >= ISOTONIC_MIN_SAMPLES and int(y.sum()) >= ISOTONIC_MIN_POSITIVES


def _fit_platt(p: np.ndarray, y: np.ndarray) -> dict[str, float]:
    z = logit(np.clip(p, _EPS, 1 - _EPS))

    def loss(theta):
        a, b = theta
        q = np.clip(expit(a * z + b), _EPS, 1 - _EPS)
        return -np.mean(y * np.log(q) + (1 - y) * np.log(1 - q))

    def grad(theta):
        a, b = theta
        r = expit(a * z + b) - y
        return np.array([np.mean(r * z), np.mean(r)])

    result = minimize(loss, x0=np.array([1.0, 0.0]), jac=grad, method="BFGS")
    a, b = (float(v) for v in result.x)
    return {"a": a, "b": b}


def fit_calibrator(method: str, oof_probabilities, y) -> Calibrator:
    """Fit a calibration map on out-of-fold probabilities and their labels."""
    if method not in CALIBRATION_METHODS:
        raise ValueError(f"method must be one of {CALIBRATION_METHODS}")
    p = np.asarray(oof_probabilities, dtype=float)
    y = np.asarray(y).astype(int)
    if len(p) != len(y) or len(p) == 0:
        raise ValueError("probabilities and labels must be non-empty and equal length")
    if method == "none":
        return Calibrator("none")
    if len(np.unique(y)) < 2:
        raise ValueError("calibration needs both classes")
    if method == "sigmoid":
        return Calibrator("sigmoid", _fit_platt(p, y))
    if not isotonic_feasible(y):
        raise ValueError(
            f"isotonic calibration needs >= {ISOTONIC_MIN_SAMPLES} samples and "
            f">= {ISOTONIC_MIN_POSITIVES} positives (got {len(y)}, {int(y.sum())})"
        )
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(p, y)
    return Calibrator("isotonic", isotonic=iso)


def fit_calibrators(
    oof_probabilities, y, methods=CALIBRATION_METHODS
) -> tuple[dict[str, Calibrator], list[str]]:
    """Fit every feasible method; return the calibrators and notes on skipped methods."""
    calibrators: dict[str, Calibrator] = {}
    notes: list[str] = []
    for method in methods:
        try:
            calibrators[method] = fit_calibrator(method, oof_probabilities, y)
        except ValueError as exc:
            notes.append(f"{method} skipped: {exc}")
    return calibrators, notes
