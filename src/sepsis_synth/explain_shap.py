"""SHAP explanations for the seven supervised pipelines, with explicit output spaces.

Which quantity is explained
---------------------------
Every explanation names its **output space**. The values satisfy
``base_value + sum(contributions) == model_output`` in that space (additivity), and this
module checks it against an output computed independently of SHAP:

=======================  =================  ==============================  ======================
Algorithm                Explainer          Output space (uncalibrated)     Checked against
=======================  =================  ==============================  ======================
logistic_regression      linear             log-odds                        decision_function
xgboost                  tree (interv.)     log-odds (margin)               output_margin=True
hist_gradient_boosting   tree (path)        log-odds                        decision_function
random_forest            tree (path)        probability (mean of trees)     predict_proba
decision_tree            tree (path)        probability                     predict_proba
svm                      permutation        decision score (SVM margin)     decision_function
knn                      permutation        probability                     predict_proba
=======================  =================  ==============================  ======================

scikit-learn trees (decision tree, random forest, HGB) use the tree-path-dependent
algorithm, which needs no background data: it uses the training-set node counts stored in
the trees, so it is training-only by construction. With SHAP 0.54 the interventional
algorithm was not exact for these models (measured): HGB failed SHAP's own additivity
check when missing values are routed, and random forests deviated by up to 3.6e-3 in
probability even without missing values. Path-dependent results were exact (about 1e-15).
XGBoost uses the interventional algorithm with a training background (error about 1e-6
on log-odds, float32 rounding). The model-agnostic
permutation explainer is used for KNN and SVM; it costs about
``2 * n_features + 1`` model calls per background row and explained row, so sample sizes
are small by default.

Calibration
-----------
Artifacts apply a calibration map *after* the model. The explanation describes the
**uncalibrated** model output. It also describes the calibrated output exactly in one
case only: Platt (``sigmoid``) calibration on top of a model whose probability is
``sigmoid(score)`` (logistic regression, XGBoost, HGB, SVM). Then the calibrated log-odds
equal ``a * score + b``, so the contributions scale by ``a`` and the base becomes
``a * base + b`` (``calibrated_log_odds``, verified numerically). Isotonic calibration, and
any calibration on probability-space models (trees, forests, KNN), are monotone but
non-linear: contributions then explain the ranking score, **not** the calibrated
probability, and the result says ``calibrated_exact = False``.

Background data
---------------
Background rows must come from the **training** split only
(:func:`sample_background`). Contributions are relative to the expected model output on
that background. They describe how *this synthetic model* uses features; they are
associations, not causes, and not clinical findings.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import expit, logit

from sepsis_synth.algorithms import BalancedSampleWeightClassifier, DecisionScoreClassifier

EXPLAINERS = {
    "logistic_regression": "linear",
    "xgboost": "tree_interventional",
    "hist_gradient_boosting": "tree_path_dependent",
    "random_forest": "tree_path_dependent",
    "decision_tree": "tree_path_dependent",
    "svm": "permutation",
    "knn": "permutation",
}
OUTPUT_SPACE = {
    "logistic_regression": "log_odds",
    "xgboost": "log_odds",
    "hist_gradient_boosting": "log_odds",
    "random_forest": "probability",
    "decision_tree": "probability",
    "svm": "decision_score",
    "knn": "probability",
}
#: Spaces where the uncalibrated probability is sigmoid(output).
SIGMOID_SPACES = frozenset({"log_odds", "decision_score"})
ADDITIVITY_TOL = 1e-6
#: Relative additivity tolerance, ``tol = max(ADDITIVITY_TOL, rtol * (max|output| + 1))``.
#: XGBoost computes SHAP in float32 (machine epsilon 1.2e-7) and sums over hundreds of
#: trees, so its rounding is larger than float64 rounding (measured up to 1.1e-6 relative
#: on 300 trees); everything else is float64.
ADDITIVITY_RTOL = {"xgboost": 1e-5}
_DEFAULT_RTOL = 1e-6
_EPS = 1e-6  # must match sepsis_synth.calibration


class UnsupportedModelError(ValueError):
    """The model cannot be explained with the requested method."""


class AdditivityError(ValueError):
    """Contributions do not add up to the independently computed model output."""


def algorithm_of(pipeline) -> str:
    """Identify which of the seven algorithms a fitted pipeline is."""
    from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.tree import DecisionTreeClassifier
    from xgboost import XGBClassifier

    clf = getattr(pipeline, "named_steps", {}).get("clf")
    if clf is None:
        raise UnsupportedModelError("expected a fitted Pipeline with a final 'clf' step")
    inner = clf
    if isinstance(clf, BalancedSampleWeightClassifier | DecisionScoreClassifier):
        if not hasattr(clf, "estimator_"):
            raise UnsupportedModelError("pipeline is not fitted")
        inner = clf.estimator_
    for cls, name in (
        (LogisticRegression, "logistic_regression"),
        (XGBClassifier, "xgboost"),
        (HistGradientBoostingClassifier, "hist_gradient_boosting"),
        (RandomForestClassifier, "random_forest"),
        (DecisionTreeClassifier, "decision_tree"),
        (KNeighborsClassifier, "knn"),
    ):
        if isinstance(inner, cls):
            return name
    if isinstance(clf, DecisionScoreClassifier):
        return "svm"
    raise UnsupportedModelError(f"unsupported classifier {type(inner).__name__}")


def _inner(pipeline):
    # Unwrap only the project's wrappers: RandomForestClassifier also has an
    # ``estimator_`` attribute (its unfitted template tree), which must not be used.
    clf = pipeline.named_steps["clf"]
    if isinstance(clf, BalancedSampleWeightClassifier | DecisionScoreClassifier):
        return clf.estimator_
    return clf


def _preprocess(pipeline, X: pd.DataFrame) -> np.ndarray:
    """Apply every step before ``clf`` (imputer, scaler). Columns stay one-to-one."""
    Xt = X
    for name, step in pipeline.steps[:-1]:
        Xt = step.transform(Xt)
        if np.shape(Xt)[1] != X.shape[1]:
            raise UnsupportedModelError(f"step {name!r} changes the number of features")
    return np.asarray(Xt, dtype=float)


def model_output(pipeline, X: pd.DataFrame, algorithm: str | None = None) -> np.ndarray:
    """The uncalibrated output in the algorithm's explanation space, computed without SHAP."""
    algorithm = algorithm or algorithm_of(pipeline)
    space = OUTPUT_SPACE[algorithm]
    if algorithm == "xgboost":
        import xgboost as xgb

        booster = _inner(pipeline).get_booster()
        margin = booster.predict(xgb.DMatrix(X, missing=np.nan), output_margin=True)
        # float32 -> float64 so that expit/logit downstream do not lose tail precision.
        return np.asarray(margin, dtype=np.float64)
    if algorithm in ("logistic_regression", "hist_gradient_boosting"):
        Xt = _preprocess(pipeline, X)
        if len(pipeline.steps) == 1:  # no preprocessing: keep the fitted feature names
            Xt = pd.DataFrame(Xt, columns=X.columns, index=X.index)
        return _inner(pipeline).decision_function(Xt)
    if space == "decision_score":
        return pipeline.decision_function(X)
    return pipeline.predict_proba(X)[:, 1]


def uncalibrated_probability(score: np.ndarray, space: str) -> np.ndarray:
    return expit(score) if space in SIGMOID_SPACES else np.asarray(score, dtype=float)


def sample_background(
    train_features: pd.DataFrame, n: int, seed: int, *, columns: list[str] | None = None
) -> pd.DataFrame:
    """Reproducible random sample of ``n`` **training** rows (all rows if fewer)."""
    if n < 1:
        raise ValueError("background size must be >= 1")
    rng = np.random.default_rng([seed, 66])
    idx = np.sort(rng.choice(len(train_features), size=min(n, len(train_features)), replace=False))
    out = train_features.iloc[idx]
    return out[columns] if columns is not None else out


@dataclass
class ShapExplanation:
    """Contributions for ``n`` rows. ``base_values + values.sum(1) == output`` (checked)."""

    algorithm: str
    method: str
    output_space: str
    feature_names: list[str]
    values: np.ndarray
    base_values: np.ndarray
    output: np.ndarray
    raw_input: pd.DataFrame
    model_input: np.ndarray
    background_size: int
    seconds: float
    additivity_max_error: float
    calibration: dict[str, Any] = field(default_factory=dict)

    def mean_abs(self) -> pd.Series:
        return pd.Series(np.abs(self.values).mean(axis=0), index=self.feature_names).sort_values(
            ascending=False
        )

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.values, columns=self.feature_names, index=self.raw_input.index)

    def calibrated(self, calibrator) -> dict[str, Any]:
        """Map to calibrated log-odds when (and only when) that is exact.

        Returns ``exact``, the reason, and, if exact, ``values``/``base_values`` in
        calibrated-log-odds space plus the numerically verified maximum error.
        """
        method = getattr(calibrator, "method", "none")
        if method == "none":
            return {"exact": True, "space": self.output_space, "reason": "no calibration"}
        if method != "sigmoid":
            return {"exact": False, "reason": f"{method} calibration is non-linear"}
        if self.output_space not in SIGMOID_SPACES:
            return {
                "exact": False,
                "reason": "Platt scaling of a probability-space output is non-linear in it",
            }
        a, b = calibrator.params["a"], calibrator.params["b"]
        vals, base = a * self.values, a * self.base_values + b
        p_unc = uncalibrated_probability(self.output, self.output_space)
        target = logit(np.clip(calibrator.transform(p_unc), 1e-15, 1 - 1e-15))
        # Platt clips probabilities to [eps, 1-eps]; beyond that the map is not linear, so
        # exactness is decided per row and the error is measured on unclipped rows only.
        clipped = (p_unc < _EPS) | (p_unc > 1 - _EPS)
        row_err = np.abs(base + vals.sum(axis=1) - target)
        ok = ~clipped
        err = float(np.max(row_err[ok])) if ok.any() else float("nan")
        exact_rows = ok & (row_err < 1e-4)
        reason = "Platt scaling is linear in the uncalibrated log-odds"
        if clipped.any():
            reason += (
                f"; not exact for {int(clipped.sum())} row(s) whose uncalibrated probability "
                f"is beyond the calibrator's clip at {_EPS:g}"
            )
        return {
            "exact": bool(exact_rows.all()),
            "exact_rows": exact_rows,
            "space": "calibrated_log_odds",
            "reason": reason,
            "scale": a,
            "values": vals,
            "base_values": base,
            "max_error": err,
            "n_clipped": int(clipped.sum()),
        }


def explain(
    pipeline,
    X: pd.DataFrame,
    background: pd.DataFrame | None,
    *,
    algorithm: str | None = None,
    seed: int = 42,
    max_evals: int | None = None,
    check_additivity: bool = True,
) -> ShapExplanation:
    """SHAP contributions for rows ``X`` (raw feature frame) of a fitted pipeline.

    ``background`` must be training rows (raw features, same columns). It is required for
    every method except HGB's path-dependent tree explainer.
    """
    import shap

    algorithm = algorithm or algorithm_of(pipeline)
    method = EXPLAINERS[algorithm]
    space = OUTPUT_SPACE[algorithm]
    cols = list(X.columns)
    if background is not None and list(background.columns) != cols:
        raise ValueError("background columns must match X columns exactly (same order)")
    if background is None and method != "tree_path_dependent":
        raise ValueError(f"{algorithm} needs training background data")
    if len(X) == 0:
        raise ValueError("no rows to explain")
    t0 = time.perf_counter()
    inner = _inner(pipeline)
    Xt = _preprocess(pipeline, X)
    if method == "linear":
        bt = _preprocess(pipeline, background)
        exp = shap.LinearExplainer(inner, shap.maskers.Independent(bt, max_samples=len(bt)))
        sv = exp(Xt)
        values, base = np.asarray(sv.values), np.asarray(sv.base_values)
    elif method == "tree_interventional":
        bt = np.asarray(background, dtype=float)
        # A bare array is silently subsampled to 100 rows by SHAP; a masker keeps them all.
        masker = shap.maskers.Independent(bt, max_samples=len(bt))
        exp = shap.TreeExplainer(inner, masker, feature_perturbation="interventional")
        sv = exp(Xt, check_additivity=False)
        values, base = np.asarray(sv.values), np.asarray(sv.base_values)
    elif method == "tree_path_dependent":
        exp = shap.TreeExplainer(inner, feature_perturbation="tree_path_dependent")
        sv = exp(Xt, check_additivity=False)
        values, base = np.asarray(sv.values), np.asarray(sv.base_values)
    else:  # permutation, model-agnostic on raw features through the whole pipeline
        f = (
            (lambda Z: pipeline.decision_function(pd.DataFrame(Z, columns=cols)))
            if space == "decision_score"
            else (lambda Z: pipeline.predict_proba(pd.DataFrame(Z, columns=cols))[:, 1])
        )
        masker = shap.maskers.Independent(np.asarray(background, dtype=float), len(background))
        exp = shap.PermutationExplainer(f, masker, seed=seed)
        sv = exp(np.asarray(X, dtype=float), max_evals=max_evals or 2 * len(cols) + 1, silent=True)
        values, base = np.asarray(sv.values), np.asarray(sv.base_values)
    if values.ndim == 3:  # (n, p, classes): keep the positive class
        values, base = values[:, :, 1], base[:, 1]
    base = np.broadcast_to(np.asarray(base, dtype=float).reshape(-1), (len(X),)).copy()
    seconds = time.perf_counter() - t0
    out = model_output(pipeline, X, algorithm)
    err = float(np.max(np.abs(base + values.sum(axis=1) - out)))
    rtol = ADDITIVITY_RTOL.get(algorithm, _DEFAULT_RTOL)
    tol = max(ADDITIVITY_TOL, rtol * (float(np.max(np.abs(out))) + 1))
    if check_additivity and err > tol:
        raise AdditivityError(
            f"SHAP additivity failed for {algorithm}: max error {err:.3g} > tolerance {tol:.3g}"
        )
    return ShapExplanation(
        algorithm=algorithm,
        method=method,
        output_space=space,
        feature_names=cols,
        values=values,
        base_values=base,
        output=out,
        raw_input=X,
        model_input=Xt,
        background_size=0 if background is None else len(background),
        seconds=seconds,
        additivity_max_error=err,
    )
