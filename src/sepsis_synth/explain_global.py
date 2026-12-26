"""Global explanations: feature groups, permutation importance, model-specific importance.

Read with care
--------------
* **Permutation importance** is the drop in held-out AUPRC when one feature's (or one
  group's) values are shuffled across rows. It is computed on **held-out** data (the
  validation split by default; the test split stays untouched) and repeated
  ``n_repeats`` times; the mean and standard deviation across repeats are reported.
  Correlated features share information, so shuffling one of them costs little while the
  others still carry it. Single-feature importance therefore *understates* correlated
  features: compare with **group** permutation importance, which shuffles a whole group
  jointly (rows are permuted together, so within-group structure is kept).
* **Impurity importance** (decision tree, random forest, ``feature_importances_``) is
  computed on training data. It is biased towards features with many split points and
  says nothing about held-out performance.
* **Logistic regression coefficients** are reported per standard deviation of the
  (median-imputed) feature. With correlated inputs coefficients can trade off and even
  change sign, so a coefficient is not a per-feature "effect".
* **XGBoost** importance is reported as gain, weight (split count) and cover from the
  booster. **HGB** has no built-in importance in scikit-learn: use permutation and SHAP.
* Every importance describes **association in this synthetic model**, not causation.
"""

from __future__ import annotations

import re
import time
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score

from sepsis_synth.explain_shap import _inner, algorithm_of

GROUPS = (
    "admission_timing",
    "static",
    "missingness_frequency",
    "temporal_trends",
    "cardiovascular",
    "respiratory",
    "temperature",
    "laboratory",
)
GROUP_DISPLAY = {
    "admission_timing": "Admission timing",
    "static": "Static (age)",
    "missingness_frequency": "Missingness & measurement frequency",
    "temporal_trends": "Temporal trends & variability",
    "cardiovascular": "Cardiovascular levels",
    "respiratory": "Respiratory levels",
    "temperature": "Temperature levels",
    "laboratory": "Laboratory levels",
}
SIGNAL_GROUP = {
    "heart_rate": "cardiovascular",
    "systolic_bp": "cardiovascular",
    "diastolic_bp": "cardiovascular",
    "mean_arterial_pressure": "cardiovascular",
    "oxygen_saturation": "respiratory",
    "respiratory_rate": "respiratory",
    "temperature": "temperature",
    "wbc_count": "laboratory",
    "lactate": "laboratory",
}
_MISSINGNESS = re.compile(r"_(missing|count|hours_since)$")
_TREND = re.compile(r"_(delta|trend_\d+h|std_\d+h)$")
TIMING_SHORTCUT = ["hours_since_admission"]


def feature_group(name: str) -> str:
    """Group of one engineered feature. Precedence: timing, static, missingness and
    frequency, trends and variability, then the signal's physiological system (levels:
    last value, rolling mean, min, max)."""
    if name == "hours_since_admission":
        return "admission_timing"
    if name == "age":
        return "static"
    if _MISSINGNESS.search(name):
        return "missingness_frequency"
    if _TREND.search(name):
        return "temporal_trends"
    for signal, group in sorted(SIGNAL_GROUP.items(), key=lambda kv: -len(kv[0])):
        if name.startswith(signal + "_"):
            return group
    raise KeyError(f"no group for feature {name!r}")


def feature_groups(columns: Sequence[str]) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {g: [] for g in GROUPS}
    for c in columns:
        out[feature_group(c)].append(c)
    return {g: v for g, v in out.items() if v}


def count_shortcut_columns(columns: Sequence[str]) -> list[str]:
    """Measurement-count features (``<signal>_count``): cumulative counts since admission."""
    return [c for c in columns if c.endswith("_count") and c != "wbc_count"]


def aggregate_groups(values: pd.DataFrame | np.ndarray, columns: Sequence[str]) -> pd.DataFrame:
    """Sum per-row contributions within each group.

    Summing keeps additivity (base + sum of group contributions = model output). Global
    group importance should then be ``mean(|group sum|)``, which is not the same as summing
    the per-feature mean absolute values: contributions of opposite sign inside a group
    cancel in the first but not in the second.
    """
    frame = pd.DataFrame(np.asarray(values), columns=list(columns))
    return pd.DataFrame(
        {g: frame[cols].sum(axis=1).to_numpy() for g, cols in feature_groups(columns).items()},
        index=frame.index,
    )


def _ap_scorer(estimator, X, y) -> float:
    return average_precision_score(y, estimator.predict_proba(X)[:, 1])


def feature_permutation_importance(
    pipeline, X: pd.DataFrame, y, *, n_repeats: int = 5, seed: int = 42, max_rows: int = 2000
) -> pd.DataFrame:
    """Single-feature permutation importance (AUPRC drop) on held-out rows."""
    X, y = _subsample(X, np.asarray(y), max_rows, seed)
    t0 = time.perf_counter()
    r = permutation_importance(
        pipeline, X, y, scoring=_ap_scorer, n_repeats=n_repeats, random_state=seed
    )
    out = pd.DataFrame(
        {"mean": r.importances_mean, "std": r.importances_std},
        index=pd.Index(X.columns, name="feature"),
    )
    out["group"] = [feature_group(c) for c in out.index]
    out.attrs["seconds"] = time.perf_counter() - t0
    out.attrs["baseline_auprc"] = _ap_scorer(pipeline, X, y)
    out.attrs["n_rows"] = len(X)
    return out.sort_values("mean", ascending=False)


def group_permutation_importance(
    pipeline,
    X: pd.DataFrame,
    y,
    groups: dict[str, list[str]] | None = None,
    *,
    n_repeats: int = 5,
    seed: int = 42,
    max_rows: int = 2000,
) -> pd.DataFrame:
    """Permute each group's columns **jointly** (same row permutation) and record the
    AUPRC drop; robust to correlation *within* a group."""
    X, y = _subsample(X, np.asarray(y), max_rows, seed)
    groups = groups or feature_groups(list(X.columns))
    base = _ap_scorer(pipeline, X, y)
    rng = np.random.default_rng([seed, 77])
    rows = []
    for g, cols in groups.items():
        drops = []
        for _ in range(n_repeats):
            Xp = X.copy()
            perm = rng.permutation(len(X))
            Xp[cols] = X[cols].to_numpy()[perm]
            drops.append(base - _ap_scorer(pipeline, Xp, y))
        rows.append(
            {"group": g, "n_features": len(cols), "mean": np.mean(drops), "std": np.std(drops)}
        )
    return pd.DataFrame(rows).set_index("group").sort_values("mean", ascending=False)


def _subsample(X: pd.DataFrame, y: np.ndarray, max_rows: int, seed: int):
    if len(np.unique(y)) < 2:
        raise ValueError("permutation importance needs both classes in the labels")
    if len(X) <= max_rows:
        return X, y
    rng = np.random.default_rng([seed, 78])
    idx = np.sort(rng.choice(len(X), size=max_rows, replace=False))
    return X.iloc[idx], y[idx]


def model_specific_importance(pipeline, columns: Sequence[str]) -> dict[str, Any]:
    """Built-in importance where the model has one; otherwise ``available = False``."""
    algo = algorithm_of(pipeline)
    inner = _inner(pipeline)
    cols = list(columns)
    if algo == "logistic_regression":
        coef = np.asarray(inner.coef_).ravel()
        table = pd.DataFrame(
            {"coefficient_per_sd": coef, "odds_ratio_per_sd": np.exp(coef)},
            index=pd.Index(cols, name="feature"),
        )
        table["abs"] = np.abs(coef)
        return {
            "available": True,
            "kind": "standardised logistic-regression coefficients",
            "intercept": float(np.ravel(inner.intercept_)[0]),
            "table": table.sort_values("abs", ascending=False).drop(columns="abs"),
            "caveat": "Per-SD change in log-odds after median imputation and scaling, holding "
            "the other features fixed. With correlated features (e.g. mean/min/max of the "
            "same signal) coefficients can split, shrink or flip sign; they are not "
            "causal effects.",
        }
    if algo in ("decision_tree", "random_forest"):
        table = pd.DataFrame(
            {"impurity_importance": inner.feature_importances_},
            index=pd.Index(cols, name="feature"),
        )
        return {
            "available": True,
            "kind": "mean decrease in impurity (training data)",
            "table": table.sort_values("impurity_importance", ascending=False),
            "caveat": "Impurity importance is computed on training data, favours "
            "continuous and high-cardinality features, and splits credit arbitrarily "
            "between correlated features. Prefer held-out permutation importance or SHAP.",
        }
    if algo == "xgboost":
        booster = inner.get_booster()
        names = booster.feature_names or [f"f{i}" for i in range(len(cols))]
        if booster.feature_names is not None and list(names) != cols:
            raise ValueError("XGBoost feature names do not match the artifact's columns")
        mapping = dict(zip(names, cols, strict=True))
        data = {}
        for kind in ("gain", "weight", "cover"):
            score = booster.get_score(importance_type=kind)
            data[kind] = [score.get(n, 0.0) for n in mapping]
        table = pd.DataFrame(data, index=pd.Index(cols, name="feature"))
        return {
            "available": True,
            "kind": "XGBoost booster gain / weight / cover",
            "table": table.sort_values("gain", ascending=False),
            "caveat": "Gain is measured on training data and, like impurity importance, "
            "shares credit unpredictably among correlated features.",
        }
    reason = {
        "hist_gradient_boosting": "scikit-learn HGB has no built-in importance; use "
        "permutation importance and SHAP",
        "knn": "KNN has no parameters per feature",
        "svm": "an RBF-kernel SVM has no per-feature weights",
    }[algo]
    return {"available": False, "kind": None, "reason": reason}


def global_explanation(art, X: pd.DataFrame, background: pd.DataFrame | None, seed: int = 42):
    """Mean |SHAP| over ``X`` plus built-in importance, as a schema-6.0 result dict.

    Shared by the ``explain-global`` CLI and the API. Returns ``(explanation, result)``.
    ``background`` must hold training rows (or be ``None`` for path-dependent tree SHAP).
    """
    from sepsis_synth.explain_local import DISCLAIMER, EXPLANATION_SCHEMA_VERSION, _versions
    from sepsis_synth.explain_shap import explain

    bg = None if background is None else background[art.feature_columns]
    e = explain(art.pipeline, X, bg, seed=seed)
    groups = aggregate_groups(e.values, e.feature_names).abs().mean()
    result = {
        "schema_version": EXPLANATION_SCHEMA_VERSION,
        "type": "global_explanation",
        "model": {
            "name": art.name,
            "explainer": e.method,
            "output_space": e.output_space,
            "calibration": art.calibrator.describe(),
        },
        "n_rows_explained": len(X),
        "background_size": e.background_size,
        "additivity_max_error": e.additivity_max_error,
        "calibrated_output": {
            k: v
            for k, v in e.calibrated(art.calibrator).items()
            if k not in ("values", "base_values", "exact_rows")
        },
        "mean_abs_shap": e.mean_abs().iloc[:30].to_dict(),
        "group_mean_abs": groups.sort_values(ascending=False).to_dict(),
        "versions": _versions(),
        "disclaimer": DISCLAIMER,
    }
    spec = model_specific_importance(art.pipeline, art.feature_columns)
    result["builtin"] = {
        k: (v.reset_index().to_dict(orient="records") if isinstance(v, pd.DataFrame) else v)
        for k, v in spec.items()
    }
    return e, result
