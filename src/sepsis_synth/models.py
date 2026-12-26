"""Baseline classifiers with patient-grouped evaluation.

Workflow implemented by :func:`run_baselines`:

1. Split the feature frame **by patient** into train / validation / test.
2. Patient-grouped, stratified K-fold cross-validation on the training split. Each fold
   fits its own preprocessing (imputation and scaling live inside the sklearn pipeline).
3. Fit each model on the full training split.
4. Choose the decision threshold on the **validation** split only.
5. Report validation and test metrics plus calibration on the held-out test split.

Class imbalance is handled with ``class_weight="balanced"``. That re-weighting also moves
predicted probabilities away from the base rate, which the calibration results show.

Results describe performance on synthetic data only. They are not evidence of clinical
effectiveness.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from sepsis_synth.config import LABEL, PATIENT_ID
from sepsis_synth.evaluation import (
    calibration_summary,
    classification_metrics,
    select_threshold,
    to_jsonable,
)
from sepsis_synth.features import NON_FEATURE_COLUMNS, get_feature_columns
from sepsis_synth.preprocessing import split_by_patient

MODEL_NAMES: tuple[str, ...] = ("logistic_regression", "hist_gradient_boosting")

DISCLAIMER = (
    "Metrics come from entirely synthetic, illustrative data produced by sepsis_synth. "
    "They are not evidence of clinical effectiveness and must not be used for clinical "
    "decisions."
)


def make_model(name: str, seed: int = 42, class_weight: str | None = "balanced") -> Pipeline:
    """Create an unfitted sklearn pipeline for a baseline model.

    * ``logistic_regression``: median imputation -> standard scaling -> L2 logistic
      regression.
    * ``hist_gradient_boosting``: HistGradientBoostingClassifier, which handles missing
      values natively. Early stopping is off so results do not depend on an internal
      random validation split.
    """
    if name == "logistic_regression":
        return Pipeline(
            [
                ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
                ("scale", StandardScaler()),
                (
                    "clf",
                    # Default regularisation strength; set explicitly neither C nor alpha
                    # (the parameter name changed in scikit-learn 1.10).
                    LogisticRegression(max_iter=5000, class_weight=class_weight),
                ),
            ]
        )
    if name == "hist_gradient_boosting":
        return Pipeline(
            [
                (
                    "clf",
                    HistGradientBoostingClassifier(
                        max_iter=200,
                        learning_rate=0.05,
                        max_leaf_nodes=15,
                        l2_regularization=1.0,
                        early_stopping=False,
                        class_weight=class_weight,
                        random_state=seed,
                    ),
                )
            ]
        )
    raise ValueError(f"unknown model {name!r}; choose from {MODEL_NAMES}")


def _xy(df: pd.DataFrame, feature_columns: Sequence[str]) -> tuple[pd.DataFrame, np.ndarray]:
    bad = NON_FEATURE_COLUMNS.intersection(feature_columns)
    if bad:
        raise ValueError(f"columns {sorted(bad)} must not be used as features")
    return df[list(feature_columns)], df[LABEL].to_numpy().astype(int)


def cross_validate_model(
    name: str,
    train_df: pd.DataFrame,
    feature_columns: Sequence[str],
    *,
    n_splits: int = 5,
    seed: int = 42,
) -> dict[str, Any]:
    """Patient-grouped stratified K-fold CV on ``train_df``.

    Each fold clones a fresh pipeline, so imputation and scaling statistics come from that
    fold's training patients only. Raises ``ValueError`` if there are fewer patients than
    folds.
    """
    x, y = _xy(train_df, feature_columns)
    groups = train_df[PATIENT_ID].to_numpy()
    n_groups = len(np.unique(groups))
    if n_splits < 2:
        raise ValueError("n_splits must be >= 2")
    if n_groups < n_splits:
        raise ValueError(f"need at least {n_splits} patients for {n_splits}-fold CV")

    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    base = make_model(name, seed)
    folds = []
    for i, (tr, va) in enumerate(cv.split(x, y, groups)):
        overlap = set(groups[tr]) & set(groups[va])
        if overlap:  # pragma: no cover - guaranteed by StratifiedGroupKFold
            raise RuntimeError(f"patient overlap in fold {i}")
        if len(np.unique(y[tr])) < 2:
            folds.append({"fold": i, "skipped": "single class in training fold"})
            continue
        model = clone(base).fit(x.iloc[tr], y[tr])
        prob = model.predict_proba(x.iloc[va])[:, 1]
        m = classification_metrics(y[va], prob)
        folds.append(
            {
                "fold": i,
                "n_train_patients": len(set(groups[tr])),
                "n_val_patients": len(set(groups[va])),
                "auroc": m["auroc"],
                "auprc": m["auprc"],
                "brier": m["brier"],
            }
        )

    def _agg(key: str) -> dict[str, float | None]:
        vals = [f[key] for f in folds if f.get(key) is not None]
        if not vals:
            return {"mean": None, "std": None}
        return {"mean": float(np.mean(vals)), "std": float(np.std(vals))}

    return {
        "n_splits": n_splits,
        "folds": folds,
        "auroc": _agg("auroc"),
        "auprc": _agg("auprc"),
        "brier": _agg("brier"),
    }


@dataclass
class BaselineResults:
    """Output of :func:`run_baselines`: JSON-ready results plus the fitted models."""

    results: dict[str, Any]
    models: dict[str, Pipeline] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return to_jsonable(self.results)

    def comparison_table(self) -> pd.DataFrame:
        """Test-set metrics per model as a small DataFrame."""
        rows = {}
        for name, res in self.results["models"].items():
            t = res["test"]
            rows[name] = {
                "cv_auroc": res["cross_validation"]["auroc"]["mean"],
                "threshold": res["threshold"]["value"],
                **{
                    k: t[k]
                    for k in (
                        "accuracy",
                        "precision",
                        "recall",
                        "f1",
                        "specificity",
                        "auroc",
                        "auprc",
                        "brier",
                    )
                },
                "ece": res["calibration_test"]["expected_calibration_error"],
            }
        return pd.DataFrame(rows).T


def _split_summary(df: pd.DataFrame) -> dict[str, Any]:
    return {
        "n_rows": len(df),
        "n_patients": int(df[PATIENT_ID].nunique()),
        "prevalence": float(df[LABEL].mean()) if len(df) else None,
    }


def run_baselines(
    features: pd.DataFrame,
    *,
    models: Sequence[str] = MODEL_NAMES,
    feature_columns: Sequence[str] | None = None,
    seed: int = 42,
    cv_folds: int = 5,
    train_size: float = 0.6,
    validation_size: float = 0.2,
    test_size: float = 0.2,
    threshold_method: str = "f1",
    threshold: float | None = None,
    target_recall: float = 0.8,
    calibration_bins: int = 10,
    metadata: dict[str, Any] | None = None,
) -> BaselineResults:
    """Train and evaluate baseline models on a feature frame from ``build_features``.

    Args:
        features: Frame with ``patient_id``, ``risk_label`` and feature columns.
        models: Model names from :data:`MODEL_NAMES`.
        feature_columns: Columns to use; defaults to every non-key, non-label column.
        threshold_method: ``"f1"``, ``"youden"`` or ``"recall"``. The threshold is chosen
            on validation data. Ignored if ``threshold`` is given.
        threshold: Fixed threshold to use instead of selecting one.
        metadata: Extra information (e.g. generator/feature configs) stored in the results.
    """
    if LABEL not in features.columns:
        raise KeyError(f"features frame must contain {LABEL!r}")
    for name in models:
        if name not in MODEL_NAMES:
            raise ValueError(f"unknown model {name!r}; choose from {MODEL_NAMES}")
    cols = list(feature_columns) if feature_columns is not None else get_feature_columns(features)
    _xy(features.iloc[:0], cols)  # validates the column list

    splits = split_by_patient(features, train_size, validation_size, test_size, seed=seed)
    if splits.validation.empty or splits.test.empty:
        raise ValueError("validation and test splits must contain at least one patient")
    if splits.train[LABEL].nunique() < 2:
        raise ValueError("training split must contain both classes")
    if threshold is None and splits.validation[LABEL].nunique() < 2:
        raise ValueError(
            "validation split contains a single class, so a threshold cannot be selected; "
            "use more patients, a different seed, or pass a fixed threshold"
        )
    warnings: list[str] = []
    if splits.test[LABEL].nunique() < 2:
        warnings.append(
            "test split contains a single class; AUROC/AUPRC and some metrics are undefined"
        )
    ids = splits.patient_ids()

    x_tr, y_tr = _xy(splits.train, cols)
    x_va, y_va = _xy(splits.validation, cols)
    x_te, y_te = _xy(splits.test, cols)

    results: dict[str, Any] = {
        "metadata": {
            "disclaimer": DISCLAIMER,
            "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "seed": seed,
            "threshold_method": "fixed" if threshold is not None else threshold_method,
            "class_imbalance_handling": "class_weight='balanced'",
            **(metadata or {}),
        },
        "data": {
            "n_features": len(cols),
            "feature_columns": cols,
            "splits": {
                "train": _split_summary(splits.train),
                "validation": _split_summary(splits.validation),
                "test": _split_summary(splits.test),
            },
        },
        "leakage_checks": {
            "patient_overlap_train_validation": len(ids["train"] & ids["validation"]),
            "patient_overlap_train_test": len(ids["train"] & ids["test"]),
            "patient_overlap_validation_test": len(ids["validation"] & ids["test"]),
            "label_in_features": LABEL in cols,
            "patient_id_in_features": PATIENT_ID in cols,
            "preprocessing_fit_on": "training rows only (per CV fold, then full train split)",
            "threshold_selected_on": "validation split" if threshold is None else "fixed",
        },
        "models": {},
    }

    fitted: dict[str, Pipeline] = {}
    for name in models:
        cv = cross_validate_model(name, splits.train, cols, n_splits=cv_folds, seed=seed)
        n_undefined = sum(1 for f in cv["folds"] if f.get("auroc") is None)
        if n_undefined:
            warnings.append(
                f"{name}: {n_undefined} of {cv_folds} CV folds skipped or had undefined AUROC "
                "(single class); CV means use the remaining folds only"
            )
        model = make_model(name, seed).fit(x_tr, y_tr)
        p_va = model.predict_proba(x_va)[:, 1]
        p_te = model.predict_proba(x_te)[:, 1]
        thr = (
            float(threshold)
            if threshold is not None
            else select_threshold(y_va, p_va, threshold_method, target_recall=target_recall)
        )
        results["models"][name] = {
            "cross_validation": cv,
            "threshold": {
                "value": thr,
                "method": "fixed" if threshold is not None else threshold_method,
                "selected_on": "validation" if threshold is None else "fixed",
            },
            "validation": classification_metrics(y_va, p_va, thr),
            "test": classification_metrics(y_te, p_te, thr),
            "test_at_default_threshold": classification_metrics(y_te, p_te, 0.5),
            "calibration_test": calibration_summary(y_te, p_te, calibration_bins),
        }
        fitted[name] = model

    results["warnings"] = warnings
    return BaselineResults(results=to_jsonable(results), models=fitted)
