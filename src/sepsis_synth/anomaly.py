"""Observation-level anomaly detection: Isolation Forest, Local Outlier Factor, IQR.

Three different things must not be confused:

* **Invalid data**: values outside the configured valid ranges (data-quality errors).
  :func:`split_invalid_rows` removes and counts them *before* scoring. They are a
  validation problem, not a physiological anomaly.
* **Anomalous observations**: valid but unusual readings, scored here. In the
  synthetic data the retained ground truth is the set of injected isolated artifact
  readings (``SyntheticDataset.artifacts``).
* **Simulated sepsis labels**: an anomaly is *not* a sepsis prediction. Overlap with
  ``risk_label`` is reported only as a retrospective description.

All detectors are fitted on training rows only. Scores are oriented so that **higher
means more anomalous**. Thresholds:

* Isolation Forest / LOF: by default the ``1 - contamination`` quantile of the
  training scores (so about ``contamination`` of training rows are flagged), or a
  fixed ``threshold``.
* IQR: a row is flagged when any signal lies more than ``iqr_k`` interquartile ranges
  outside its training quartiles; the score is that distance in IQR units.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.neighbors import LocalOutlierFactor

from sepsis_synth.config import DEFAULT_VALID_RANGES, LABEL, MEASURED_COLUMNS, PATIENT_ID
from sepsis_synth.unsupervised_data import ARTIFACT_FLAG, UnsupervisedPreprocessor

ANOMALY_METHODS = ("isolation_forest", "lof", "iqr")
DISPLAY_NAMES = {
    "isolation_forest": "Isolation Forest",
    "lof": "Local Outlier Factor",
    "iqr": "IQR rule",
}


@dataclass(frozen=True)
class AnomalyConfig:
    """Detector settings.

    Attributes:
        contamination: Expected anomaly fraction; sets the IF/LOF threshold quantile.
        threshold: Fixed score threshold for IF/LOF (overrides ``contamination``).
        iqr_k: IQR fence multiplier (score threshold for the IQR rule).
        iqr_signals: Raw current-value columns the IQR rule inspects.
        n_estimators: Isolation Forest trees.
        n_neighbors: LOF neighbourhood size.
    """

    contamination: float = 0.02
    threshold: float | None = None
    iqr_k: float = 3.0
    iqr_signals: tuple[str, ...] = MEASURED_COLUMNS
    n_estimators: int = 200
    n_neighbors: int = 35

    def __post_init__(self) -> None:
        if not 0 < self.contamination < 0.5:
            raise ValueError("contamination must be in (0, 0.5)")
        if self.iqr_k <= 0:
            raise ValueError("iqr_k must be > 0")
        if self.n_estimators < 1 or self.n_neighbors < 1:
            raise ValueError("n_estimators and n_neighbors must be >= 1")
        if not self.iqr_signals:
            raise ValueError("iqr_signals must not be empty")

    def to_dict(self) -> dict:
        return {
            "contamination": self.contamination,
            "threshold": self.threshold,
            "iqr_k": self.iqr_k,
            "iqr_signals": list(self.iqr_signals),
            "n_estimators": self.n_estimators,
            "n_neighbors": self.n_neighbors,
        }


@dataclass
class AnomalyDetector:
    """A fitted detector. Use :func:`fit_detector` to create one."""

    method: str
    config: AnomalyConfig
    threshold: float
    fit_seconds: float
    preprocessor: UnsupervisedPreprocessor | None = None
    model: Any = None
    fences: pd.DataFrame | None = None
    train_scores: np.ndarray = field(default_factory=lambda: np.empty(0))

    def score(self, X: pd.DataFrame) -> np.ndarray:
        """Anomaly score per row (higher = more anomalous)."""
        if self.method == "iqr":
            return _iqr_scores(X, self.fences)
        Z = self.preprocessor.transform(X)
        return -self.model.score_samples(Z)

    def flag(self, X: pd.DataFrame) -> np.ndarray:
        return self.score(X) > self.threshold


def fit_detector(
    method: str, X_train: pd.DataFrame, config: AnomalyConfig | None = None, seed: int = 42
) -> AnomalyDetector:
    """Fit on training rows only. No label or artifact information is used."""
    cfg = config or AnomalyConfig()
    if method not in ANOMALY_METHODS:
        raise ValueError(f"unknown anomaly method {method!r}; choose {ANOMALY_METHODS}")
    if len(X_train) < 2:
        raise ValueError("need at least 2 training rows")
    t0 = time.perf_counter()
    if method == "iqr":
        missing = [c for c in cfg.iqr_signals if c not in X_train]
        if missing:
            raise KeyError(f"IQR signals missing from input: {missing}")
        q1 = X_train[list(cfg.iqr_signals)].quantile(0.25)
        q3 = X_train[list(cfg.iqr_signals)].quantile(0.75)
        fences = pd.DataFrame({"q1": q1, "q3": q3, "iqr": (q3 - q1)})
        if fences[["q1", "q3"]].isna().any().any():
            raise ValueError("an IQR signal has no observed training values")
        det = AnomalyDetector(method, cfg, cfg.iqr_k, 0.0, fences=fences)
        det.train_scores = det.score(X_train)
    else:
        pre = UnsupervisedPreprocessor().fit(X_train)
        Z = pre.transform(X_train)
        if method == "isolation_forest":
            model = IsolationForest(n_estimators=cfg.n_estimators, random_state=seed, n_jobs=1).fit(
                Z
            )
            train_scores = -model.score_samples(Z)
        else:
            k = min(cfg.n_neighbors, len(Z) - 1)
            model = LocalOutlierFactor(n_neighbors=k, novelty=True).fit(Z)
            # Training rows: use the in-sample LOF (score_samples on fitted rows would
            # count each row as its own neighbour).
            train_scores = -model.negative_outlier_factor_
        thr = (
            float(cfg.threshold)
            if cfg.threshold is not None
            else float(np.quantile(train_scores, 1.0 - cfg.contamination))
        )
        det = AnomalyDetector(method, cfg, thr, 0.0, preprocessor=pre, model=model)
        det.train_scores = train_scores
    det.fit_seconds = time.perf_counter() - t0
    return det


def _iqr_scores(X: pd.DataFrame, fences: pd.DataFrame) -> np.ndarray:
    missing = [c for c in fences.index if c not in X]
    if missing:
        raise KeyError(f"IQR signals missing from input: {missing}")
    values = X[list(fences.index)].to_numpy(dtype=float)
    q1, q3 = fences["q1"].to_numpy(), fences["q3"].to_numpy()
    # Zero-IQR signals: fall back to a tiny scale so any departure scores very high.
    iqr = np.where(fences["iqr"].to_numpy() > 0, fences["iqr"].to_numpy(), 1e-9)
    below = (q1 - values) / iqr
    above = (values - q3) / iqr
    dist = np.fmax(np.fmax(below, above), 0.0)  # NaN (unmeasured) -> 0
    return np.nan_to_num(dist, nan=0.0).max(axis=1)


def split_invalid_rows(
    observations: pd.DataFrame,
    columns: Sequence[str] = MEASURED_COLUMNS,
    valid_ranges: dict[str, tuple[float, float]] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Separate rows with out-of-range (invalid) values from rows that can be scored.

    Returns ``(valid, invalid)``. Missing values are not invalid.
    """
    ranges = valid_ranges or DEFAULT_VALID_RANGES
    bad = np.zeros(len(observations), dtype=bool)
    for col in columns:
        if col in observations and col in ranges:
            lo, hi = ranges[col]
            v = observations[col]
            bad |= (v.notna() & ((v < lo) | (v > hi))).to_numpy()
    return observations[~bad], observations[bad]


def evaluate_anomalies(
    scores: np.ndarray,
    flags: np.ndarray,
    meta: pd.DataFrame,
) -> dict[str, Any]:
    """Compare flags/scores with retained synthetic information.

    ``vs_artifacts`` is the primary evaluation (injected abnormal readings).
    ``vs_sepsis_label`` is retrospective context only - an anomaly is not a sepsis
    prediction, and sepsis-labelled rows are expected to look different for other
    reasons.
    """
    scores, flags = np.asarray(scores, dtype=float), np.asarray(flags, dtype=bool)
    if not len(scores) == len(flags) == len(meta):
        raise ValueError("scores, flags and meta must align")
    out: dict[str, Any] = {
        "n_rows": len(flags),
        "n_flagged": int(flags.sum()),
        "flagged_fraction": float(flags.mean()) if len(flags) else None,
        "n_patients_with_flag": int(meta.loc[flags, PATIENT_ID].nunique())
        if PATIENT_ID in meta
        else None,
        "vs_artifacts": None,
        "vs_sepsis_label": None,
    }
    if ARTIFACT_FLAG in meta:
        truth = meta[ARTIFACT_FLAG].to_numpy(dtype=bool)
        tp = int((flags & truth).sum())
        fp = int((flags & ~truth).sum())
        fn = int((~flags & truth).sum())
        both = len(np.unique(truth)) == 2
        out["vs_artifacts"] = {
            "n_artifact_rows": int(truth.sum()),
            "precision": tp / (tp + fp) if tp + fp else None,
            "recall": tp / (tp + fn) if tp + fn else None,
            "f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else None,
            "auroc": float(roc_auc_score(truth, scores)) if both else None,
            "auprc": float(average_precision_score(truth, scores)) if both else None,
            "artifact_prevalence": float(truth.mean()) if len(truth) else None,
        }
    if LABEL in meta:
        lab = meta[LABEL].to_numpy(dtype=int) == 1
        not_art = (
            ~meta[ARTIFACT_FLAG].to_numpy(dtype=bool)
            if ARTIFACT_FLAG in meta
            else np.ones_like(lab)
        )
        out["vs_sepsis_label"] = {
            "flag_rate_label_1": float(flags[lab].mean()) if lab.any() else None,
            "flag_rate_label_0": float(flags[~lab].mean()) if (~lab).any() else None,
            "flag_rate_label_1_excluding_artifacts": float(flags[lab & not_art].mean())
            if (lab & not_art).any()
            else None,
            "flag_rate_label_0_excluding_artifacts": float(flags[~lab & not_art].mean())
            if (~lab & not_art).any()
            else None,
            "fraction_of_flags_on_label_1_rows": float(lab[flags].mean()) if flags.any() else None,
            "note": "Retrospective only. Anomalies are unusual readings, not sepsis predictions.",
        }
    return out
