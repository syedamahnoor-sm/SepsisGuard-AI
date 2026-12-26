"""Feature matrices for unsupervised learning (Phase 4).

Two levels are supported:

* **Patient level**: one row per patient. Each signal is aggregated (mean, min, max, std,
  last value, missing fraction) over an **admission window**, the first
  ``window_hours`` hours of the stay. Later observations never enter the matrix, so a
  phenotype describes the patient at that point in time and is not shaped by
  what happened afterwards.
* **Observation level**: one row per patient-hour, built from the causal Phase 2
  features (current value, short rolling statistics, change since the previous value),
  so a row only uses observations at or before its own timestamp.

Labels, patient identifiers, timestamps, hidden onset information and artifact flags
are kept **separately** (``meta``) for retrospective evaluation only. They are never
columns of ``X``. Imputation and scaling are fitted on training rows only
(:class:`UnsupervisedPreprocessor`).
"""

from __future__ import annotations

import fnmatch
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from sepsis_synth.config import (
    LABEL,
    PATIENT_ID,
    TIMESTAMP,
    VITAL_COLUMNS,
)
from sepsis_synth.features import FeatureConfig, build_features

LEVELS = ("patient", "observation")
PATIENT_AGGREGATES = ("mean", "min", "max", "std", "last", "missing_frac")
#: Columns that may never be unsupervised inputs.
FORBIDDEN_INPUTS = frozenset(
    {
        PATIENT_ID,
        TIMESTAMP,
        LABEL,
        "deteriorates",
        "onset_hour",
        "n_hours",
        "confounder_type",
        "confounder_start_hour",
        "is_artifact",
        "outcome",
    }
)
ARTIFACT_FLAG = "is_artifact"
OUTCOME = "outcome"


@dataclass(frozen=True)
class UnsupervisedDataConfig:
    """How to build an unsupervised feature matrix.

    Attributes:
        level: ``"patient"`` or ``"observation"``.
        signals: Time-varying signals to use (default: the 8 measured signals plus MAP).
        window_hours: Patient level, the admission window (first N hours) to aggregate.
            Observation level, the rolling-window length for the causal features.
        aggregates: Patient-level aggregates to compute.
        include: Optional glob patterns; only matching feature names are kept.
        exclude: Optional glob patterns; matching feature names are dropped.
        max_rows: Reproducible random sample size (whole patients at patient level,
            rows at observation level); ``None`` keeps all.
        seed: Sampling seed.
    """

    level: str = "patient"
    signals: tuple[str, ...] = VITAL_COLUMNS
    window_hours: int = 12
    aggregates: tuple[str, ...] = PATIENT_AGGREGATES
    include: tuple[str, ...] = ()
    exclude: tuple[str, ...] = ()
    max_rows: int | None = None
    seed: int = 42

    def __post_init__(self) -> None:
        if self.level not in LEVELS:
            raise ValueError(f"level must be one of {LEVELS}")
        if not self.signals:
            raise ValueError("at least one signal is required")
        bad = set(self.signals) - set(VITAL_COLUMNS)
        if bad:
            raise ValueError(f"unknown or forbidden signals: {sorted(bad)}")
        if not isinstance(self.window_hours, int) or self.window_hours < 1:
            raise ValueError("window_hours must be a positive integer")
        unknown = set(self.aggregates) - set(PATIENT_AGGREGATES)
        if unknown or not self.aggregates:
            raise ValueError(f"aggregates must be a non-empty subset of {PATIENT_AGGREGATES}")
        if self.max_rows is not None and self.max_rows < 2:
            raise ValueError("max_rows must be >= 2 or None")

    def to_dict(self) -> dict:
        return {
            "level": self.level,
            "signals": list(self.signals),
            "window_hours": self.window_hours,
            "aggregates": list(self.aggregates),
            "include": list(self.include),
            "exclude": list(self.exclude),
            "max_rows": self.max_rows,
            "seed": self.seed,
        }


@dataclass
class UnsupervisedData:
    """Model inputs ``X`` and row-aligned evaluation-only metadata ``meta``."""

    X: pd.DataFrame
    meta: pd.DataFrame
    config: UnsupervisedDataConfig
    feature_names: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if len(self.X) != len(self.meta):
            raise ValueError("X and meta must have the same number of rows")
        leaked = FORBIDDEN_INPUTS.intersection(self.X.columns)
        if leaked:
            raise ValueError(f"forbidden columns in unsupervised inputs: {sorted(leaked)}")
        self.feature_names = list(self.X.columns)

    def subset(self, patient_ids: Sequence[str]) -> UnsupervisedData:
        keep = self.meta[PATIENT_ID].isin(set(patient_ids)).to_numpy()
        return UnsupervisedData(
            self.X.loc[keep].reset_index(drop=True),
            self.meta.loc[keep].reset_index(drop=True),
            self.config,
        )


def _select(columns: Sequence[str], include: Sequence[str], exclude: Sequence[str]) -> list[str]:
    cols = list(columns)
    if include:
        cols = [c for c in cols if any(fnmatch.fnmatch(c, p) for p in include)]
    if exclude:
        cols = [c for c in cols if not any(fnmatch.fnmatch(c, p) for p in exclude)]
    if not cols:
        raise ValueError("feature selection left no columns")
    return cols


def artifact_row_flags(observations: pd.DataFrame, artifacts: pd.DataFrame | None) -> np.ndarray:
    """Boolean per observation row: does it contain an injected artifact reading?"""
    if artifacts is None or artifacts.empty:
        return np.zeros(len(observations), dtype=bool)
    keys = pd.MultiIndex.from_frame(artifacts[[PATIENT_ID, TIMESTAMP]].drop_duplicates())
    rows = pd.MultiIndex.from_frame(observations[[PATIENT_ID, TIMESTAMP]])
    return rows.isin(keys)


def _hours_since_admission(df: pd.DataFrame) -> pd.Series:
    first = df.groupby(PATIENT_ID)[TIMESTAMP].transform("min")
    return (df[TIMESTAMP] - first) / pd.Timedelta(hours=1)


def patient_matrix(
    observations: pd.DataFrame,
    config: UnsupervisedDataConfig | None = None,
    patients: pd.DataFrame | None = None,
) -> UnsupervisedData:
    """Aggregate each patient's admission window into one row.

    ``meta`` holds ``patient_id``, ``n_window_rows``, the retrospective ``outcome``
    (ever positive over the *whole* stay) and, if ``patients`` is given, the hidden
    ``deteriorates``/``confounder_type`` columns. None of them are inputs.
    """
    cfg = config or UnsupervisedDataConfig(level="patient")
    if cfg.level != "patient":
        cfg = UnsupervisedDataConfig(**{**cfg.to_dict(), "level": "patient"})
    _require(observations, [PATIENT_ID, TIMESTAMP, *cfg.signals])
    df = observations.sort_values([PATIENT_ID, TIMESTAMP], kind="mergesort")
    outcome = (
        df.groupby(PATIENT_ID)[LABEL].max().astype(int) if LABEL in df else pd.Series(dtype=int)
    )
    window = df[_hours_since_admission(df) < cfg.window_hours]
    grouped = window.groupby(PATIENT_ID, sort=True)
    parts = {}
    for col in cfg.signals:
        g = grouped[col]
        for agg in cfg.aggregates:
            if agg == "last":
                parts[f"{col}__last"] = g.last()  # last *observed* value in the window
            elif agg == "missing_frac":
                parts[f"{col}__missing_frac"] = g.apply(lambda s: float(s.isna().mean()))
            else:
                parts[f"{col}__{agg}"] = g.agg(agg)
    X = pd.DataFrame(parts)
    X = X[_select(X.columns, cfg.include, cfg.exclude)]
    meta = pd.DataFrame({PATIENT_ID: X.index, "n_window_rows": grouped.size().to_numpy()})
    if not outcome.empty:
        meta[OUTCOME] = outcome.reindex(X.index).to_numpy()
    if patients is not None:
        extra = [c for c in ("deteriorates", "confounder_type") if c in patients]
        meta = meta.merge(patients[[PATIENT_ID, *extra]], on=PATIENT_ID, how="left")
    X = X.reset_index(drop=True)
    if cfg.max_rows is not None and len(X) > cfg.max_rows:
        keep = np.sort(np.random.default_rng(cfg.seed).choice(len(X), cfg.max_rows, False))
        X, meta = X.iloc[keep].reset_index(drop=True), meta.iloc[keep].reset_index(drop=True)
    return UnsupervisedData(X.astype(float), meta.reset_index(drop=True), cfg)


def observation_matrix(
    observations: pd.DataFrame,
    config: UnsupervisedDataConfig | None = None,
    artifacts: pd.DataFrame | None = None,
) -> UnsupervisedData:
    """Causal per-row features: current value, rolling mean/std, delta, missing flag.

    ``meta`` holds ``patient_id``, ``timestamp``, ``risk_label`` and, only when
    ``artifacts`` is supplied, ``is_artifact`` (evaluation only). Without artifact
    information there is no ground truth, so the column is absent rather than all-False.
    """
    cfg = config or UnsupervisedDataConfig(level="observation", window_hours=6)
    _require(observations, [PATIENT_ID, TIMESTAMP, *cfg.signals])
    feats = build_features(
        observations,
        FeatureConfig(
            columns=cfg.signals,
            windows=(cfg.window_hours,),
            rolling_stats=("mean", "std"),
            include_trend=False,
            include_time_since=False,
            include_counts=False,
            include_static=False,
        ),
    )
    # Current measured value (not forward-filled): what an anomaly detector should judge.
    current = observations.sort_values([PATIENT_ID, TIMESTAMP], kind="mergesort")
    current = current.reset_index(drop=True)
    candidates = list(cfg.signals)
    for col in cfg.signals:
        feats[col] = current[col].to_numpy()
        candidates += [f"{col}_mean_{cfg.window_hours}h", f"{col}_std_{cfg.window_hours}h"]
        candidates += [f"{col}_delta", f"{col}_missing"]
    X = feats[_select(candidates, cfg.include, cfg.exclude)].astype(float)
    meta = pd.DataFrame(
        {
            PATIENT_ID: feats[PATIENT_ID].to_numpy(),
            TIMESTAMP: feats[TIMESTAMP].to_numpy(),
        }
    )
    if artifacts is not None:
        meta[ARTIFACT_FLAG] = artifact_row_flags(current, artifacts)
    if LABEL in feats:
        meta[LABEL] = feats[LABEL].to_numpy()
    if cfg.max_rows is not None and len(X) > cfg.max_rows:
        keep = np.sort(np.random.default_rng(cfg.seed).choice(len(X), cfg.max_rows, False))
        X, meta = X.iloc[keep], meta.iloc[keep]
    return UnsupervisedData(X.reset_index(drop=True), meta.reset_index(drop=True), cfg)


def _require(df: pd.DataFrame, cols: Sequence[str]) -> None:
    missing = [c for c in cols if c not in df]
    if missing:
        raise KeyError(f"missing required columns: {missing}")
    if df.empty:
        raise ValueError("input frame is empty")


class UnsupervisedPreprocessor:
    """Median imputation + standardisation, fitted on training rows only.

    Columns entirely missing in training are imputed with 0 (after which they are
    constant and carry no information); constant columns get unit scale.
    """

    def __init__(self, scale: bool = True) -> None:
        self.scale = scale
        self.imputer = SimpleImputer(strategy="median", keep_empty_features=True)
        self.scaler = StandardScaler() if scale else None
        self.feature_names_: list[str] | None = None

    def fit(self, X: pd.DataFrame) -> UnsupervisedPreprocessor:
        if len(X) == 0:
            raise ValueError("cannot fit on an empty matrix")
        self.feature_names_ = list(X.columns)
        filled = self.imputer.fit_transform(X)
        if self.scaler is not None:
            self.scaler.fit(filled)
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        if self.feature_names_ is None:
            raise RuntimeError("preprocessor is not fitted")
        missing = [c for c in self.feature_names_ if c not in X]
        if missing:
            raise KeyError(f"missing feature columns: {missing[:5]}")
        out = self.imputer.transform(X[self.feature_names_])
        return self.scaler.transform(out) if self.scaler is not None else out

    def fit_transform(self, X: pd.DataFrame) -> np.ndarray:
        return self.fit(X).transform(X)


__all__ = [
    "ARTIFACT_FLAG",
    "FORBIDDEN_INPUTS",
    "LEVELS",
    "OUTCOME",
    "PATIENT_AGGREGATES",
    "UnsupervisedData",
    "UnsupervisedDataConfig",
    "UnsupervisedPreprocessor",
    "artifact_row_flags",
    "observation_matrix",
    "patient_matrix",
]
