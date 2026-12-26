"""Leakage-aware preprocessing utilities.

Design rules enforced here:

* Splits are made at the **patient** level, so no patient appears in more than one split.
* Every transformation is **fit on the training split only** and then applied unchanged to
  validation and test data.
* Imputation never looks forward in time: values are forward-filled within a patient
  (past -> present only), and remaining gaps use training-set medians.
* Labels, patient IDs and timestamps are never treated as input features.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from sepsis_synth.config import DBP, FEATURE_COLUMNS, LABEL, MAP, PATIENT_ID, SBP, TIMESTAMP
from sepsis_synth.generator import compute_map

_FORBIDDEN_FEATURES = frozenset({LABEL, PATIENT_ID, TIMESTAMP})


def _check_feature_columns(columns: Sequence[str]) -> list[str]:
    columns = list(columns)
    if not columns:
        raise ValueError("at least one feature column is required")
    forbidden = _FORBIDDEN_FEATURES.intersection(columns)
    if forbidden:
        raise ValueError(f"columns {sorted(forbidden)} must not be used as features")
    if len(set(columns)) != len(columns):
        raise ValueError("feature columns contain duplicates")
    return columns


def _require_columns(df: pd.DataFrame, columns: Sequence[str]) -> None:
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise KeyError(f"frame is missing columns: {missing}")


# --- Missing-value analysis -------------------------------------------------------------


def missing_value_summary(df: pd.DataFrame, columns: Sequence[str] | None = None) -> pd.DataFrame:
    """Per-column missing counts and rates, sorted by rate (descending).

    Returns a frame indexed by column name with ``n_missing``, ``n_total`` and
    ``missing_rate`` columns.
    """
    cols = list(df.columns) if columns is None else list(columns)
    _require_columns(df, cols)
    n_total = len(df)
    n_missing = df[cols].isna().sum()
    rate = n_missing / n_total if n_total else n_missing.astype(float) * np.nan
    summary = pd.DataFrame(
        {"n_missing": n_missing.astype("int64"), "n_total": n_total, "missing_rate": rate}
    )
    return summary.sort_values("missing_rate", ascending=False, kind="stable")


def missing_rate_by_patient(df: pd.DataFrame, columns: Sequence[str] | None = None) -> pd.DataFrame:
    """Missing-value rate per patient and column."""
    cols = list(FEATURE_COLUMNS) if columns is None else list(columns)
    _require_columns(df, [PATIENT_ID, *cols])
    return df[cols].isna().groupby(df[PATIENT_ID]).mean()


# --- Patient-level splitting ------------------------------------------------------------


@dataclass(frozen=True)
class DataSplits:
    """Train / validation / test frames with disjoint patients."""

    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame

    def patient_ids(self) -> dict[str, set[str]]:
        return {
            "train": set(self.train[PATIENT_ID].unique()),
            "validation": set(self.validation[PATIENT_ID].unique()),
            "test": set(self.test[PATIENT_ID].unique()),
        }


class StratificationWarning(UserWarning):
    """Patient-outcome stratification could not be fully satisfied."""


def patient_outcomes(df: pd.DataFrame, label: str = LABEL) -> pd.Series:
    """Per-patient outcome: 1 if the patient has any positive row, else 0."""
    _require_columns(df, [PATIENT_ID, label])
    return df.groupby(PATIENT_ID)[label].max().astype(int).sort_index()


def split_by_patient(
    df: pd.DataFrame,
    train_size: float = 0.7,
    validation_size: float = 0.15,
    test_size: float = 0.15,
    seed: int = 42,
    *,
    stratify: bool = False,
    on_infeasible: str = "warn",
) -> DataSplits:
    """Randomly split ``df`` into train/validation/test sets **by patient**.

    All rows of a patient go to exactly one split. Patients are shuffled with a seeded
    generator after sorting IDs, so the result is independent of input row order.

    Split sizes are fractions of patients (not rows). Validation and test counts are
    rounded; the training split receives the remainder and must contain >= 1 patient.

    With ``stratify=True``, patients are split separately within each outcome class
    (ever-positive vs never-positive, see :func:`patient_outcomes`), so every split gets a
    similar share of deteriorating patients. Each non-empty split receives at least one
    patient of each class when the class is large enough. If a class is too small, or only
    one class exists, a :class:`StratificationWarning` is issued (``on_infeasible="warn"``)
    or ``ValueError`` raised (``on_infeasible="raise"``).
    """
    if on_infeasible not in ("warn", "raise"):
        raise ValueError("on_infeasible must be 'warn' or 'raise'")
    if stratify:
        return _stratified_split(df, (train_size, validation_size, test_size), seed, on_infeasible)
    _require_columns(df, [PATIENT_ID])
    sizes = (train_size, validation_size, test_size)
    if any(s < 0 or s > 1 for s in sizes):
        raise ValueError("split sizes must be between 0 and 1")
    if not np.isclose(sum(sizes), 1.0):
        raise ValueError(f"split sizes must sum to 1, got {sum(sizes)}")
    if train_size <= 0:
        raise ValueError("train_size must be > 0")
    if df[PATIENT_ID].isna().any():
        raise ValueError("cannot split rows with missing patient_id")

    patients = np.array(sorted(df[PATIENT_ID].unique()), dtype=object)
    n = len(patients)
    if n == 0:
        raise ValueError("cannot split an empty frame")

    rng = np.random.default_rng(seed)
    shuffled = patients[rng.permutation(n)]
    n_val = round(n * validation_size)
    n_test = round(n * test_size)
    n_train = n - n_val - n_test
    if n_train < 1:
        raise ValueError(f"not enough patients ({n}) for the requested split sizes")

    train_ids = set(shuffled[:n_train])
    val_ids = set(shuffled[n_train : n_train + n_val])
    test_ids = set(shuffled[n_train + n_val :])

    splits = DataSplits(
        train=df[df[PATIENT_ID].isin(train_ids)].reset_index(drop=True),
        validation=df[df[PATIENT_ID].isin(val_ids)].reset_index(drop=True),
        test=df[df[PATIENT_ID].isin(test_ids)].reset_index(drop=True),
    )
    check_no_patient_overlap(splits)
    return splits


def _validate_split_args(df: pd.DataFrame, sizes: tuple[float, float, float]) -> None:
    _require_columns(df, [PATIENT_ID])
    if any(s < 0 or s > 1 for s in sizes):
        raise ValueError("split sizes must be between 0 and 1")
    if not np.isclose(sum(sizes), 1.0):
        raise ValueError(f"split sizes must sum to 1, got {sum(sizes)}")
    if sizes[0] <= 0:
        raise ValueError("train_size must be > 0")
    if df[PATIENT_ID].isna().any():
        raise ValueError("cannot split rows with missing patient_id")
    if df.empty:
        raise ValueError("cannot split an empty frame")


def _stratified_split(
    df: pd.DataFrame, sizes: tuple[float, float, float], seed: int, on_infeasible: str
) -> DataSplits:
    _validate_split_args(df, sizes)
    outcomes = patient_outcomes(df)
    _, val_size, test_size = sizes
    active = [True, val_size > 0, test_size > 0]
    n_active = sum(active)
    problems: list[str] = []
    if outcomes.nunique() < 2:
        problems.append(f"only one patient outcome class ({int(outcomes.iloc[0])}) present")

    rng = np.random.default_rng(seed)
    assigned: dict[str, list] = {"train": [], "validation": [], "test": []}
    for cls in sorted(outcomes.unique()):
        ids = np.array(outcomes.index[outcomes == cls], dtype=object)
        ids = ids[rng.permutation(len(ids))]
        n_c = len(ids)
        n_val = round(n_c * val_size)
        n_test = round(n_c * test_size)
        if n_c >= n_active:
            # Guarantee every active split at least one patient of this class.
            n_val = max(n_val, 1) if active[1] else 0
            n_test = max(n_test, 1) if active[2] else 0
        else:
            problems.append(
                f"outcome class {cls} has {n_c} patient(s), fewer than the {n_active} "
                "non-empty splits; some splits will lack this class"
            )
        n_train = n_c - n_val - n_test
        # Training gets priority: shrink validation/test until train has a patient of
        # this class (also when the class is too small for every split).
        while n_train < 1 and (n_val > 0 or n_test > 0):
            if n_val >= n_test:
                n_val -= 1
            else:
                n_test -= 1
            n_train = n_c - n_val - n_test
        n_train = max(n_train, 0)
        assigned["train"].extend(ids[:n_train])
        assigned["validation"].extend(ids[n_train : n_train + n_val])
        assigned["test"].extend(ids[n_train + n_val :])

    if not assigned["train"]:
        raise ValueError(f"not enough patients ({len(outcomes)}) for the requested split sizes")
    if problems:
        message = "stratified split infeasible: " + "; ".join(problems)
        if on_infeasible == "raise":
            raise ValueError(message)
        warnings.warn(message, StratificationWarning, stacklevel=3)

    splits = DataSplits(
        train=df[df[PATIENT_ID].isin(set(assigned["train"]))].reset_index(drop=True),
        validation=df[df[PATIENT_ID].isin(set(assigned["validation"]))].reset_index(drop=True),
        test=df[df[PATIENT_ID].isin(set(assigned["test"]))].reset_index(drop=True),
    )
    check_no_patient_overlap(splits)
    return splits


def split_summary(splits: DataSplits) -> dict[str, dict]:
    """Patients, rows, row prevalence and patient-outcome rate per split."""
    out = {}
    for name in ("train", "validation", "test"):
        part = getattr(splits, name)
        if part.empty:
            out[name] = {
                "n_patients": 0,
                "n_rows": 0,
                "row_prevalence": None,
                "patient_event_rate": None,
                "n_event_patients": 0,
            }
            continue
        outcomes = patient_outcomes(part)
        out[name] = {
            "n_patients": len(outcomes),
            "n_rows": len(part),
            "row_prevalence": float(part[LABEL].mean()),
            "patient_event_rate": float(outcomes.mean()),
            "n_event_patients": int(outcomes.sum()),
        }
    return out


def check_no_patient_overlap(splits: DataSplits) -> None:
    """Raise ``ValueError`` if any patient appears in more than one split."""
    ids = splits.patient_ids()
    names = list(ids)
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            overlap = ids[a] & ids[b]
            if overlap:
                raise ValueError(f"patient overlap between {a} and {b}: {sorted(overlap)[:5]}")


# --- Transformations --------------------------------------------------------------------


class NotFittedError(RuntimeError):
    """Raised when a transformer is used before ``fit``."""


class MissingValueImputer:
    """Causal imputer: within-patient forward fill, then training medians.

    Forward filling only propagates *earlier* observations of the same patient, so no
    future information is used. Medians are learned from the training data passed to
    :meth:`fit` and reused unchanged for any later frame.

    Args:
        columns: Feature columns to impute.
        forward_fill: Whether to forward-fill within patient before median filling.
        max_ffill_hours: Optional limit on how many hours (elapsed clock time since the last
            observation of that patient) a value may be carried forward.

    ``transform`` returns rows in the same order, and with the same index, as its input.
        add_indicators: If True, add ``<col>_missing`` 0/1 columns computed *before*
            imputation, so a model can learn from missingness patterns.
        recompute_map: If True and systolic, diastolic and mean arterial pressure are all
            imputed, rows whose MAP was missing get MAP = (SBP + 2 * DBP) / 3 from the
            *imputed* pressures instead of an independently imputed MAP. Observed MAP values
            are never changed.
    """

    def __init__(
        self,
        columns: Sequence[str] = FEATURE_COLUMNS,
        *,
        forward_fill: bool = True,
        max_ffill_hours: int | None = None,
        add_indicators: bool = False,
        recompute_map: bool = True,
    ) -> None:
        self.columns = _check_feature_columns(columns)
        if max_ffill_hours is not None and max_ffill_hours < 0:
            raise ValueError("max_ffill_hours must be >= 0")
        self.forward_fill = forward_fill
        self.max_ffill_hours = max_ffill_hours
        self.add_indicators = add_indicators
        self.recompute_map = recompute_map
        self.medians_: pd.Series | None = None

    def fit(self, df: pd.DataFrame) -> MissingValueImputer:
        _require_columns(df, self.columns)
        medians = df[self.columns].median(numeric_only=False)
        all_missing = medians[medians.isna()].index.tolist()
        if all_missing:
            raise ValueError(
                f"cannot fit imputer: columns entirely missing in training data: {all_missing}"
            )
        self.medians_ = medians.astype(float)
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        if self.medians_ is None:
            raise NotFittedError("MissingValueImputer must be fit before transform")
        _require_columns(df, self.columns)
        out = df.copy()
        out["__row"] = np.arange(len(out))
        fix_map = self.recompute_map and {SBP, DBP, MAP} <= set(self.columns)
        if fix_map:
            out["__map_was_missing"] = out[MAP].isna()
        if self.add_indicators:
            for col in self.columns:
                out[f"{col}_missing"] = out[col].isna().astype("int8")
        if self.forward_fill:
            _require_columns(df, [PATIENT_ID, TIMESTAMP])
            out = out.sort_values([PATIENT_ID, TIMESTAMP], kind="stable")
            filled = out.groupby(PATIENT_ID, sort=False)[self.columns].ffill()
            if self.max_ffill_hours is not None:
                # Limit by elapsed clock time since the last observation, not by row count.
                ts = out[TIMESTAMP]
                obs_time = pd.DataFrame(
                    {c: ts.where(out[c].notna()) for c in self.columns}, index=out.index
                )
                last_time = obs_time.groupby(out[PATIENT_ID], sort=False).ffill()
                for c in self.columns:
                    age_hours = (ts - last_time[c]) / pd.Timedelta(hours=1)
                    filled[c] = filled[c].where(age_hours <= self.max_ffill_hours)
            out[self.columns] = filled
        out[self.columns] = out[self.columns].astype(float).fillna(self.medians_)
        if fix_map:
            mask = out.pop("__map_was_missing").to_numpy(dtype=bool)
            out.loc[mask, MAP] = compute_map(out.loc[mask, SBP], out.loc[mask, DBP])
        # Return rows in the caller's original order (and with the original index).
        return out.sort_values("__row", kind="stable").drop(columns="__row")

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        return self.fit(df).transform(df)


class StandardScaler:
    """Z-score scaling with statistics learned from training data only.

    Columns with zero variance in the training data are centred but not scaled.
    """

    def __init__(self, columns: Sequence[str] = FEATURE_COLUMNS) -> None:
        self.columns = _check_feature_columns(columns)
        self.mean_: pd.Series | None = None
        self.scale_: pd.Series | None = None

    def fit(self, df: pd.DataFrame) -> StandardScaler:
        _require_columns(df, self.columns)
        values = df[self.columns].astype(float)
        if values.isna().any().any():
            raise ValueError("StandardScaler.fit received missing values; impute first")
        if len(values) == 0:
            raise ValueError("cannot fit StandardScaler on an empty frame")
        self.mean_ = values.mean()
        std = values.std(ddof=0)
        self.scale_ = std.where(std > 0, 1.0)
        return self

    def _check_fitted(self) -> None:
        if self.mean_ is None or self.scale_ is None:
            raise NotFittedError("StandardScaler must be fit before use")

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        self._check_fitted()
        _require_columns(df, self.columns)
        out = df.copy()
        out[self.columns] = (out[self.columns].astype(float) - self.mean_) / self.scale_
        return out

    def inverse_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        self._check_fitted()
        _require_columns(df, self.columns)
        out = df.copy()
        out[self.columns] = out[self.columns].astype(float) * self.scale_ + self.mean_
        return out

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        return self.fit(df).transform(df)


class PreprocessingPipeline:
    """Imputer followed by scaler, both fit on training data only.

    ``transform`` keeps ID, timestamp and label columns untouched so rows remain
    traceable, preserves the input row order and returns a fresh 0..n-1 index; use
    :func:`split_features_labels` to obtain model inputs.
    """

    def __init__(
        self,
        columns: Sequence[str] = FEATURE_COLUMNS,
        *,
        add_missing_indicators: bool = False,
        max_ffill_hours: int | None = None,
        recompute_map: bool = True,
    ) -> None:
        self.columns = _check_feature_columns(columns)
        self.imputer = MissingValueImputer(
            self.columns,
            add_indicators=add_missing_indicators,
            max_ffill_hours=max_ffill_hours,
            recompute_map=recompute_map,
        )
        self.scaler = StandardScaler(self.columns)
        self._fitted = False

    @property
    def output_feature_columns(self) -> list[str]:
        extra = [f"{c}_missing" for c in self.columns] if self.imputer.add_indicators else []
        return [*self.columns, *extra]

    def fit(self, train_df: pd.DataFrame) -> PreprocessingPipeline:
        imputed = self.imputer.fit_transform(train_df)
        self.scaler.fit(imputed)
        self._fitted = True
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        if not self._fitted:
            raise NotFittedError("PreprocessingPipeline must be fit before transform")
        return self.scaler.transform(self.imputer.transform(df)).reset_index(drop=True)

    def fit_transform(self, train_df: pd.DataFrame) -> pd.DataFrame:
        return self.fit(train_df).transform(train_df)


def split_features_labels(
    df: pd.DataFrame, feature_columns: Sequence[str] = FEATURE_COLUMNS
) -> tuple[pd.DataFrame, pd.Series]:
    """Return ``(X, y)`` where ``X`` holds only feature columns and ``y`` the labels."""
    cols = _check_feature_columns(feature_columns)
    _require_columns(df, [*cols, LABEL])
    return df[cols].copy(), df[LABEL].copy()


def preprocess_splits(
    splits: DataSplits, pipeline: PreprocessingPipeline | None = None
) -> tuple[DataSplits, PreprocessingPipeline]:
    """Fit ``pipeline`` on ``splits.train`` and transform every split."""
    pipe = pipeline or PreprocessingPipeline()
    pipe.fit(splits.train)
    out = DataSplits(
        train=pipe.transform(splits.train),
        validation=pipe.transform(splits.validation),
        test=pipe.transform(splits.test),
    )
    return out, pipe
