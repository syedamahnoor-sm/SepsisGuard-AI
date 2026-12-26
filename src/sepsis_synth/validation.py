"""Data-quality validation for synthetic patient observation frames."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Literal

import pandas as pd

from sepsis_synth.config import (
    AGE,
    DBP,
    DEFAULT_VALID_RANGES,
    LABEL,
    PATIENT_ID,
    PATIENT_ID_PATTERN,
    REQUIRED_COLUMNS,
    SBP,
    TIMESTAMP,
    VALID_LABELS,
    VITAL_COLUMNS,
)

Level = Literal["error", "warning"]


@dataclass(frozen=True)
class ValidationIssue:
    """A single validation finding."""

    level: Level
    check: str
    message: str
    column: str | None = None
    count: int = 0

    def __str__(self) -> str:
        col = f" [{self.column}]" if self.column else ""
        return f"{self.level.upper()} {self.check}{col}: {self.message}"


@dataclass
class ValidationReport:
    """Collection of validation errors and warnings."""

    issues: list[ValidationIssue] = field(default_factory=list)

    @property
    def errors(self) -> list[ValidationIssue]:
        return [i for i in self.issues if i.level == "error"]

    @property
    def warnings(self) -> list[ValidationIssue]:
        return [i for i in self.issues if i.level == "warning"]

    @property
    def is_valid(self) -> bool:
        """True when there are no errors (warnings are allowed)."""
        return not self.errors

    def checks_failed(self, level: Level | None = None) -> set[str]:
        """Names of checks that produced issues (optionally filtered by level)."""
        return {i.check for i in self.issues if level is None or i.level == level}

    def add(
        self, level: Level, check: str, message: str, column: str | None = None, count: int = 0
    ) -> None:
        self.issues.append(ValidationIssue(level, check, message, column, count))

    def summary(self) -> str:
        head = (
            f"Validation {'passed' if self.is_valid else 'FAILED'}: "
            f"{len(self.errors)} error(s), {len(self.warnings)} warning(s)"
        )
        return "\n".join([head, *(f"  - {i}" for i in self.issues)])


class DataValidationError(ValueError):
    """Raised by :func:`assert_valid` when a frame has validation errors."""

    def __init__(self, report: ValidationReport) -> None:
        super().__init__(report.summary())
        self.report = report


def validate_dataframe(
    df: pd.DataFrame,
    *,
    ranges: Mapping[str, tuple[float, float]] | None = None,
    required_columns: Iterable[str] = REQUIRED_COLUMNS,
    patient_id_pattern: str = PATIENT_ID_PATTERN,
    missing_warning_threshold: float = 0.0,
    missing_error_threshold: float = 1.0,
    expected_frequency: str | None = "h",
) -> ValidationReport:
    """Validate a patient observation frame.

    Args:
        df: Long-format frame with one row per patient observation.
        ranges: Mapping of column -> (min, max) inclusive bounds. Defaults to
            :data:`DEFAULT_VALID_RANGES`. Pass a custom mapping to override.
        required_columns: Columns that must be present.
        patient_id_pattern: Regular expression every patient ID must fully match.
        missing_warning_threshold: Warn when a numeric column's missing fraction exceeds this.
        missing_error_threshold: Error when a numeric column's missing fraction reaches this.
        expected_frequency: If set, warn when timestamps are not aligned to this frequency.

    Returns:
        A :class:`ValidationReport`. Use ``report.is_valid`` to check for errors.
    """
    report = ValidationReport()
    ranges = DEFAULT_VALID_RANGES if ranges is None else ranges

    if not isinstance(df, pd.DataFrame):
        report.add("error", "type", f"expected a pandas DataFrame, got {type(df).__name__}")
        return report

    # 1. Required columns
    missing_cols = [c for c in required_columns if c not in df.columns]
    if missing_cols:
        report.add(
            "error",
            "required_columns",
            f"missing required columns: {missing_cols}",
            count=len(missing_cols),
        )
    present = set(df.columns)

    if df.empty:
        report.add("warning", "empty", "frame contains no rows")
        return report

    # 2. Data types
    numeric_ok: set[str] = set()
    _check_dtypes(df, present, report, numeric_ok)

    # 3. Patient identifiers
    if PATIENT_ID in present:
        ids = df[PATIENT_ID]
        null_ids = int(ids.isna().sum())
        if null_ids:
            report.add("error", "patient_id", "missing patient identifiers", PATIENT_ID, null_ids)
        as_str = ids.dropna().astype(str)
        bad = ~as_str.str.fullmatch(patient_id_pattern)
        if bad.any():
            examples = as_str[bad].unique()[:3].tolist()
            report.add(
                "error",
                "patient_id",
                f"{int(bad.sum())} identifier(s) do not match {patient_id_pattern!r}, "
                f"e.g. {examples}",
                PATIENT_ID,
                int(bad.sum()),
            )
        if AGE in numeric_ok:
            n_ages = df.groupby(PATIENT_ID, dropna=True)[AGE].nunique()
            inconsistent = int((n_ages > 1).sum())
            if inconsistent:
                report.add(
                    "warning",
                    "patient_id",
                    f"{inconsistent} patient(s) have more than one age value",
                    AGE,
                    inconsistent,
                )

    # 4. Timestamps
    ts = None
    if TIMESTAMP in present:
        ts = _check_timestamps(df, present, report, expected_frequency)

    # 5. Duplicate patient observations
    if {PATIENT_ID, TIMESTAMP} <= present:
        key = df[[PATIENT_ID]].assign(**{TIMESTAMP: ts if ts is not None else df[TIMESTAMP]})
        dupes = int(key.duplicated(keep=False).sum())
        if dupes:
            report.add(
                "error",
                "duplicates",
                f"{dupes} rows share a (patient_id, timestamp) pair",
                count=dupes,
            )

    # 6. Missing values
    # (missing IDs and timestamps are already reported by their dedicated checks)
    for col in (AGE, LABEL):
        if col in present:
            n_missing = int(df[col].isna().sum())
            if n_missing:
                report.add(
                    "error",
                    "missing_values",
                    f"{n_missing} missing value(s) in key column",
                    col,
                    n_missing,
                )
    for col in VITAL_COLUMNS:
        if col not in present:
            continue
        rate = float(df[col].isna().mean())
        n_missing = int(df[col].isna().sum())
        if rate >= missing_error_threshold and n_missing:
            report.add(
                "error",
                "missing_values",
                f"{rate:.1%} missing (>= error threshold {missing_error_threshold:.1%})",
                col,
                n_missing,
            )
        elif rate > missing_warning_threshold:
            report.add("warning", "missing_values", f"{rate:.1%} missing", col, n_missing)

    # 7. Numeric ranges
    for col, (lo, hi) in ranges.items():
        if col not in numeric_ok:
            continue
        values = df[col]
        out = values.notna() & ((values < lo) | (values > hi))
        n_out = int(out.sum())
        if n_out:
            report.add(
                "error",
                "range",
                f"{n_out} value(s) outside [{lo}, {hi}] "
                f"(observed min={values.min()}, max={values.max()})",
                col,
                n_out,
            )

    if {SBP, DBP} <= numeric_ok:
        inverted = int((df[DBP] >= df[SBP]).sum())
        if inverted:
            report.add(
                "warning", "range", f"{inverted} row(s) with diastolic >= systolic", DBP, inverted
            )

    # 8. Labels
    if LABEL in present:
        labels = df[LABEL].dropna()
        invalid = ~labels.isin(list(VALID_LABELS))
        if invalid.any():
            examples = labels[invalid].unique()[:3].tolist()
            report.add(
                "error",
                "labels",
                f"{int(invalid.sum())} label(s) not in {sorted(VALID_LABELS)}, e.g. {examples}",
                LABEL,
                int(invalid.sum()),
            )

    return report


def assert_valid(df: pd.DataFrame, **kwargs) -> ValidationReport:
    """Validate ``df`` and raise :class:`DataValidationError` if there are errors."""
    report = validate_dataframe(df, **kwargs)
    if not report.is_valid:
        raise DataValidationError(report)
    return report


def _check_dtypes(
    df: pd.DataFrame, present: set[str], report: ValidationReport, numeric_ok: set[str]
) -> None:
    if PATIENT_ID in present:
        dtype = df[PATIENT_ID].dtype
        if not (pd.api.types.is_object_dtype(dtype) or pd.api.types.is_string_dtype(dtype)):
            report.add("error", "dtype", f"expected string identifiers, got {dtype}", PATIENT_ID)
    if TIMESTAMP in present and not pd.api.types.is_datetime64_any_dtype(df[TIMESTAMP]):
        report.add("error", "dtype", f"expected datetime64, got {df[TIMESTAMP].dtype}", TIMESTAMP)
    for col in (AGE, *VITAL_COLUMNS):
        if col not in present:
            continue
        dtype = df[col].dtype
        if pd.api.types.is_numeric_dtype(dtype) and not pd.api.types.is_bool_dtype(dtype):
            numeric_ok.add(col)
        else:
            report.add("error", "dtype", f"expected numeric, got {dtype}", col)
    if AGE in numeric_ok and not pd.api.types.is_integer_dtype(df[AGE]):
        non_int = df[AGE].dropna()
        if not (non_int == non_int.round()).all():
            report.add("warning", "dtype", "age contains non-integer values", AGE)
    if LABEL in present:
        dtype = df[LABEL].dtype
        if not (pd.api.types.is_integer_dtype(dtype) or pd.api.types.is_bool_dtype(dtype)):
            report.add("error", "dtype", f"expected integer labels, got {dtype}", LABEL)


def _check_timestamps(
    df: pd.DataFrame, present: set[str], report: ValidationReport, expected_frequency: str | None
) -> pd.Series:
    raw = df[TIMESTAMP]
    if pd.api.types.is_datetime64_any_dtype(raw):
        ts = raw
    else:
        ts = pd.to_datetime(raw, errors="coerce", format="mixed")
        n_unparseable = int((ts.isna() & raw.notna()).sum())
        if n_unparseable:
            report.add(
                "error",
                "timestamps",
                f"{n_unparseable} value(s) cannot be parsed as timestamps",
                TIMESTAMP,
                n_unparseable,
            )
    n_nat = int(raw.isna().sum())
    if n_nat:
        report.add(
            "error", "timestamps", f"{n_nat} missing/invalid timestamp(s) (NaT)", TIMESTAMP, n_nat
        )

    if PATIENT_ID in present:
        frame = pd.DataFrame({PATIENT_ID: df[PATIENT_ID], TIMESTAMP: ts}).dropna()
        diffs = frame.groupby(PATIENT_ID, sort=False)[TIMESTAMP].diff()
        # Repeated timestamps are reported as duplicate errors; here we only flag rows that
        # are out of chronological order. Downstream functions sort by (patient_id,
        # timestamp), so this is a warning rather than an error.
        out_of_order = int((diffs < pd.Timedelta(0)).sum())
        if out_of_order:
            report.add(
                "warning",
                "timestamps",
                f"{out_of_order} row(s) not in increasing time order within patient "
                "(data will be sorted by patient_id, timestamp downstream)",
                TIMESTAMP,
                out_of_order,
            )

    if expected_frequency:
        valid = ts.dropna()
        misaligned = int((valid != valid.dt.floor(expected_frequency)).sum())
        if misaligned:
            report.add(
                "warning",
                "timestamps",
                f"{misaligned} timestamp(s) not aligned to '{expected_frequency}'",
                TIMESTAMP,
                misaligned,
            )
    return ts
