"""Turn validated request observations into a frame and run the Phase 1 validator."""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd

from sepsis_synth.api.errors import LimitExceededError, UnprocessableError
from sepsis_synth.api.schemas import Observation, PatientHistory
from sepsis_synth.config import (
    AGE,
    LABEL,
    PATIENT_ID,
    REQUIRED_COLUMNS,
    TIMESTAMP,
    VITAL_COLUMNS,
    VITAL_SIGN_COLUMNS,
)
from sepsis_synth.validation import validate_dataframe

INPUT_COLUMNS = (PATIENT_ID, AGE, TIMESTAMP, *VITAL_COLUMNS)
_REQUIRED_INPUT = tuple(c for c in REQUIRED_COLUMNS if c != LABEL)


def frame(patient_id: str, observations: Sequence[Observation]) -> pd.DataFrame:
    rows = [{PATIENT_ID: patient_id, **o.model_dump()} for o in observations]
    df = pd.DataFrame(rows, columns=list(INPUT_COLUMNS))
    df[TIMESTAMP] = pd.to_datetime(df[TIMESTAMP])
    for c in (AGE, *VITAL_COLUMNS):
        df[c] = pd.to_numeric(df[c], errors="raise").astype(float)
    return df


def histories_frame(
    histories: Sequence[PatientHistory], *, max_patients: int, max_rows: int
) -> pd.DataFrame:
    if len(histories) > max_patients:
        raise LimitExceededError(f"at most {max_patients} patients per request")
    n_rows = sum(len(h.observations) for h in histories)
    if n_rows > max_rows:
        raise LimitExceededError(f"at most {max_rows} observations per request")
    ids = [h.patient_id for h in histories]
    if len(set(ids)) != len(ids):
        raise UnprocessableError("duplicate patient_id in request", code="duplicate_patient")
    return pd.concat([frame(h.patient_id, h.observations) for h in histories], ignore_index=True)


def validate(df: pd.DataFrame) -> list[dict]:
    """Errors raise HTTP 422 (with the validator's issues); warnings are returned.

    Duplicate (patient, timestamp) pairs, out-of-range values, invalid identifiers and
    missing ages are errors. Missing vital signs are allowed (models have missingness
    indicators) but reported as warnings; rows with no bedside vital sign at all are
    rejected because there is nothing to score.
    """
    report = validate_dataframe(df, required_columns=_REQUIRED_INPUT, missing_error_threshold=1.01)
    issues = [_issue(i) for i in report.issues]
    errors = [i for i in issues if i["severity"] == "error"]
    empty = df[list(VITAL_SIGN_COLUMNS)].isna().all(axis=1)
    if empty.any():
        errors.append(
            {
                "severity": "error",
                "check": "missing_values",
                "message": f"{int(empty.sum())} observation(s) have no bedside vital "
                "sign; nothing to score",
                "column": None,
                "count": int(empty.sum()),
            }
        )
    if errors:
        code = (
            "duplicate_timestamps"
            if any(e["check"] == "duplicates" for e in errors)
            else "invalid_observations"
        )
        raise UnprocessableError("observations failed validation", details=errors, code=code)
    return [i for i in issues if i["severity"] == "warning"]


def _issue(i) -> dict:
    return {
        "severity": i.level,
        "check": i.check,
        "message": i.message,
        "column": i.column,
        "count": i.count,
    }
