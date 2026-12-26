"""CSV / JSON export and import helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from sepsis_synth.config import PATIENT_ID, TIMESTAMP
from sepsis_synth.evaluation import to_jsonable


def write_csv(df: pd.DataFrame, path: str | Path) -> Path:
    """Write ``df`` to CSV (ISO timestamps, no index), creating parent directories."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, date_format="%Y-%m-%dT%H:%M:%S")
    return path


def read_csv(path: str | Path) -> pd.DataFrame:
    """Read an observation or feature CSV written by :func:`write_csv`.

    ``patient_id`` is read as a string. ``timestamp`` becomes datetime64 only if
    every non-missing value parses. Otherwise it stays as text, so validation can
    report the bad values instead of silently converting them to NaT.
    """
    df = pd.read_csv(path, dtype={PATIENT_ID: str})
    if TIMESTAMP in df.columns:
        raw = df[TIMESTAMP]
        parsed = pd.to_datetime(raw, errors="coerce", format="ISO8601")
        if not (parsed.isna() & raw.notna()).any():
            df[TIMESTAMP] = parsed
    return df


def write_json(obj: Any, path: str | Path) -> Path:
    """Write ``obj`` as pretty-printed, strictly valid JSON (NaN becomes null)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(to_jsonable(obj), indent=2, allow_nan=False) + "\n")
    return path


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text())
