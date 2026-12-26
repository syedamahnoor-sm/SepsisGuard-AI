"""Observation-level anomaly scoring with the Phase 4 IQR rule.

The fences are fitted by the bootstrap on **training** patients of the demo training
cohort and stored as JSON (no pickle). Each scored row gets exactly one status:

* ``invalid_observation``: a value lies outside the validator's plausible range. Such a
  value cannot be physiological - it is a data-entry or device error - and is not scored.
* ``statistical_anomaly``: valid, but beyond the IQR fences of the training distribution.
  It may be a measurement artifact **or** a genuine physiological change; the detector
  cannot tell which, and neither is a sepsis prediction.
* ``within_fences``: nothing unusual by this rule.

For stored cohorts the retrospective ground truth of injected artifacts is reported
separately so a reader can see which anomalies were injected measurement artifacts.
"""

from __future__ import annotations

import json
from typing import Any

import pandas as pd

from sepsis_synth.anomaly import AnomalyConfig, AnomalyDetector, split_invalid_rows
from sepsis_synth.api.config import Settings
from sepsis_synth.api.errors import UnavailableError, UnprocessableError
from sepsis_synth.config import (
    AGE,
    DEFAULT_VALID_RANGES,
    MEASURED_COLUMNS,
    PATIENT_ID,
    TIMESTAMP,
)
from sepsis_synth.validation import validate_dataframe

FENCES_FILE = "iqr_fences.json"
NOTE = (
    "A statistical anomaly is an unusual reading, not a sepsis prediction or a "
    "diagnosis; it can be a measurement artifact or a genuine physiological change."
)


class AnomalyService:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._detector: AnomalyDetector | None = None
        self._meta: dict[str, Any] | None = None

    @property
    def path(self):
        return self.settings.data_dir / "unsupervised" / FENCES_FILE

    def load(self) -> None:
        self._detector, self._meta = None, None
        if not self.path.is_file():
            return
        try:
            doc = json.loads(self.path.read_text())
            fences = pd.DataFrame(doc["fences"]).T[["q1", "q3", "iqr"]].astype(float)
            fences = fences.loc[[c for c in MEASURED_COLUMNS if c in fences.index]]
            cfg = AnomalyConfig(iqr_k=float(doc["iqr_k"]), iqr_signals=tuple(fences.index))
        except (OSError, ValueError, KeyError, TypeError):
            return
        self._detector = AnomalyDetector("iqr", cfg, cfg.iqr_k, 0.0, fences=fences)
        self._meta = {k: doc.get(k) for k in ("iqr_k", "fit_on", "created_at")}

    def info(self) -> dict[str, Any]:
        return {
            "available": self._detector is not None,
            "method": "iqr",
            **(self._meta or {}),
            "note": NOTE,
        }

    def score(self, df: pd.DataFrame, artifacts: pd.DataFrame | None = None) -> dict[str, Any]:
        if self._detector is None:
            raise UnavailableError(
                "anomaly fences are not available; run the bootstrap command",
                code="anomaly_unavailable",
            )
        # Structural checks and age only: out-of-range vitals become row-level
        # "invalid_observation" results instead of rejecting the request.
        report = validate_dataframe(
            df,
            ranges={AGE: DEFAULT_VALID_RANGES[AGE]},
            required_columns=df.columns,
            missing_error_threshold=1.01,
        )
        errors = [str(i) for i in report.errors]
        if errors:
            raise UnprocessableError("observations failed validation", details=errors)
        df = df.sort_values(TIMESTAMP).reset_index(drop=True)
        valid, invalid = split_invalid_rows(df)
        det = self._detector
        fences = det.fences
        rows: list[dict[str, Any]] = [None] * len(df)  # type: ignore[list-item]
        for i in invalid.index:
            r = df.loc[i]
            bad = [
                c
                for c in MEASURED_COLUMNS
                if pd.notna(r[c])
                and not (DEFAULT_VALID_RANGES[c][0] <= r[c] <= DEFAULT_VALID_RANGES[c][1])
            ]
            rows[i] = {
                "timestamp": r[TIMESTAMP].isoformat(),
                "status": "invalid_observation",
                "score": None,
                "invalid_signals": bad,
                "flagged_signals": [],
            }
        if len(valid):
            scores = det.score(valid)
            for pos, i in enumerate(valid.index):
                r = valid.loc[i]
                flagged = []
                for sig in fences.index:
                    v = r[sig]
                    if pd.isna(v):
                        continue
                    q1, q3, iqr = fences.loc[sig, ["q1", "q3", "iqr"]]
                    if v < q1 - det.threshold * iqr or v > q3 + det.threshold * iqr:
                        flagged.append(
                            {
                                "signal": sig,
                                "value": float(v),
                                "direction": "low" if v < q1 else "high",
                                "fence": float(q1 - det.threshold * iqr)
                                if v < q1
                                else float(q3 + det.threshold * iqr),
                            }
                        )
                s = float(scores[pos])
                rows[i] = {
                    "timestamp": r[TIMESTAMP].isoformat(),
                    "status": "statistical_anomaly" if s > det.threshold else "within_fences",
                    "score": s,
                    "invalid_signals": [],
                    "flagged_signals": flagged,
                }
        if artifacts is not None:
            keys = {
                (t.isoformat(), s)
                for t, s in zip(artifacts[TIMESTAMP], artifacts["signal"], strict=True)
            }
            for r in rows:
                r["retrospective_injected_artifact_signals"] = sorted(
                    s for (t, s) in keys if t == r["timestamp"]
                )
        counts: dict[str, int] = {}
        for r in rows:
            counts[r["status"]] = counts.get(r["status"], 0) + 1
        return {
            "patient_id": str(df[PATIENT_ID].iloc[0]),
            "method": {
                "name": "iqr",
                "k": det.threshold,
                "score": "max over signals of distance beyond the IQR fence, in IQR "
                "units (0 = inside the fences)",
                "fit_on": (self._meta or {}).get("fit_on"),
            },
            "counts": counts,
            "rows": rows,
            "note": NOTE,
            **(
                {
                    "retrospective_note": "Injected-artifact flags are simulation ground truth, "
                    "available only for generated cohorts."
                }
                if artifacts is not None
                else {}
            ),
        }
