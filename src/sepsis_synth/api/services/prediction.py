"""Risk prediction from observation histories (reuses ``ModelArtifact`` and causal features)."""

from __future__ import annotations

from typing import Any

import pandas as pd

from sepsis_synth.api.config import Settings
from sepsis_synth.api.errors import LimitExceededError, UnavailableError, UnprocessableError
from sepsis_synth.api.registry import ModelEntry, ModelRegistry
from sepsis_synth.api.services import observations as obs_svc
from sepsis_synth.api.storage import Storage
from sepsis_synth.config import PATIENT_ID, TIMESTAMP
from sepsis_synth.persistence import FeatureSchemaError, ModelArtifact

DISCLAIMER = (
    "Educational prototype trained on synthetic data only. Probabilities are model outputs, "
    "not diagnoses, and must not inform clinical decisions."
)
SINGLE_OBSERVATION_WARNING = (
    "single observation without history: rolling, trend and time-since features describe "
    "one point, and hours_since_admission is 0. The model was trained on patient histories, "
    "so this estimate is less reliable than one from a history."
)
SINGLE_PATIENT_PLACEHOLDER = "SYN-00000"


def model_ref(entry: ModelEntry, art: ModelArtifact) -> dict[str, Any]:
    s = entry.summary()
    return {
        "model_id": entry.model_id,
        "algorithm": entry.algorithm,
        "version": entry.version,
        "artifact_sha256": entry.sha256,
        "threshold": float(art.threshold),
        "calibration": s["calibration"],
        "risk_bands": s["risk_bands"],
        "provenance_status": entry.provenance.status,
    }


class ModelResolver:
    def __init__(self, registry: ModelRegistry, storage: Storage) -> None:
        self.registry = registry
        self.storage = storage

    def resolve_id(self, model_id: str | None) -> str:
        if model_id:
            return model_id
        pref = self.storage.get_preferences().get("selected_model_id")
        # A preference naming a model that has since disappeared falls back to the default.
        if pref and any(e.model_id == pref for e in self.registry.entries()):
            return pref
        default = self.registry.default_model_id()
        if default is None:
            raise UnavailableError(
                "no model is available; run the bootstrap command", code="no_models"
            )
        return default

    def load(self, model_id: str | None) -> tuple[ModelEntry, ModelArtifact]:
        return self.registry.artifact(self.resolve_id(model_id))


def _history_info(df: pd.DataFrame) -> dict[str, Any]:
    ts = df[TIMESTAMP]
    n = len(df)
    return {
        "type": "single_observation" if n == 1 else "history",
        "n_observations": n,
        "first_timestamp": ts.min().isoformat(),
        "last_timestamp": ts.max().isoformat(),
        "span_hours": float((ts.max() - ts.min()).total_seconds() / 3600),
    }


def _missing_warnings(df: pd.DataFrame) -> list[str]:
    from sepsis_synth.config import VITAL_COLUMNS

    last = df.sort_values(TIMESTAMP).iloc[-1]
    missing = [c for c in VITAL_COLUMNS if pd.isna(last[c])]
    if not missing:
        return []
    return [
        f"latest observation has no value for {', '.join(missing)}. Features carry the "
        "patient's last earlier value forward and set missingness indicators; a signal "
        "never observed for this patient is imputed inside the model pipeline (training-"
        "split median for scaled models; native missing-value handling for tree models)"
    ]


class PredictionService:
    def __init__(self, settings: Settings, models: ModelResolver) -> None:
        self.settings = settings
        self.models = models

    def _predict(self, art: ModelArtifact, df: pd.DataFrame) -> pd.DataFrame:
        try:
            return art.predict_observations(df)
        except FeatureSchemaError as exc:
            raise UnprocessableError(
                f"incompatible feature schema: {exc}", code="incompatible_schema"
            ) from None

    def _result(self, art, df, preds, warnings_, issues, patient_id, output) -> dict[str, Any]:
        preds = preds.sort_values(TIMESTAMP)
        if output == "last":
            preds = preds.iloc[[-1]]
        points = [
            {
                "timestamp": r[TIMESTAMP].isoformat(),
                "probability": float(r["probability"]),
                "risk_category": str(r["risk_category"]),
                "above_threshold": bool(r["probability"] >= art.threshold),
            }
            for _, r in preds.iterrows()
        ]
        hist = _history_info(df)
        warns = list(warnings_)
        if hist["type"] == "single_observation":
            warns.insert(0, SINGLE_OBSERVATION_WARNING)
        warns += _missing_warnings(df)
        return {
            "patient_id": patient_id,
            "history": hist,
            "predictions": points,
            "validation_warnings": issues,
            "warnings": warns,
        }

    def predict_single(self, req) -> dict[str, Any]:
        entry, art = self.models.load(req.model_id)
        pid = req.patient_id or SINGLE_PATIENT_PLACEHOLDER
        df = obs_svc.frame(pid, [req.observation])
        issues = obs_svc.validate(df)
        preds = self._predict(art, df)
        result = self._result(art, df, preds, [], issues, req.patient_id, "all")
        return {"model": model_ref(entry, art), "result": result, "disclaimer": DISCLAIMER}

    def predict_history(self, req) -> dict[str, Any]:
        if len(req.observations) > self.settings.max_history_rows:
            raise LimitExceededError(
                f"at most {self.settings.max_history_rows} observations per history"
            )
        entry, art = self.models.load(req.model_id)
        df = obs_svc.frame(req.patient_id, req.observations)
        issues = obs_svc.validate(df)
        preds = self._predict(art, df)
        result = self._result(art, df, preds, [], issues, req.patient_id, req.output)
        return {"model": model_ref(entry, art), "result": result, "disclaimer": DISCLAIMER}

    def predict_batch(self, req) -> dict[str, Any]:
        df = obs_svc.histories_frame(
            req.patients,
            max_patients=self.settings.max_batch_patients,
            max_rows=self.settings.max_batch_rows,
        )
        for h in req.patients:
            if len(h.observations) > self.settings.max_history_rows:
                raise LimitExceededError(
                    f"at most {self.settings.max_history_rows} observations per history"
                )
        entry, art = self.models.load(req.model_id)
        issues = obs_svc.validate(df)
        preds = self._predict(art, df)
        results = []
        for h in req.patients:
            sub = df[df[PATIENT_ID] == h.patient_id]
            p = preds[preds[PATIENT_ID] == h.patient_id]
            mine = [i for i in issues if h.patient_id in i["message"]] or []
            results.append(self._result(art, sub, p, [], mine, h.patient_id, req.output))
        return {
            "model": model_ref(entry, art),
            "results": results,
            "n_patients": len(results),
            "n_rows": len(df),
            "batch_validation_warnings": issues,
            "disclaimer": DISCLAIMER,
        }
