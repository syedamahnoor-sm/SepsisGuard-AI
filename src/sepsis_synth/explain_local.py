"""Individual prediction explanations and patient risk trajectories (stable JSON schema).

The response dictionaries defined here (``schema_version`` 6.0) are the contract for a
future API and dashboard. Computation lives here; plotting lives in
:mod:`sepsis_synth.explain_plots`; nothing in this module draws.

Temporal safety: features are causal (each row uses only that patient's observations up
to its timestamp), contributions for a row depend only on that row and the fixed
training background, and alerts are generated forwards in time. A trajectory computed
from observations truncated at time *t* therefore matches the full trajectory up to *t*
(tested). One display element is deliberately retrospective: which features appear in
``contribution_matrix`` is chosen over the whole window (each value is still causal).
Simulated onset information is attached only under ``retrospective`` for display; it is
never passed to the model or the explainer.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from sepsis_synth.config import PATIENT_ID, TIMESTAMP
from sepsis_synth.early_warning import AlertPolicy, generate_alerts
from sepsis_synth.explain_global import GROUP_DISPLAY, aggregate_groups, feature_group
from sepsis_synth.explain_shap import (
    EXPLAINERS,
    ShapExplanation,
    algorithm_of,
    explain,
    uncalibrated_probability,
)
from sepsis_synth.features import HOURS_SINCE_ADMISSION, build_features
from sepsis_synth.persistence import ModelArtifact, feature_config_from_dict

EXPLANATION_SCHEMA_VERSION = "6.0"
DISCLAIMER = (
    "Explains how a model trained on synthetic data uses its inputs. Contributions are "
    "associations inside this model, not causes, diagnoses or treatment recommendations."
)
SPACE_LABEL = {
    "log_odds": "log-odds",
    "probability": "probability",
    "decision_score": "SVM decision score",
}


def _versions() -> dict[str, str]:
    import shap
    import sklearn

    from sepsis_synth import __version__

    return {
        "schema": EXPLANATION_SCHEMA_VERSION,
        "sepsis_synth": __version__,
        "shap": shap.__version__,
        "scikit_learn": sklearn.__version__,
    }


def _fmt(v: float) -> str:
    return f"{v:.3g}" if abs(v) < 1000 else f"{v:.0f}"


class PredictionExplainer:
    """Explain a :class:`ModelArtifact`'s predictions with SHAP.

    Args:
        artifact: trained (and calibrated) model.
        background: **training** feature rows (any columns that include the model's).
            Optional only for scikit-learn tree models (path-dependent SHAP).
        top_k: contributions listed per prediction.
        seed, max_evals: for the model-agnostic permutation explainer.
    """

    def __init__(
        self,
        artifact: ModelArtifact,
        background: pd.DataFrame | None = None,
        *,
        top_k: int = 8,
        seed: int = 42,
        max_evals: int | None = None,
    ) -> None:
        if top_k < 1:
            raise ValueError("top_k must be >= 1")
        self.artifact = artifact
        self.algorithm = algorithm_of(artifact.pipeline)
        self.method = EXPLAINERS[self.algorithm]
        if background is not None:
            background = artifact.validate_features(background).reset_index(drop=True)
            if background.empty:
                raise ValueError("background has no rows")
        elif self.method != "tree_path_dependent":
            raise ValueError(f"{self.algorithm} needs a training background sample")
        self.background = background
        self.top_k = top_k
        self.seed = seed
        self.max_evals = max_evals

    # --- computation ------------------------------------------------------------------

    def shap(self, features: pd.DataFrame) -> ShapExplanation:
        x = self.artifact.validate_features(features)
        return explain(
            self.artifact.pipeline,
            x,
            self.background,
            algorithm=self.algorithm,
            seed=self.seed,
            max_evals=self.max_evals,
        )

    def explain_features(self, features: pd.DataFrame) -> list[dict[str, Any]]:
        """One schema-6.0 explanation per row of a feature frame."""
        if features.empty:
            return []
        e = self.shap(features)
        cal = e.calibrated(self.artifact.calibrator)
        p_unc = uncalibrated_probability(e.output, e.output_space)
        p_cal = self.artifact.calibrator.transform(p_unc)
        cats = self.artifact.risk_category(p_cal)
        groups = aggregate_groups(e.values, e.feature_names)
        out = []
        for i in range(len(features)):
            row = features.iloc[i]
            out.append(self._response(e, i, row, p_unc[i], p_cal[i], cats[i], cal, groups.iloc[i]))
        return out

    def explain_observations(
        self, observations: pd.DataFrame, patient_id: str, timestamp=None
    ) -> dict[str, Any]:
        """Explain one prediction from a patient's raw history.

        Uses only observations at or before ``timestamp`` (default: the last one).
        """
        feats = self._patient_features(observations, patient_id, timestamp)
        return self.explain_features(feats.iloc[[-1]])[0]

    def trajectory(
        self,
        observations: pd.DataFrame,
        patient_id: str,
        *,
        until=None,
        cooldown_hours: float = 6.0,
        patients: pd.DataFrame | None = None,
        n_features: int = 10,
    ) -> dict[str, Any]:
        """Risk, alerts and contributions at every observation time of one patient."""
        feats = self._patient_features(observations, patient_id, until)
        e = self.shap(feats)
        p_unc = uncalibrated_probability(e.output, e.output_space)
        p_cal = self.artifact.calibrator.transform(p_unc)
        preds = pd.DataFrame(
            {PATIENT_ID: patient_id, TIMESTAMP: feats[TIMESTAMP].to_numpy(), "probability": p_cal}
        )
        alerts = generate_alerts(preds, AlertPolicy(self.artifact.threshold, cooldown_hours))
        contrib = e.frame().reset_index(drop=True)
        groups = aggregate_groups(e.values, e.feature_names)
        top = list(contrib.abs().mean().sort_values(ascending=False).index[:n_features])
        miss_cols = [c for c in e.feature_names if c.endswith("_missing")]
        points = []
        for i in range(len(feats)):
            c = contrib.iloc[i]
            order = c.abs().sort_values(ascending=False).index[:3]
            prev = contrib.iloc[i - 1] if i else None
            change = (c - prev) if prev is not None else None
            points.append(
                {
                    "timestamp": feats[TIMESTAMP].iloc[i].isoformat(),
                    "hours_since_admission": float(feats[HOURS_SINCE_ADMISSION].iloc[i]),
                    "probability": float(p_cal[i]),
                    "uncalibrated_probability": float(p_unc[i]),
                    "model_score": float(e.output[i]),
                    "above_threshold": bool(p_cal[i] >= self.artifact.threshold),
                    "alert_event": bool(alerts["alert"].iloc[i]),
                    "risk_category": str(self.artifact.risk_category([p_cal[i]])[0]),
                    "top_features": [
                        {"feature": f, "contribution": float(c[f]), "group": feature_group(f)}
                        for f in order
                    ],
                    "largest_contribution_change": None
                    if change is None
                    else {
                        "feature": str(change.abs().idxmax()),
                        "change": float(change[change.abs().idxmax()]),
                    },
                    "missing_signals": [
                        m.removesuffix("_missing") for m in miss_cols if feats[m].iloc[i] == 1
                    ],
                }
            )
        result = {
            "schema_version": EXPLANATION_SCHEMA_VERSION,
            "type": "risk_trajectory",
            "patient_id": str(patient_id),
            "model": self._model_info(e),
            "threshold": float(self.artifact.threshold),
            "alert_policy": {
                "threshold": float(self.artifact.threshold),
                "cooldown_hours": cooldown_hours,
            },
            "explained_output": e.output_space,
            "base_value": float(e.base_values[0]),
            "points": points,
            "alert_events": [p["timestamp"] for p in points if p["alert_event"]],
            "contribution_matrix": {
                "features": top,
                "timestamps": [p["timestamp"] for p in points],
                "values": contrib[top].to_numpy().T.tolist(),
                "feature_selection": "retrospective display choice: the features with the "
                "highest mean |contribution| over the whole displayed window. Each value "
                "is causal (uses data up to its own time), but which rows are shown "
                "depends on the full window.",
            },
            "group_matrix": {
                "groups": list(groups.columns),
                "values": groups.to_numpy().T.tolist(),
            },
            "versions": _versions(),
            "disclaimer": DISCLAIMER,
        }
        if patients is not None:
            result["retrospective"] = retrospective_info(feats, patients, patient_id)
        return result

    # --- helpers -------------------------------------------------------------------------

    def _patient_features(self, observations, patient_id, until) -> pd.DataFrame:
        obs = observations[observations[PATIENT_ID] == patient_id]
        if obs.empty:
            raise KeyError(f"unknown patient id {patient_id!r}")
        if until is not None:
            obs = obs[obs[TIMESTAMP] <= pd.Timestamp(until)]
            if obs.empty:
                raise ValueError(f"no observations for {patient_id} at or before {until}")
        feats = build_features(obs, feature_config_from_dict(self.artifact.feature_config))
        return feats.reset_index(drop=True)

    def _model_info(self, e: ShapExplanation) -> dict[str, Any]:
        meta = self.artifact.metadata
        return {
            "name": self.artifact.name,
            "algorithm": self.algorithm,
            "calibration": self.artifact.calibrator.describe(),
            "threshold": float(self.artifact.threshold),
            "n_features": len(self.artifact.feature_columns),
            "artifact_sha256": meta.get("model_sha256"),
            "explanation_method": e.method,
            "background_size": e.background_size,
        }

    def _response(self, e, i, row, p_unc, p_cal, cat, cal, group_row) -> dict[str, Any]:
        vals = e.values[i]
        names = e.feature_names
        order = np.argsort(-np.abs(vals))
        space = SPACE_LABEL[e.output_space]

        def item(j: int) -> dict[str, Any]:
            raw = row[names[j]]
            missing = bool(pd.isna(raw))
            c = float(vals[j])
            value_txt = "missing" if missing else _fmt(float(raw))
            return {
                "feature": names[j],
                "group": feature_group(names[j]),
                "value": None if missing else float(raw),
                "is_missing": missing,
                "contribution": c,
                "direction": "increases" if c > 0 else ("decreases" if c < 0 else "none"),
                "description": (
                    f"{names[j]} = {value_txt} {'raised' if c > 0 else 'lowered'} the model "
                    f"{space} by {abs(c):.3f} relative to the training-background average."
                ),
            }

        top = [item(j) for j in order[: self.top_k]]
        pos = [item(j) for j in order if vals[j] > 0][: self.top_k]
        neg = [item(j) for j in order if vals[j] < 0][: self.top_k]
        calib = {
            k: v
            for k, v in cal.items()
            if k not in ("values", "base_values", "exact_rows", "n_clipped", "max_error")
        }
        if "exact_rows" in cal:  # decided for this row only
            row_exact = bool(cal["exact_rows"][i])
            calib["exact"] = row_exact
            if row_exact:
                calib["reason"] = "Platt scaling is linear in the uncalibrated log-odds"
                calib["base_value"] = float(cal["base_values"][i])
                calib["note"] = "calibrated log-odds = base_value + scale * (sum of contributions)"
            else:
                calib["reason"] = (
                    "uncalibrated probability is beyond the calibrator's clip, so the "
                    "calibrated output is not a linear function of the contributions"
                )
        alert = bool(p_cal >= self.artifact.threshold)
        lead = top[0] if top else None
        summary = (
            f"Calibrated risk {p_cal:.2f} ({cat}{', above' if alert else ', below'} the alert "
            f"threshold {self.artifact.threshold:.2f}). Explained quantity: uncalibrated "
            f"{space}, base {e.base_values[i]:.3f}, model output {e.output[i]:.3f}."
            + (
                f" Largest contribution: {lead['feature']} ({lead['contribution']:+.3f})."
                if lead
                else ""
            )
        )
        miss_ind = {
            c.removesuffix("_missing"): bool(row[c] == 1) for c in names if c.endswith("_missing")
        }
        return {
            "schema_version": EXPLANATION_SCHEMA_VERSION,
            "type": "prediction_explanation",
            "patient_id": str(row[PATIENT_ID]) if PATIENT_ID in row.index else None,
            "timestamp": pd.Timestamp(row[TIMESTAMP]).isoformat()
            if TIMESTAMP in row.index
            else None,
            "prediction": {
                "calibrated_probability": float(p_cal),
                "uncalibrated_probability": float(p_unc),
                "model_score": float(e.output[i]),
                "model_score_space": e.output_space,
                "threshold": float(self.artifact.threshold),
                "alert": alert,
                "risk_category": str(cat),
            },
            "explanation": {
                "method": e.method,
                "algorithm": e.algorithm,
                "explained_output": e.output_space,
                "base_value": float(e.base_values[i]),
                "contributions_sum": float(vals.sum()),
                "model_output": float(e.output[i]),
                "additivity_error": float(abs(e.base_values[i] + vals.sum() - e.output[i])),
                "calibrated_output": calib,
            },
            "top_contributions": top,
            "positive_contributions": pos,
            "negative_contributions": neg,
            "group_contributions": {g: float(v) for g, v in group_row.items()},
            "group_labels": {g: GROUP_DISPLAY[g] for g in group_row.index},
            "missing_indicators": miss_ind,
            "missing_features": [n for n in names if pd.isna(row[n])],
            "summary": summary,
            "model": self._model_info(e),
            "versions": _versions(),
            "disclaimer": DISCLAIMER,
        }


def retrospective_info(feats: pd.DataFrame, patients: pd.DataFrame, pid: str) -> dict[str, Any]:
    """Simulated outcome for display only (never an input)."""
    meta = patients[patients[PATIENT_ID] == pid]
    if meta.empty:
        return {"available": False}
    m = meta.iloc[0]
    start = feats[TIMESTAMP].iloc[0] - pd.Timedelta(
        hours=float(feats[HOURS_SINCE_ADMISSION].iloc[0])
    )
    onset = None
    if bool(m.get("deteriorates", False)) and pd.notna(m.get("onset_hour")):
        onset = (start + pd.Timedelta(hours=float(m["onset_hour"]))).isoformat()
    return {
        "available": True,
        "deteriorates": bool(m.get("deteriorates", False)),
        "onset_time": onset,
        "note": "Simulation ground truth shown retrospectively for evaluation; it is never "
        "an input to the model or the explainer.",
    }


REQUIRED_PREDICTION_KEYS = (
    "schema_version",
    "type",
    "patient_id",
    "timestamp",
    "prediction",
    "explanation",
    "top_contributions",
    "positive_contributions",
    "negative_contributions",
    "group_contributions",
    "missing_indicators",
    "model",
    "versions",
    "disclaimer",
)
REQUIRED_TRAJECTORY_KEYS = (
    "schema_version",
    "type",
    "patient_id",
    "threshold",
    "points",
    "alert_events",
    "contribution_matrix",
    "group_matrix",
    "model",
    "versions",
    "disclaimer",
)


def validate_response(resp: dict[str, Any]) -> None:
    """Raise ``ValueError`` if a response does not follow the 6.0 schema."""
    if resp.get("schema_version") != EXPLANATION_SCHEMA_VERSION:
        raise ValueError(f"unsupported schema_version {resp.get('schema_version')!r}")
    required: Sequence[str]
    if resp.get("type") == "prediction_explanation":
        required = REQUIRED_PREDICTION_KEYS
    elif resp.get("type") == "risk_trajectory":
        required = REQUIRED_TRAJECTORY_KEYS
    else:
        raise ValueError(f"unknown response type {resp.get('type')!r}")
    missing = [k for k in required if k not in resp]
    if missing:
        raise ValueError(f"response missing keys: {missing}")
    if resp["type"] == "prediction_explanation":
        ex = resp["explanation"]
        if abs(ex["base_value"] + ex["contributions_sum"] - ex["model_output"]) > 1e-4:
            raise ValueError("contributions do not add up to the model output")
        p = resp["prediction"]["calibrated_probability"]
        if not 0.0 <= p <= 1.0:
            raise ValueError("calibrated probability out of range")
        for c in resp["top_contributions"]:
            for k in ("feature", "group", "value", "is_missing", "contribution", "direction"):
                if k not in c:
                    raise ValueError(f"contribution missing {k!r}")
    else:
        mat = resp["contribution_matrix"]
        if any(len(r) != len(resp["points"]) for r in mat["values"]):
            raise ValueError("contribution matrix width differs from the number of points")


def response_json_schema() -> dict[str, Any]:
    """JSON-Schema (draft 2020-12) description of a prediction explanation, for clients."""
    num = {"type": "number"}
    contribution = {
        "type": "object",
        "required": ["feature", "group", "value", "is_missing", "contribution", "direction"],
        "properties": {
            "feature": {"type": "string"},
            "group": {"type": "string"},
            "value": {"type": ["number", "null"]},
            "is_missing": {"type": "boolean"},
            "contribution": num,
            "direction": {"enum": ["increases", "decreases", "none"]},
            "description": {"type": "string"},
        },
    }
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "sepsis_synth prediction explanation",
        "type": "object",
        "required": list(REQUIRED_PREDICTION_KEYS),
        "properties": {
            "schema_version": {"const": EXPLANATION_SCHEMA_VERSION},
            "type": {"const": "prediction_explanation"},
            "patient_id": {"type": ["string", "null"]},
            "timestamp": {"type": ["string", "null"], "format": "date-time"},
            "prediction": {
                "type": "object",
                "required": [
                    "calibrated_probability",
                    "uncalibrated_probability",
                    "model_score",
                    "model_score_space",
                    "threshold",
                    "alert",
                    "risk_category",
                ],
                "properties": {
                    "calibrated_probability": {"type": "number", "minimum": 0, "maximum": 1},
                    "uncalibrated_probability": {"type": "number", "minimum": 0, "maximum": 1},
                    "model_score": num,
                    "model_score_space": {"enum": list(SPACE_LABEL)},
                    "threshold": num,
                    "alert": {"type": "boolean"},
                    "risk_category": {"type": "string"},
                },
            },
            "explanation": {
                "type": "object",
                "required": [
                    "method",
                    "explained_output",
                    "base_value",
                    "contributions_sum",
                    "model_output",
                    "additivity_error",
                    "calibrated_output",
                ],
            },
            "top_contributions": {"type": "array", "items": contribution},
            "positive_contributions": {"type": "array", "items": contribution},
            "negative_contributions": {"type": "array", "items": contribution},
            "group_contributions": {"type": "object", "additionalProperties": num},
            "missing_indicators": {"type": "object", "additionalProperties": {"type": "boolean"}},
            "disclaimer": {"type": "string"},
        },
    }
