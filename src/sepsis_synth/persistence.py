"""Saving, loading and using trained model artifacts.

An artifact directory contains:

* ``model.joblib``: the fitted pipeline, the calibrator and the operating settings.
* ``metadata.json``: human-readable metadata. It includes the SHA-256 of
  ``model.joblib``, library versions, the feature schema, threshold and risk bands.

SECURITY WARNING: ``joblib``/``pickle`` files can run arbitrary code when loaded. Only
load artifacts that you created yourself, or that come from a source you fully trust.
The SHA-256 check in :func:`load_artifact` detects accidental corruption, or a model
file that does not match its metadata. It is **not** a security boundary: anyone who can
replace ``model.joblib`` can also rewrite ``metadata.json``. Never load model files
downloaded from the internet or received from others.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import platform
import warnings
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from sepsis_synth.calibration import Calibrator
from sepsis_synth.config import PATIENT_ID, TIMESTAMP
from sepsis_synth.evaluation import to_jsonable
from sepsis_synth.features import FeatureConfig, build_features

ARTIFACT_SCHEMA_VERSION = "1.0"
MODEL_FILE = "model.joblib"
METADATA_FILE = "metadata.json"
SECURITY_NOTE = (
    "Model files are pickled Python objects and can execute code when loaded. Load only "
    "artifacts you created or fully trust. The SHA-256 check guards against corruption, "
    "not against a malicious file."
)


class ArtifactIntegrityError(RuntimeError):
    """The model file does not match the SHA-256 recorded in its metadata."""


class FeatureSchemaError(ValueError):
    """Input features do not match the schema the model was trained on."""


def default_risk_bands(threshold: float) -> list[tuple[str, float]]:
    """``low`` below threshold/2, ``moderate`` below threshold, ``high`` from threshold.

    With a threshold of 0 (every row alerts) the empty lower bands are dropped and every
    probability is ``high``.
    """
    bands = [("low", threshold / 2.0), ("moderate", threshold), ("high", float("inf"))]
    return [(label, upper) for label, upper in bands if upper > 0]


def _library_versions() -> dict[str, str]:
    import sklearn

    from sepsis_synth import __version__

    versions = {
        "sepsis_synth": __version__,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit-learn": sklearn.__version__,
    }
    try:
        import xgboost

        versions["xgboost"] = xgboost.__version__
    except ImportError:  # pragma: no cover
        pass
    return versions


@dataclass
class ModelArtifact:
    """A trained, calibrated model plus everything needed to apply it safely."""

    name: str
    pipeline: Any
    calibrator: Calibrator
    threshold: float
    feature_columns: list[str]
    feature_config: dict[str, Any]
    risk_bands: list[tuple[str, float]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not 0.0 <= self.threshold <= 1.0:
            raise ValueError("threshold must be between 0 and 1")
        if not self.risk_bands:
            self.risk_bands = default_risk_bands(self.threshold)
        validate_risk_bands(self.risk_bands)

    # --- schema & prediction --------------------------------------------------------

    def validate_features(self, features: pd.DataFrame) -> pd.DataFrame:
        """Return ``features[feature_columns]`` or raise :class:`FeatureSchemaError`."""
        missing = [c for c in self.feature_columns if c not in features.columns]
        if missing:
            raise FeatureSchemaError(
                f"{len(missing)} required feature column(s) missing, e.g. {missing[:5]}"
            )
        x = features[self.feature_columns]
        non_numeric = [c for c in x.columns if not pd.api.types.is_numeric_dtype(x[c])]
        if non_numeric:
            raise FeatureSchemaError(f"non-numeric feature column(s): {non_numeric[:5]}")
        return x

    def predict_proba(self, features: pd.DataFrame) -> np.ndarray:
        """Calibrated positive-class probabilities for a feature frame."""
        x = self.validate_features(features)
        raw = self.pipeline.predict_proba(x)[:, 1]
        return self.calibrator.transform(raw)

    def risk_category(self, probabilities) -> np.ndarray:
        p = np.asarray(probabilities, dtype=float)
        names = np.array([name for name, _ in self.risk_bands], dtype=object)
        uppers = np.array([upper for _, upper in self.risk_bands], dtype=float)
        idx = np.searchsorted(uppers, p, side="right")
        return names[np.minimum(idx, len(names) - 1)]

    def predict_features(self, features: pd.DataFrame) -> pd.DataFrame:
        """Predictions for a feature frame (keys kept if present)."""
        prob = self.predict_proba(features)
        out = pd.DataFrame(index=features.index)
        for key in (PATIENT_ID, TIMESTAMP):
            if key in features.columns:
                out[key] = features[key]
        out["probability"] = prob
        out["risk_category"] = self.risk_category(prob)
        out["alert"] = prob >= self.threshold
        return out.reset_index(drop=True)

    def predict_observations(
        self, observations: pd.DataFrame, patient_ids: Sequence[str] | None = None
    ) -> pd.DataFrame:
        """Build features with the stored feature config, then predict.

        ``patient_ids`` restricts prediction to those patients (single-patient or subset
        inference). Features are causal, so each row's prediction uses only that
        patient's data up to that time.
        """
        obs = observations
        if patient_ids is not None:
            wanted = set(patient_ids)
            unknown = wanted - set(obs[PATIENT_ID].unique())
            if unknown:
                raise KeyError(f"unknown patient id(s): {sorted(unknown)[:5]}")
            obs = obs[obs[PATIENT_ID].isin(wanted)]
        feats = build_features(obs, feature_config_from_dict(self.feature_config))
        return self.predict_features(feats)


def validate_risk_bands(bands: Sequence[tuple[str, float]]) -> None:
    if not bands:
        raise ValueError("at least one risk band is required")
    uppers = [u for _, u in bands]
    if any(b <= a for a, b in itertools.pairwise(uppers)):
        raise ValueError("risk band upper bounds must be strictly increasing")
    if uppers[-1] < 1.0:
        raise ValueError("the last risk band must cover probability 1.0")


def feature_config_from_dict(d: dict[str, Any]) -> FeatureConfig:
    kwargs = dict(d)
    for key in ("columns", "windows", "rolling_stats"):
        if key in kwargs:
            kwargs[key] = tuple(kwargs[key])
    return FeatureConfig(**kwargs)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def save_artifact(artifact: ModelArtifact, directory: str | Path) -> Path:
    """Write ``model.joblib`` and ``metadata.json`` into ``directory``."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    model_path = directory / MODEL_FILE
    joblib.dump(
        {
            "schema_version": ARTIFACT_SCHEMA_VERSION,
            "name": artifact.name,
            "pipeline": artifact.pipeline,
            "calibrator": artifact.calibrator,
            "threshold": artifact.threshold,
            "feature_columns": artifact.feature_columns,
            "feature_config": artifact.feature_config,
            "risk_bands": artifact.risk_bands,
        },
        model_path,
    )
    meta = {
        # Caller-supplied metadata first, so the integrity fields below always win.
        **artifact.metadata,
        "artifact_schema_version": ARTIFACT_SCHEMA_VERSION,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "model_name": artifact.name,
        "model_file": MODEL_FILE,
        "model_sha256": _sha256(model_path),
        "library_versions": _library_versions(),
        "threshold": artifact.threshold,
        "calibration": artifact.calibrator.describe(),
        "risk_bands": [[n, (u if np.isfinite(u) else "inf")] for n, u in artifact.risk_bands],
        "n_features": len(artifact.feature_columns),
        "feature_columns": artifact.feature_columns,
        "feature_config": artifact.feature_config,
        "security_note": SECURITY_NOTE,
        "disclaimer": "Trained on synthetic data only; not for clinical use.",
    }
    (directory / METADATA_FILE).write_text(
        json.dumps(to_jsonable(meta), indent=2, allow_nan=False) + "\n"
    )
    return directory


def load_artifact(directory: str | Path, *, verify_hash: bool = True) -> ModelArtifact:
    """Load a **trusted, locally created** artifact (see the module security warning).

    Raises :class:`ArtifactIntegrityError` if the model file's SHA-256 does not match
    ``metadata.json``. Warns if library versions differ from those used for training.
    """
    directory = Path(directory)
    meta_path = directory / METADATA_FILE
    model_path = directory / MODEL_FILE
    if not meta_path.exists() or not model_path.exists():
        raise FileNotFoundError(f"{directory} does not contain {MODEL_FILE} and {METADATA_FILE}")
    meta = json.loads(meta_path.read_text())
    if verify_hash and _sha256(model_path) != meta.get("model_sha256"):
        raise ArtifactIntegrityError(
            "model.joblib does not match the SHA-256 in metadata.json; refusing to load"
        )
    current = _library_versions()
    trained = meta.get("library_versions", {})
    differing = {
        k: (trained[k], current[k])
        for k in ("scikit-learn", "xgboost", "numpy")
        if k in trained and k in current and trained[k] != current[k]
    }
    if differing:
        warnings.warn(f"library versions differ from training: {differing}", stacklevel=2)
    payload = joblib.load(model_path)
    meta_extra = {k: v for k, v in meta.items() if k not in ("feature_columns", "feature_config")}
    return ModelArtifact(
        name=payload["name"],
        pipeline=payload["pipeline"],
        calibrator=payload["calibrator"],
        threshold=float(payload["threshold"]),
        feature_columns=list(payload["feature_columns"]),
        feature_config=dict(payload["feature_config"]),
        risk_bands=[(n, float(u)) for n, u in payload["risk_bands"]],
        metadata=meta_extra,
    )
