"""Trusted local model registry.

Models are discovered **only** in the configured ``<data_dir>/models`` directory: one
sub-directory per model whose name is the model ID. IDs are validated against a strict
pattern before any filesystem access and resolved paths must stay inside the models
directory (symlinks pointing elsewhere are rejected). No endpoint accepts a path, and no
endpoint uploads or deserialises client data.

Discovery reads ``metadata.json`` and checks the SHA-256 of ``model.joblib`` without
unpickling it. The model is unpickled lazily on first use (hash verified again by
:func:`sepsis_synth.persistence.load_artifact`) and cached in memory. Provenance is checked
with :func:`sepsis_synth.provenance.verify_provenance`; artifacts written before Phase 7
report ``unverifiable``.
"""

from __future__ import annotations

import json
import logging
import re
import threading
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from sepsis_synth.algorithms import ALGORITHMS
from sepsis_synth.api.errors import NotFoundError, UnavailableError, UnprocessableError
from sepsis_synth.persistence import (
    ARTIFACT_SCHEMA_VERSION,
    METADATA_FILE,
    MODEL_FILE,
    ArtifactIntegrityError,
    ModelArtifact,
    _sha256,
    load_artifact,
)
from sepsis_synth.provenance import ProvenanceReport, load_background, verify_provenance

log = logging.getLogger("sepsis_synth.api")
MODEL_ID_PATTERN = r"^[a-z0-9][a-z0-9_-]{0,63}$"
_MODEL_ID = re.compile(MODEL_ID_PATTERN)
MAX_METADATA_BYTES = 2_000_000
_SUMMARY_KEYS = (
    "experiment",
    "trained_on",
    "threshold_rule",
    "hyperparameters",
    "selection_criterion",
    "best_params",
)


def validate_model_id(model_id: str) -> str:
    if not isinstance(model_id, str) or not _MODEL_ID.fullmatch(model_id):
        raise UnprocessableError(
            "invalid model_id: use 1-64 lowercase letters, digits, '-' or '_'",
            code="invalid_model_id",
        )
    return model_id


def safe_child(root: Path, name: str) -> Path | None:
    """``root / name`` if it is a real directory inside ``root`` (no traversal/symlink)."""
    candidate = root / name
    try:
        resolved = candidate.resolve(strict=True)
    except (FileNotFoundError, OSError):
        return None
    if candidate.is_symlink() or candidate.is_junction() or not resolved.is_dir():
        return None
    if not resolved.is_relative_to(root.resolve()):
        return None
    return resolved


@dataclass
class ModelEntry:
    model_id: str
    directory: Path
    status: str  # available | integrity_failed | invalid
    reason: str | None
    metadata: dict[str, Any]
    provenance: ProvenanceReport
    _artifact: ModelArtifact | None = None
    _background: pd.DataFrame | None = None
    _deep: dict[str, Any] | None = None
    lock: threading.Lock = field(default_factory=threading.Lock)

    def deep_provenance(self) -> dict[str, Any]:
        """Deep check (regenerates the cohort): computed once per discovered artifact and
        serialised by the entry lock, so repeated calls cost nothing."""
        with self.lock:
            if self._deep is None:
                self._deep = verify_provenance(self.directory, deep=True).to_dict()
            return self._deep

    @property
    def algorithm(self) -> str | None:
        name = self.metadata.get("model_name")
        return name if name in ALGORITHMS else None

    @property
    def sha256(self) -> str | None:
        return self.metadata.get("model_sha256")

    @property
    def version(self) -> str:
        sha = self.sha256 or "unknown"
        return f"{sha[:12]}"

    def split_record(self) -> dict[str, Any] | None:
        """Contents of ``split.json`` when provenance is verified (else None). The file is
        re-hashed against the value recorded at discovery; a change marks provenance
        ``failed`` instead of returning unverified data."""
        if self.provenance.status != "verified":
            return None
        from sepsis_synth.provenance import ProvenanceIntegrityError, load_split

        try:
            return load_split(self.directory, self._prov_sha("split_sha256"))
        except (ProvenanceIntegrityError, OSError, ValueError):
            self._mark_provenance_failed("split.json changed after verification")
            return None

    def _prov_sha(self, key: str) -> str | None:
        return (self.metadata.get("provenance") or {}).get(key)

    def _mark_provenance_failed(self, reason: str) -> None:
        self.provenance = ProvenanceReport("failed", reasons=[reason])
        self._background = None
        log.warning(
            "provenance failed after discovery",
            extra={"event": "provenance_failed", "model_id": self.model_id},
        )

    def summary(self) -> dict[str, Any]:
        m = self.metadata
        return {
            "model_id": self.model_id,
            "status": self.status,
            "status_reason": self.reason,
            "algorithm": self.algorithm,
            "version": self.version,
            "artifact_sha256": self.sha256,
            "artifact_schema_version": m.get("artifact_schema_version"),
            "created_at": m.get("created_at"),
            "threshold": m.get("threshold"),
            "calibration": m.get("calibration"),
            "risk_bands": _bands(m.get("risk_bands")),
            "n_features": m.get("n_features"),
            "provenance_status": self.provenance.status,
            "loaded": self._artifact is not None,
        }

    def detail(self) -> dict[str, Any]:
        m = self.metadata
        out = self.summary()
        out.update(
            {
                "feature_schema": {
                    "feature_columns": m.get("feature_columns", []),
                    "feature_config": m.get("feature_config"),
                },
                "training": {k: m[k] for k in _SUMMARY_KEYS if k in m},
                "training_seed": m.get("seed"),
                "evaluation_summary": {
                    "validation_metrics": m.get("validation_metrics"),
                    "note": "Recorded at training time on the validation split (synthetic data).",
                }
                if m.get("validation_metrics")
                else None,
                "library_versions": m.get("library_versions"),
                "provenance": self.provenance.to_dict(),
                "security_note": m.get("security_note"),
                "disclaimer": m.get("disclaimer"),
            }
        )
        return out


def _bands(raw) -> list[dict[str, Any]] | None:
    if not raw:
        return None
    return [
        {"category": c, "upper": None if u in ("inf", float("inf")) else float(u)} for c, u in raw
    ]


class ModelRegistry:
    def __init__(self, models_dir: Path) -> None:
        self.root = models_dir
        self._entries: dict[str, ModelEntry] = {}
        self._lock = threading.Lock()

    # --- discovery ------------------------------------------------------------------
    def refresh(self) -> None:
        entries: dict[str, ModelEntry] = {}
        if self.root.is_dir():
            for child in sorted(self.root.iterdir()):
                if not _MODEL_ID.fullmatch(child.name):
                    continue
                directory = safe_child(self.root, child.name)
                if directory is None:
                    continue
                if not (directory / METADATA_FILE).is_file():
                    continue
                entries[child.name] = self._inspect(child.name, directory)
        with self._lock:
            # Keep already-loaded artifacts whose hash is unchanged.
            for mid, new in entries.items():
                old = self._entries.get(mid)
                if old is not None and old._artifact is not None and old.sha256 == new.sha256:
                    new._artifact = old._artifact
                    # The background is reused only if its verified hash is unchanged.
                    if new.provenance.status == "verified" and old._prov_sha(
                        "background_sha256"
                    ) == new._prov_sha("background_sha256"):
                        new._background = old._background
            self._entries = entries
        log.info(
            "model registry refreshed",
            extra={"event": "registry_refresh", "detail": {"n_models": len(entries)}},
        )

    def _inspect(self, model_id: str, directory: Path) -> ModelEntry:
        meta_path = directory / METADATA_FILE
        empty = ProvenanceReport("unverifiable", reasons=["metadata unreadable"])
        try:
            if meta_path.stat().st_size > MAX_METADATA_BYTES:
                raise ValueError("metadata too large")
            meta = json.loads(meta_path.read_text())
            if not isinstance(meta, dict):
                raise ValueError("metadata is not an object")
        except (OSError, ValueError) as exc:
            return ModelEntry(
                model_id, directory, "invalid", f"unreadable metadata ({exc})", {}, empty
            )
        status, reason = "available", None
        model_path = directory / meta.get("model_file", MODEL_FILE)
        if meta.get("artifact_schema_version") != ARTIFACT_SCHEMA_VERSION:
            status, reason = "invalid", "unsupported artifact schema version"
        elif meta.get("model_name") not in ALGORITHMS:
            status, reason = "invalid", "unsupported algorithm"
        elif model_path.name != MODEL_FILE or not model_path.is_file():
            status, reason = "invalid", "model file missing"
        elif _sha256(model_path) != meta.get("model_sha256"):
            status, reason = "integrity_failed", "model file SHA-256 does not match metadata"
        try:
            prov = verify_provenance(directory)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            prov = ProvenanceReport(
                "failed", reasons=[f"provenance unreadable ({type(exc).__name__})"]
            )
        return ModelEntry(model_id, directory, status, reason, meta, prov)

    # --- access ---------------------------------------------------------------------
    def entries(self) -> list[ModelEntry]:
        with self._lock:
            return list(self._entries.values())

    def get(self, model_id: str) -> ModelEntry:
        validate_model_id(model_id)
        with self._lock:
            entry = self._entries.get(model_id)
        if entry is None:
            raise NotFoundError(f"model {model_id!r} not found", code="model_not_found")
        return entry

    def artifact(self, model_id: str) -> tuple[ModelEntry, ModelArtifact]:
        entry = self.get(model_id)
        if entry.status != "available":
            raise UnavailableError(
                f"model {model_id!r} is unavailable: {entry.reason}", code="model_unavailable"
            )
        with entry.lock:
            if entry._artifact is None:
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", UserWarning)
                        art = load_artifact(entry.directory, verify_hash=True)
                    # The loaded model must be the one inspected at discovery (guards
                    # against the directory being replaced between refresh and load).
                    if art.metadata.get("model_sha256") != entry.sha256:
                        raise ArtifactIntegrityError("model changed since discovery")
                    entry._artifact = art
                except (ArtifactIntegrityError, FileNotFoundError, ValueError) as exc:
                    entry.status, entry.reason = "integrity_failed", type(exc).__name__
                    log.warning(
                        "model failed to load",
                        extra={"event": "model_load_failed", "model_id": model_id},
                    )
                    raise UnavailableError(
                        f"model {model_id!r} failed integrity checks", code="model_unavailable"
                    ) from None
            return entry, entry._artifact

    def background(self, entry: ModelEntry, artifact: ModelArtifact) -> pd.DataFrame | None:
        """Verified training background, or None when provenance is not verified."""
        if entry.provenance.status != "verified":
            return None
        from sepsis_synth.provenance import ProvenanceIntegrityError

        with entry.lock:
            if entry._background is None:
                try:
                    entry._background = load_background(
                        entry.directory,
                        artifact.feature_columns,
                        entry._prov_sha("background_sha256"),
                    )
                except (ProvenanceIntegrityError, OSError, ValueError, KeyError):
                    entry._mark_provenance_failed("background.csv changed after verification")
                    return None
            return entry._background

    def default_model_id(self) -> str | None:
        available = [e.model_id for e in self.entries() if e.status == "available"]
        return available[0] if available else None
