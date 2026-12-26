"""Synthetic-note classification, concept extraction and text explanations (Phase 5/6).

Text models are discovered only in ``<data_dir>/text_models/<id>/`` and
``<data_dir>/reports/<id>/text_model/`` (trusted local directories, same ID and path rules
as the model registry); the joblib file is hash-checked before it is unpickled.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

import numpy as np

from sepsis_synth.api.config import Settings
from sepsis_synth.api.errors import (
    LimitExceededError,
    NotFoundError,
    UnavailableError,
    UnprocessableError,
)
from sepsis_synth.api.registry import _MODEL_ID, safe_child, validate_model_id
from sepsis_synth.concepts import extract_concepts
from sepsis_synth.explain_text import explain_note
from sepsis_synth.nlp_models import TEXT_METADATA_FILE, TEXT_MODEL_FILE, load_text_model
from sepsis_synth.persistence import ArtifactIntegrityError, _sha256

TEMPLATE_WARNING = (
    "Text models were trained on template-generated synthetic notes. Accuracy on these "
    "templates says little about real clinical writing; unfamiliar phrasing, spelling or "
    "abbreviations can be misclassified."
)
NOT_DIAGNOSIS = "Note categories are synthetic labels, not diagnoses."


class TextModelEntry:
    def __init__(
        self, model_id: str, directory: Path, meta: dict[str, Any], status: str, reason: str | None
    ) -> None:
        self.model_id, self.directory, self.meta = model_id, directory, meta
        self.status, self.reason = status, reason
        self.pipeline = None
        self.lock = threading.Lock()

    def summary(self) -> dict[str, Any]:
        m = self.meta
        return {
            "model_id": self.model_id,
            "status": self.status,
            "status_reason": self.reason,
            "configuration": m.get("configuration"),
            "classes": m.get("classes"),
            "artifact_sha256": m.get("model_sha256"),
            "created_at": m.get("created_at"),
            "test_macro_f1": m.get("test_macro_f1"),
            "trained_on": m.get("trained_on"),
            "schema_version": m.get("schema_version"),
            "disclaimer": m.get("disclaimer"),
        }


class NLPService:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._entries: dict[str, TextModelEntry] = {}

    def refresh(self) -> None:
        found: dict[str, TextModelEntry] = {}
        for root, sub in (
            (self.settings.text_models_dir, None),
            (self.settings.reports_dir, "text_model"),
        ):
            if not root.is_dir():
                continue
            for child in sorted(root.iterdir()):
                if not _MODEL_ID.fullmatch(child.name) or child.name in found:
                    continue
                d = safe_child(root, child.name)
                if d is not None and sub is not None:
                    d = safe_child(d, sub)
                if d is None or not (d / TEXT_METADATA_FILE).is_file():
                    continue
                found[child.name] = self._inspect(child.name, d)
        self._entries = found

    def _inspect(self, model_id: str, d: Path) -> TextModelEntry:
        try:
            meta = json.loads((d / TEXT_METADATA_FILE).read_text())
        except (OSError, ValueError):
            return TextModelEntry(model_id, d, {}, "invalid", "unreadable metadata")
        if meta.get("artifact_type") != "sepsis_synth_text_classifier":
            return TextModelEntry(model_id, d, meta, "invalid", "not a text model")
        path = d / TEXT_MODEL_FILE
        if not path.is_file():
            return TextModelEntry(model_id, d, meta, "invalid", "model file missing")
        if _sha256(path) != meta.get("model_sha256"):
            return TextModelEntry(
                model_id, d, meta, "integrity_failed", "model file SHA-256 does not match metadata"
            )
        return TextModelEntry(model_id, d, meta, "available", None)

    def models(self) -> list[dict[str, Any]]:
        return [e.summary() for e in self._entries.values()]

    def _entry(self, model_id: str | None) -> TextModelEntry:
        if model_id is None:
            avail = [e for e in self._entries.values() if e.status == "available"]
            if not avail:
                raise UnavailableError(
                    "no text model is available; run the bootstrap command", code="no_text_models"
                )
            return avail[0]
        validate_model_id(model_id)
        e = self._entries.get(model_id)
        if e is None:
            raise NotFoundError(f"text model {model_id!r} not found", code="model_not_found")
        if e.status != "available":
            raise UnavailableError(
                f"text model {model_id!r} is unavailable: {e.reason}", code="model_unavailable"
            )
        return e

    def _pipeline(self, e: TextModelEntry):
        with e.lock:
            if e.pipeline is None:
                try:
                    e.pipeline, _ = load_text_model(e.directory, verify_hash=True)
                except (ArtifactIntegrityError, FileNotFoundError, ValueError):
                    e.status, e.reason = "integrity_failed", "failed to load"
                    raise UnavailableError(
                        f"text model {e.model_id!r} failed integrity checks",
                        code="model_unavailable",
                    ) from None
            return e.pipeline

    def check_text(self, text: str) -> str:
        if len(text) > self.settings.max_text_chars:
            raise LimitExceededError(
                f"text must be at most {self.settings.max_text_chars} characters"
            )
        if not text.strip():
            raise UnprocessableError(
                "text must contain non-whitespace characters", code="empty_text"
            )
        return text

    def _warnings(self, text: str, oov: list[str] | None = None) -> list[str]:
        w = [TEMPLATE_WARNING]
        if oov:
            w.append(f"{len(oov)} token(s) not in the model vocabulary were ignored")
        return w

    def classify(self, req) -> dict[str, Any]:
        text = self.check_text(req.text)
        e = self._entry(req.model_id)
        pipe = self._pipeline(e)
        classes = [str(c) for c in pipe.classes_]
        pred = str(pipe.predict([text])[0])
        scores: dict[str, float] | None = None
        kind = None
        if hasattr(pipe, "predict_proba"):
            try:
                scores = dict(zip(classes, map(float, pipe.predict_proba([text])[0]), strict=True))
                kind = "probability"
            except AttributeError:
                scores = None
        if scores is None and hasattr(pipe, "decision_function"):
            d = np.atleast_1d(pipe.decision_function([text])[0])
            scores = (
                dict(zip(classes, map(float, d), strict=True)) if len(d) == len(classes) else None
            )
            kind = "decision_score (not a probability)"
        exp = explain_note(pipe, text, top_k=3)
        return {
            "model_id": e.model_id,
            "predicted_category": pred,
            "scores": scores,
            "score_kind": kind,
            "classes": classes,
            "n_terms_in_vocabulary": exp["n_terms_in_vocabulary"],
            "warnings": self._warnings(text, exp["out_of_vocabulary_terms"])
            + (
                [
                    "no model vocabulary term was found: the prediction reflects class "
                    "intercepts only"
                ]
                if exp["n_terms_in_vocabulary"] == 0
                else []
            ),
            "note": NOT_DIAGNOSIS,
        }

    def concepts(self, req) -> dict[str, Any]:
        text = self.check_text(req.text)
        mentions = [m.to_dict() for m in extract_concepts(text)]
        return {
            "mentions": mentions,
            "n_mentions": len(mentions),
            "method": "rule-based lexicon with negation/history cues (Phase 5)",
            "warnings": [TEMPLATE_WARNING],
            "note": "Concept mentions are text annotations, not diagnoses.",
        }

    def explain(self, req) -> dict[str, Any]:
        text = self.check_text(req.text)
        e = self._entry(req.model_id)
        result = explain_note(self._pipeline(e), text, top_k=req.top_k)
        result["api"] = {
            "model_id": e.model_id,
            "warnings": self._warnings(text, result["out_of_vocabulary_terms"]),
        }
        return result
