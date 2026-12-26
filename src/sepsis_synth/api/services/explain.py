"""Explanation endpoints: reuse the Phase 6 explainers and schema-6.0 validators.

Backgrounds: SHAP explainers that need a background (linear, interventional tree,
permutation) use only the artifact's **provenance-verified** training background. Legacy
artifacts (provenance ``unverifiable``) can still be explained with path-dependent tree SHAP,
which needs no background; for other algorithms the API refuses with
``background_unverifiable`` rather than guess.

Cost limits: KNN and SVM use the model-agnostic permutation explainer. Single-prediction
explanations run synchronously on a random ``agnostic_background_rows`` subset of the
background (measured cost is documented in the README); trajectories and global
explanations for these models run as bounded background jobs (HTTP 202).
"""

from __future__ import annotations

import hashlib
import json
import threading
import uuid
from typing import Any

import pandas as pd

from sepsis_synth.api.config import Settings
from sepsis_synth.api.errors import LimitExceededError, UnavailableError, UnprocessableError
from sepsis_synth.api.registry import ModelEntry
from sepsis_synth.api.services import observations as obs_svc
from sepsis_synth.api.services.jobs import JobManager
from sepsis_synth.api.services.prediction import ModelResolver
from sepsis_synth.config import PATIENT_ID
from sepsis_synth.explain_local import (
    EXPLANATION_SCHEMA_VERSION,
    PredictionExplainer,
    validate_response,
)
from sepsis_synth.explain_shap import EXPLAINERS, AdditivityError, sample_background
from sepsis_synth.persistence import FeatureSchemaError, ModelArtifact

AGNOSTIC_METHODS = frozenset({"permutation"})
UNITS_NOTE = (
    "Contributions are in the model's explained output space (see explained_output): "
    "log-odds or decision-score units, or probability for tree models explained on the "
    "probability scale. Log-odds contributions are not percentage points."
)
GLOBAL_SEED = 42


class ExplainService:
    def __init__(self, settings: Settings, models: ModelResolver, jobs: JobManager) -> None:
        self.settings = settings
        self.models = models
        self.jobs = jobs
        self._global_cache: dict[str, dict[str, Any]] = {}
        self._lock = threading.Lock()
        # One lock per cache key: concurrent requests for the same uncached global
        # explanation compute it once (single flight) instead of racing.
        self._key_locks: dict[str, threading.Lock] = {}

    # --- helpers ----------------------------------------------------------------------
    def method(self, entry: ModelEntry) -> str:
        return EXPLAINERS[entry.algorithm]

    def _background(self, entry: ModelEntry, art: ModelArtifact) -> tuple[Any, dict]:
        method = self.method(entry)
        if method == "tree_path_dependent":
            return None, {"used": False, "reason": "path-dependent tree SHAP needs none"}
        bg = self.models.registry.background(entry, art)
        if bg is None:
            raise UnavailableError(
                f"{entry.algorithm} is explained with the {method} explainer, which needs a "
                "training background; this artifact's provenance cannot be verified "
                f"(status: {entry.provenance.status}), so no trusted background is available",
                code="background_unverifiable",
            )
        if method in AGNOSTIC_METHODS:
            bg = sample_background(bg, self.settings.agnostic_background_rows, GLOBAL_SEED)
        info = {
            "used": True,
            "source": "training split (provenance verified)",
            "rows": len(bg),
            "patients": int(bg[PATIENT_ID].nunique()),
            "sha256": entry.provenance.summary.get("background_sha256"),
        }
        return bg[art.feature_columns], info

    def _explainer(self, entry, art, top_k: int = 8) -> tuple[PredictionExplainer, dict]:
        bg, info = self._background(entry, art)
        return PredictionExplainer(art, bg, top_k=top_k, seed=GLOBAL_SEED), info

    def _api_block(
        self,
        entry: ModelEntry,
        bg_info: dict,
        patient_id: str | None,
        source_generator: dict | None = None,
    ) -> dict:
        """``source_generator`` is the generator config of the cohort the observations came
        from, when known (simulation). Synthetic IDs repeat across cohorts, so an ID match
        alone is only a hedged warning; a known cohort decides it."""
        warnings = []
        split = entry.split_record()
        in_train_ids = (
            patient_id is not None
            and split is not None
            and patient_id in set(split["patient_ids"]["train"])
        )
        if in_train_ids and source_generator is None:
            warnings.append(
                f"{patient_id} is also an ID in this model's training split; if these "
                "observations come from the training cohort the explanation is in-sample"
            )
        elif in_train_ids and source_generator == split.get("generator"):
            warnings.append(
                f"{patient_id} is a training patient of this model (same cohort definition): "
                "the explanation is in-sample"
            )
        if entry.provenance.status != "verified":
            warnings.append(
                f"model provenance cannot be verified (status: {entry.provenance.status})"
            )
        return {
            "model_id": entry.model_id,
            "model_version": entry.version,
            "provenance_status": entry.provenance.status,
            "background": bg_info,
            "units_note": UNITS_NOTE,
            "warnings": warnings,
        }

    @staticmethod
    def _run(fn):
        try:
            return fn()
        except FeatureSchemaError as exc:
            raise UnprocessableError(
                f"incompatible feature schema: {exc}", code="incompatible_schema"
            ) from None
        except AdditivityError as exc:
            raise UnprocessableError(
                f"explanation failed its additivity check: {exc}", code="additivity_failed"
            ) from None

    def _history(self, req) -> pd.DataFrame:
        if len(req.observations) > self.settings.max_history_rows:
            raise LimitExceededError(
                f"at most {self.settings.max_history_rows} observations per history"
            )
        df = obs_svc.frame(req.patient_id, req.observations)
        obs_svc.validate(df)
        return df

    # --- local ----------------------------------------------------------------------
    def prediction(self, req) -> dict[str, Any]:
        entry, art = self.models.load(req.model_id)
        df = self._history(req)
        return self.explain_history(entry, art, df, req.patient_id, req.timestamp, req.top_k)

    def explain_history(
        self,
        entry,
        art,
        df,
        patient_id,
        timestamp=None,
        top_k=8,
        *,
        source_generator: dict | None = None,
    ) -> dict:
        explainer, info = self._explainer(entry, art, top_k)
        try:
            resp = self._run(lambda: explainer.explain_observations(df, patient_id, timestamp))
        except ValueError as exc:  # e.g. no observation at or before timestamp
            raise UnprocessableError(str(exc)) from None
        validate_response(resp)
        resp["api"] = self._api_block(entry, info, patient_id, source_generator)
        return resp

    def trajectory(self, req) -> tuple[str, Any]:
        """Returns ("result", dict) or ("job", JobRecord) for model-agnostic explainers."""
        entry, art = self.models.load(req.model_id)
        df = self._history(req)
        explainer, info = self._explainer(entry, art)

        def compute() -> dict[str, Any]:
            r = self._run(
                lambda: explainer.trajectory(
                    df,
                    req.patient_id,
                    until=req.until,
                    cooldown_hours=req.cooldown_hours,
                    n_features=req.n_features,
                )
            )
            r["api"] = self._api_block(entry, info, req.patient_id)
            return r

        if self.method(entry) in AGNOSTIC_METHODS:
            return "job", self.jobs.submit("explain_trajectory", compute)
        return "result", compute()

    # --- global ---------------------------------------------------------------------
    def _global_config(self, entry: ModelEntry) -> dict[str, Any]:
        agnostic = self.method(entry) in AGNOSTIC_METHODS
        return {
            "schema": EXPLANATION_SCHEMA_VERSION,
            "seed": GLOBAL_SEED,
            "rows": self.settings.global_explain_rows_agnostic
            if agnostic
            else self.settings.global_explain_rows,
            "background_rows": self.settings.agnostic_background_rows if agnostic else "all",
            "rows_from": "test split",
        }

    def _cache_key(self, entry: ModelEntry) -> str:
        cfg = json.dumps(self._global_config(entry), sort_keys=True)
        return f"{entry.sha256}-{hashlib.sha256(cfg.encode()).hexdigest()[:16]}"

    def global_(self, model_id: str | None) -> tuple[str, Any]:
        entry, art = self.models.load(model_id)
        split = entry.split_record()
        if split is None or split.get("generator") is None:
            raise UnavailableError(
                "global explanations need held-out rows reconstructed from verified "
                f"provenance; this model's provenance status is {entry.provenance.status}",
                code="provenance_unverifiable",
            )
        key = self._cache_key(entry)
        cached = self._cached(key)
        if cached is not None:
            return "result", cached

        def compute() -> dict[str, Any]:
            return self._compute_global(entry, art, split)

        def store(result: dict[str, Any]) -> None:
            self._store(key, result)

        if self.method(entry) in AGNOSTIC_METHODS:
            # Cached only if the job completes (not when cancelled or timed out).
            return "job", self.jobs.submit("explain_global", compute, key=key, on_success=store)
        try:
            with self._key_lock(key):
                cached = self._cached(key)  # another request may have finished meanwhile
                if cached is not None:
                    return "result", cached
                result = compute()
                store(result)
        finally:
            # Prune the per-key lock: later requests hit the cache first, so the map
            # does not grow with every model refresh.
            with self._lock:
                self._key_locks.pop(key, None)
        return "result", result

    def _key_lock(self, key: str) -> threading.Lock:
        with self._lock:
            return self._key_locks.setdefault(key, threading.Lock())

    def _compute_global(self, entry, art, split) -> dict[str, Any]:
        from sepsis_synth.explain_global import global_explanation
        from sepsis_synth.explain_models import stratified_rows
        from sepsis_synth.features import build_features
        from sepsis_synth.generator import generate_dataset
        from sepsis_synth.persistence import feature_config_from_dict
        from sepsis_synth.provenance import generator_config_from_dict

        cfg = self._global_config(entry)
        ds = generate_dataset(generator_config_from_dict(split["generator"]))
        test_ids = set(split["patient_ids"]["test"])
        obs = ds.observations[ds.observations[PATIENT_ID].isin(test_ids)]
        feats = build_features(obs, feature_config_from_dict(art.feature_config))
        rows = stratified_rows(feats, cfg["rows"], GLOBAL_SEED)
        X = art.validate_features(rows)
        bg, info = self._background(entry, art)
        _, result = self._run(lambda: global_explanation(art, X, bg, seed=GLOBAL_SEED))
        result["data"] = {
            "rows_from": "held-out test split, regenerated from the verified provenance "
            "record (never training rows)",
            "n_rows": len(X),
            "n_patients": int(rows[PATIENT_ID].nunique()),
            "sampling": "stratified by label",
            "config": cfg,
        }
        result["api"] = self._api_block(entry, info, None)
        result["cache_key"] = self._cache_key(entry)
        return json.loads(json.dumps(result, default=_jsonable))

    def _cache_path(self, key: str):
        return self.settings.cache_dir / f"global-{key}.json"

    def _cached(self, key: str) -> dict[str, Any] | None:
        with self._lock:
            if key in self._global_cache:
                return self._global_cache[key]
            try:
                result = json.loads(self._cache_path(key).read_text())
            except (FileNotFoundError, ValueError):
                return None
            self._global_cache[key] = result
            return result

    def _store(self, key: str, result: dict[str, Any]) -> None:
        path = self._cache_path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        # Unique temporary name per write: a shared name let two concurrent writers
        # rename the same file, and the second rename failed with FileNotFoundError.
        tmp = path.with_name(f"{path.name}.{uuid.uuid4().hex}.tmp")
        try:
            tmp.write_text(json.dumps(result))
            # Serialize publication with readers and writers. Windows can refuse concurrent
            # replacements even when each writer prepared a separate temporary file.
            with self._lock:
                tmp.replace(path)
                self._global_cache[key] = result
        finally:
            tmp.unlink(missing_ok=True)


def _jsonable(v):
    from sepsis_synth.evaluation import to_jsonable

    return to_jsonable(v)
