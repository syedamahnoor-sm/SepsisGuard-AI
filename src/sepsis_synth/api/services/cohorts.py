"""Synthetic cohorts and patients.

A cohort is stored as its generator configuration plus a SHA-256 fingerprint of the
generated observations; the data are regenerated deterministically on demand (bounded
in-memory LRU cache) and the fingerprint is re-checked, so SQLite never holds redundant
copies of large tables. Retrospective outcomes (deterioration, onset hour, labels,
injected artifacts) are kept in a separate ``retrospective`` object and are never part of
model inputs or simulation state.
"""

from __future__ import annotations

import hashlib
import secrets
import threading
from collections import OrderedDict
from dataclasses import replace
from typing import Any

import numpy as np
import pandas as pd

from sepsis_synth.api.config import Settings
from sepsis_synth.api.errors import LimitExceededError, NotFoundError, UnavailableError
from sepsis_synth.api.registry import ModelRegistry
from sepsis_synth.api.storage import Storage, now_iso
from sepsis_synth.config import AGE, LABEL, PATIENT_ID, TIMESTAMP, VITAL_COLUMNS
from sepsis_synth.experiment import PHASE3_GENERATOR
from sepsis_synth.generator import SyntheticDataset, generate_dataset
from sepsis_synth.provenance import generator_config_from_dict, generator_config_to_dict

RETRO_NOTE = (
    "Retrospective simulation ground truth. Never a model input and unavailable "
    "in a real setting at prediction time."
)


def fingerprint_observations(obs: pd.DataFrame) -> str:
    hashed = pd.util.hash_pandas_object(obs, index=False).to_numpy()
    return hashlib.sha256(hashed.tobytes()).hexdigest()


def _jsonable(v):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    if isinstance(v, np.generic):
        return v.item()
    return v


class CohortService:
    def __init__(self, settings: Settings, storage: Storage, registry: ModelRegistry) -> None:
        self.settings = settings
        self.storage = storage
        self.registry = registry
        self._cache: OrderedDict[str, SyntheticDataset] = OrderedDict()
        self._lock = threading.Lock()
        self._gen_locks: dict[str, threading.Lock] = {}

    # --- cohorts --------------------------------------------------------------------
    def create(self, req, *, name: str | None = None) -> dict[str, Any]:
        s = self.settings
        if req.n_patients > s.max_cohort_patients:
            raise LimitExceededError(f"n_patients must be <= {s.max_cohort_patients}")
        if req.hours > s.max_cohort_hours:
            raise LimitExceededError(f"hours must be <= {s.max_cohort_hours}")
        cfg = replace(
            PHASE3_GENERATOR,
            n_patients=req.n_patients,
            hours=req.hours,
            seed=req.seed,
            min_hours=min(PHASE3_GENERATOR.min_hours or req.hours, req.hours),
            deterioration_fraction=req.deterioration_fraction,
            missing_rate=req.missing_rate,
            abnormal_rate=req.abnormal_rate,
            pre_onset_signal=req.pre_onset_signal,
            min_onset_hour=min(PHASE3_GENERATOR.min_onset_hour, max(req.hours - 6, 1)),
        )
        return self.create_from_config(cfg, name or req.name)

    def create_from_config(self, cfg, name: str) -> dict[str, Any]:
        try:
            ds = generate_dataset(cfg)
        except ValueError as exc:
            from sepsis_synth.api.errors import UnprocessableError

            raise UnprocessableError(f"invalid cohort configuration: {exc}") from None
        cohort_id = f"coh-{secrets.token_hex(6)}"
        row = {
            "cohort_id": cohort_id,
            "name": name,
            "generator": generator_config_to_dict(cfg),
            "fingerprint": fingerprint_observations(ds.observations),
            "n_patients": int(ds.observations[PATIENT_ID].nunique()),
            "n_observations": len(ds.observations),
            "created_at": now_iso(),
        }
        self.storage.insert_cohort(row)
        self._remember(cohort_id, ds)
        return self._decorate(row)

    def list(self, limit: int, offset: int) -> tuple[list[dict[str, Any]], int]:
        rows, total = self.storage.list_cohorts(limit, offset)
        return [self._decorate(r) for r in rows], total

    def get(self, cohort_id: str) -> dict[str, Any]:
        row = self.storage.get_cohort(cohort_id)
        if row is None:
            raise NotFoundError(f"cohort {cohort_id!r} not found", code="cohort_not_found")
        return self._decorate(row)

    def _decorate(self, row: dict[str, Any]) -> dict[str, Any]:
        """Flag models whose training data came from this exact generator config."""
        overlap = []
        for e in self.registry.entries():
            gen = e.provenance.summary.get("generator") if e.provenance.summary else None
            if gen is not None and gen == row["generator"]:
                overlap.append(e.model_id)
        return {**row, "training_overlap": overlap}

    def dataset(self, cohort_id: str) -> SyntheticDataset:
        with self._lock:
            ds = self._cache.get(cohort_id)
            if ds is not None:
                self._cache.move_to_end(cohort_id)
                return ds
            gen_lock = self._gen_locks.setdefault(cohort_id, threading.Lock())
        row = self.storage.get_cohort(cohort_id)
        if row is None:
            raise NotFoundError(f"cohort {cohort_id!r} not found", code="cohort_not_found")
        with gen_lock:
            with self._lock:
                if cohort_id in self._cache:
                    return self._cache[cohort_id]
            ds = generate_dataset(generator_config_from_dict(row["generator"]))
            if fingerprint_observations(ds.observations) != row["fingerprint"]:
                raise UnavailableError(
                    "cohort could not be reproduced (library or generator change); "
                    "generate a new cohort",
                    code="cohort_not_reproducible",
                )
            self._remember(cohort_id, ds)
        return ds

    def _remember(self, cohort_id: str, ds: SyntheticDataset) -> None:
        with self._lock:
            self._cache[cohort_id] = ds
            self._cache.move_to_end(cohort_id)
            while len(self._cache) > self.settings.max_cohorts_cached:
                self._cache.popitem(last=False)

    # --- patients -------------------------------------------------------------------
    def patients(
        self,
        cohort_id: str,
        limit: int,
        offset: int,
        q: str | None = None,
        min_age: int | None = None,
        max_age: int | None = None,
    ) -> tuple[list[dict], int]:
        """Patient summaries. ``q`` filters by case-insensitive patient-ID substring;
        ``min_age``/``max_age`` are inclusive. Filtering happens before pagination, so
        ``total`` counts matching patients. No outcome-based filter exists on purpose."""
        ds = self.dataset(cohort_id)
        g = ds.observations.groupby(PATIENT_ID, sort=True)
        summary = pd.DataFrame(
            {
                AGE: g[AGE].first(),
                "n_observations": g.size(),
                "first_timestamp": g[TIMESTAMP].min(),
                "last_timestamp": g[TIMESTAMP].max(),
            }
        ).reset_index()
        if q:
            summary = summary[summary[PATIENT_ID].str.contains(q, case=False, regex=False)]
        if min_age is not None:
            summary = summary[summary[AGE] >= min_age]
        if max_age is not None:
            summary = summary[summary[AGE] <= max_age]
        page = summary.iloc[offset : offset + limit]
        items = [
            {
                "patient_id": r[PATIENT_ID],
                "age": int(r[AGE]),
                "n_observations": int(r["n_observations"]),
                "first_timestamp": r["first_timestamp"].isoformat(),
                "last_timestamp": r["last_timestamp"].isoformat(),
            }
            for _, r in page.iterrows()
        ]
        return items, len(summary)

    def _patient_obs(self, ds: SyntheticDataset, patient_id: str) -> pd.DataFrame:
        obs = ds.observations[ds.observations[PATIENT_ID] == patient_id]
        if obs.empty:
            raise NotFoundError(
                f"patient {patient_id!r} not found in cohort", code="patient_not_found"
            )
        return obs.sort_values(TIMESTAMP)

    def patient(self, cohort_id: str, patient_id: str) -> dict[str, Any]:
        ds = self.dataset(cohort_id)
        obs = self._patient_obs(ds, patient_id)
        meta = ds.patients[ds.patients[PATIENT_ID] == patient_id].iloc[0]
        n_art = int((ds.artifacts[PATIENT_ID] == patient_id).sum())
        return {
            "patient_id": patient_id,
            "cohort_id": cohort_id,
            "age": int(obs[AGE].iloc[0]),
            "n_observations": len(obs),
            "first_timestamp": obs[TIMESTAMP].min().isoformat(),
            "last_timestamp": obs[TIMESTAMP].max().isoformat(),
            "missing_fraction": {c: round(float(obs[c].isna().mean()), 4) for c in VITAL_COLUMNS},
            "retrospective": {
                "deteriorates": bool(meta["deteriorates"]),
                "onset_hour": _jsonable(meta["onset_hour"]),
                "confounder_type": _jsonable(meta["confounder_type"]),
                "n_positive_label_rows": int(obs[LABEL].sum()),
                "n_injected_artifacts": n_art,
                "note": RETRO_NOTE,
            },
        }

    def observations(
        self,
        cohort_id: str,
        patient_id: str,
        limit: int,
        offset: int,
        *,
        include_labels: bool = False,
        until=None,
    ) -> tuple[list[dict], int, Any]:
        ds = self.dataset(cohort_id)
        obs = self._patient_obs(ds, patient_id)
        if until is not None:
            obs = obs[obs[TIMESTAMP] <= pd.Timestamp(until)]
        page = obs.iloc[offset : offset + limit]
        items = records(page)
        labels = None
        if include_labels:
            labels = {
                "labels": [
                    {"timestamp": t.isoformat(), "risk_label": int(v)}
                    for t, v in zip(page[TIMESTAMP], page[LABEL], strict=True)
                ],
                "note": RETRO_NOTE,
            }
        return items, len(obs), labels


def records(obs: pd.DataFrame) -> list[dict[str, Any]]:
    """Model-input columns only (no labels), NaN -> null."""
    cols = [TIMESTAMP, AGE, *VITAL_COLUMNS]
    out = []
    for row in obs[cols].itertuples(index=False):
        d = dict(zip(cols, row, strict=True))
        d[TIMESTAMP] = d[TIMESTAMP].isoformat()
        out.append({k: (v if k == TIMESTAMP else _jsonable(float(v))) for k, v in d.items()})
    return out
