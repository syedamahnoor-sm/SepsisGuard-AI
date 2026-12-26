"""Bedside-monitoring simulation over a stored synthetic cohort.

Temporal safety: a session has a simulated clock ``sim_time``. Every computation slices the
cohort to observations with ``timestamp <= sim_time`` **before** features are built, so no
prediction, alert, observation or summary can depend on a future reading. Retrospective
outcomes are never part of a session.

There is no background loop. While a session is ``running`` the clock advances lazily on
``sync`` and on control/step/speed requests: elapsed wall time x ``speed`` (simulated hours
per second), capped at ``max_steps_per_request`` steps per call (the rest is applied on later
calls). Reads (state, patient views, dashboard) never advance the clock or record alerts;
they report the pending steps instead (Phase 8.8).
Each session has its own lock and its own rows in SQLite; sessions share nothing mutable.
"""

from __future__ import annotations

import math
import secrets
import threading
import time
from collections import OrderedDict
from typing import Any

import pandas as pd

from sepsis_synth.api.config import Settings
from sepsis_synth.api.errors import (
    ConflictError,
    LimitExceededError,
    NotFoundError,
    TooManyRequestsError,
    UnprocessableError,
)
from sepsis_synth.api.services.cohorts import CohortService, records
from sepsis_synth.api.services.prediction import DISCLAIMER, ModelResolver, model_ref
from sepsis_synth.api.storage import Storage, now_iso
from sepsis_synth.config import PATIENT_ID, TIMESTAMP
from sepsis_synth.early_warning import AlertPolicy, generate_alerts

NOTES = [
    "Only observations at or before current_time are used or returned.",
    "Alerts are model risk alerts from synthetic data: not diagnoses, no notifications are "
    "sent and no treatment is suggested.",
    "Reads never advance the clock. While a session runs, POST /simulations/{id}/sync applies "
    "the elapsed wall-clock steps (clock.pending_steps) and records any alerts they produce.",
]


def _due_steps(elapsed_seconds: float, s: dict[str, Any]) -> int:
    """Whole steps elapsed. The epsilon absorbs float error in the advanced anchor (e.g.
    2.333...s x 3 h/s = 6.9999...), which would otherwise delay a step to the next call."""
    return math.floor(elapsed_seconds * s["speed"] / s["step_hours"] + 1e-9)


def _ts(value: str | None) -> pd.Timestamp | None:
    return None if value is None else pd.Timestamp(value)


def _iso(ts: pd.Timestamp) -> str:
    return ts.isoformat()


class SimulationService:
    def __init__(
        self, settings: Settings, storage: Storage, cohorts: CohortService, models: ModelResolver
    ) -> None:
        self.settings = settings
        self.storage = storage
        self.cohorts = cohorts
        self.models = models
        self._locks: dict[str, threading.Lock] = {}
        self._locks_guard = threading.Lock()
        self._cache: OrderedDict[tuple, pd.DataFrame] = OrderedDict()
        self._cache_lock = threading.Lock()

    def pause_all(self) -> int:
        """Pause running sessions (called at start-up: no clock runs while the server is
        down, and nothing advances in the background)."""
        with self.storage.transaction() as c:
            cur = c.execute(
                "UPDATE sessions SET status = 'paused', clock_anchor = NULL "
                "WHERE status = 'running'"
            )
        return cur.rowcount

    def _lock(self, session_id: str) -> threading.Lock:
        with self._locks_guard:
            return self._locks.setdefault(session_id, threading.Lock())

    def _load(self, session_id: str) -> dict[str, Any]:
        s = self.storage.get_session(session_id)
        if s is None:
            raise NotFoundError(f"simulation {session_id!r} not found", code="simulation_not_found")
        return s

    # --- lifecycle ------------------------------------------------------------------
    def create(self, req) -> dict[str, Any]:
        if self.storage.count_sessions() >= self.settings.max_sessions:
            raise TooManyRequestsError(
                f"at most {self.settings.max_sessions} simulations; delete one first"
            )
        self.cohorts.get(req.cohort_id)
        ds = self.cohorts.dataset(req.cohort_id)
        entry, art = self.models.load(req.model_id)
        all_ids = sorted(ds.observations[PATIENT_ID].unique())
        cap = self.settings.max_session_patients
        if req.patient_ids is not None:
            if len(req.patient_ids) > cap:
                raise LimitExceededError(f"at most {cap} patients per simulation")
            unknown = sorted(set(req.patient_ids) - set(all_ids))
            if unknown:
                raise UnprocessableError(
                    f"patients not in cohort: {unknown[:5]}", code="patient_not_found"
                )
            pids = list(req.patient_ids)
        else:
            n = req.n_patients or min(cap, 10)
            if n > cap:
                raise LimitExceededError(f"at most {cap} patients per simulation")
            pids = all_ids[:n]
        obs = ds.observations[ds.observations[PATIENT_ID].isin(pids)]
        start, end = obs[TIMESTAMP].min(), obs[TIMESTAMP].max()
        step = pd.Timedelta(hours=req.step_hours)
        sid = f"sim-{secrets.token_hex(8)}"
        now = now_iso()
        inserted = self.storage.insert_session(
            {
                "session_id": sid,
                "cohort_id": req.cohort_id,
                "model_id": entry.model_id,
                "patient_ids": pids,
                "status": "paused",
                "start_time": _iso(start),
                "end_time": _iso(end),
                "sim_time": _iso(start - step),
                "step_hours": float(req.step_hours),
                "speed": float(req.speed),
                "threshold": float(req.threshold if req.threshold is not None else art.threshold),
                "cooldown_hours": float(req.cooldown_hours),
                "clock_anchor": None,
                "created_at": now,
                "updated_at": now,
            },
            max_sessions=self.settings.max_sessions,
        )
        if not inserted:  # concurrent creates: the limit is enforced atomically
            raise TooManyRequestsError(
                f"at most {self.settings.max_sessions} simulations; delete one first"
            )
        return self.state(sid)

    def list(self, limit: int, offset: int):
        rows, total = self.storage.list_sessions(limit, offset)
        return [
            {
                k: r[k]
                for k in (
                    "session_id",
                    "cohort_id",
                    "model_id",
                    "status",
                    "created_at",
                    "updated_at",
                )
            }
            | {"n_patients": len(r["patient_ids"])}
            for r in rows
        ], total

    def delete(self, session_id: str) -> None:
        with self._lock(session_id):
            if not self.storage.delete_session(session_id):
                raise NotFoundError(
                    f"simulation {session_id!r} not found", code="simulation_not_found"
                )
        with self._locks_guard:
            self._locks.pop(session_id, None)

    def control(self, session_id: str, action: str) -> dict[str, Any]:
        with self._lock(session_id):
            s = self._tick(self._load(session_id))
            if action in ("start", "resume"):
                if s["status"] == "completed":
                    raise ConflictError("simulation has completed; reset it first")
                if s["status"] != "running":
                    self.storage.update_session(
                        session_id, status="running", clock_anchor=time.time()
                    )
            elif action == "pause":
                if s["status"] == "running":
                    self.storage.update_session(session_id, status="paused", clock_anchor=None)
            elif action == "reset":
                step = pd.Timedelta(hours=s["step_hours"])
                with self.storage.transaction() as c:
                    self.storage.delete_session_alerts(c, session_id)
                    self.storage.update_session(
                        session_id,
                        conn=c,
                        status="paused",
                        clock_anchor=None,
                        sim_time=_iso(pd.Timestamp(s["start_time"]) - step),
                    )
            else:  # pragma: no cover - router restricts actions
                raise UnprocessableError(f"unknown action {action!r}")
        return self.state(session_id)

    def set_speed(self, session_id: str, speed: float) -> dict[str, Any]:
        with self._lock(session_id):
            s = self._tick(self._load(session_id))
            anchor = time.time() if s["status"] == "running" else None
            self.storage.update_session(session_id, speed=float(speed), clock_anchor=anchor)
        return self.state(session_id)

    def step(self, session_id: str, steps: int) -> dict[str, Any]:
        if steps > self.settings.max_steps_per_request:
            raise LimitExceededError(
                f"at most {self.settings.max_steps_per_request} steps per request"
            )
        with self._lock(session_id):
            s = self._tick(self._load(session_id))
            if s["status"] == "completed":
                raise ConflictError("simulation has completed; reset it first")
            self._move(s, steps)
        return self.state(session_id)

    # --- clock ----------------------------------------------------------------------
    def sync(self, session_id: str) -> dict[str, Any]:
        """Apply elapsed wall-clock steps of a running session (the only catch-up on reads).

        Reads (state, patient views, dashboard) are side-effect-free; clients that poll a
        running session call this instead. Catch-up is the same bounded, anchor-based
        arithmetic as before, so repeated or concurrent calls cannot duplicate steps or
        alerts (the per-session lock serialises them and each step's alerts are recorded
        for its own (old, new] window only).
        """
        with self._lock(session_id):
            self._tick(self._load(session_id))
        return self.state(session_id)

    def _pending_steps(self, s: dict[str, Any]) -> int:
        """Read-only: elapsed wall-clock steps not yet applied (before the per-sync cap)."""
        if s["status"] != "running" or s["clock_anchor"] is None:
            return 0
        elapsed = time.time() - float(s["clock_anchor"])
        if elapsed <= 0:
            return 0
        due = _due_steps(elapsed, s)
        end, now = pd.Timestamp(s["end_time"]), pd.Timestamp(s["sim_time"])
        remaining = max(0, math.ceil((end - now) / pd.Timedelta(hours=s["step_hours"])))
        return int(min(due, remaining))

    def _tick(self, s: dict[str, Any]) -> dict[str, Any]:
        """Apply wall-clock progress for a running session (bounded per call)."""
        if s["status"] != "running" or s["clock_anchor"] is None:
            return s
        now = time.time()
        anchor = float(s["clock_anchor"])
        if now < anchor:  # wall clock moved backwards: restart the clock
            self.storage.update_session(s["session_id"], clock_anchor=now)
            return self._load(s["session_id"])
        due = _due_steps(now - anchor, s)
        steps = min(due, self.settings.max_steps_per_request)
        if steps > 0:
            new_anchor = anchor + steps * s["step_hours"] / s["speed"]
            self._move(s, steps, anchor=new_anchor)
        return self._load(s["session_id"])

    def _move(self, s: dict[str, Any], steps: int, anchor: float | None = None) -> None:
        sid = s["session_id"]
        old = pd.Timestamp(s["sim_time"])
        end = pd.Timestamp(s["end_time"])
        new = min(old + pd.Timedelta(hours=s["step_hours"] * steps), end)
        entry, art = self.models.registry.artifact(s["model_id"])
        preds = self._predictions(s, new)
        new_alerts = []
        if not preds.empty:
            alerts = generate_alerts(
                preds[[PATIENT_ID, TIMESTAMP, "probability"]],
                AlertPolicy(s["threshold"], s["cooldown_hours"]),
            )
            fired = alerts[alerts["alert"] & (alerts[TIMESTAMP] > old) & (alerts[TIMESTAMP] <= new)]
            cats = art.risk_category(fired["probability"].to_numpy())
            for (_, r), cat in zip(fired.iterrows(), cats, strict=True):
                new_alerts.append(
                    {
                        "session_id": sid,
                        "patient_id": r[PATIENT_ID],
                        "model_id": entry.model_id,
                        "model_version": entry.version,
                        "observation_time": _iso(r[TIMESTAMP]),
                        "probability": float(r["probability"]),
                        "threshold": s["threshold"],
                        "risk_category": str(cat),
                    }
                )
        fields: dict[str, Any] = {"sim_time": _iso(new)}
        if new >= end:
            fields.update(status="completed", clock_anchor=None)
        elif anchor is not None:
            fields["clock_anchor"] = anchor
        with self.storage.transaction() as c:
            self.storage.insert_alerts(c, new_alerts)
            self.storage.update_session(sid, conn=c, **fields)

    # --- data views (all bounded by sim_time) ------------------------------------------
    def _revealed(self, s: dict[str, Any], until: pd.Timestamp) -> pd.DataFrame:
        ds = self.cohorts.dataset(s["cohort_id"])
        obs = ds.observations
        obs = obs[obs[PATIENT_ID].isin(s["patient_ids"]) & (obs[TIMESTAMP] <= until)]
        return obs.drop(columns=[c for c in obs.columns if c not in records_columns()])

    def _predictions(self, s: dict[str, Any], until: pd.Timestamp) -> pd.DataFrame:
        entry, art = self.models.registry.artifact(s["model_id"])
        key = (s["session_id"], s["cohort_id"], entry.sha256, _iso(until))
        with self._cache_lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key]
        revealed = self._revealed(s, until)
        if revealed.empty:
            preds = pd.DataFrame(
                columns=[PATIENT_ID, TIMESTAMP, "probability", "risk_category", "alert"]
            )
        else:
            preds = art.predict_observations(revealed)
        with self._cache_lock:
            self._cache[key] = preds
            while len(self._cache) > 64:
                self._cache.popitem(last=False)
        return preds

    def state(self, session_id: str) -> dict[str, Any]:
        # Side-effect-free: the persisted clock only (see sync()). The session row and its
        # alerts are read under the session lock, so a concurrent sync cannot pair an old
        # clock with alerts recorded after it.
        with self._lock(session_id):
            s = self._load(session_id)
            alerts, _ = self.storage.list_alerts(session_id=session_id, limit=10_000)
            alert_counts = self.storage.alert_counts(session_id)
        entry, art = self.models.registry.artifact(s["model_id"])
        now = pd.Timestamp(s["sim_time"])
        start, end = pd.Timestamp(s["start_time"]), pd.Timestamp(s["end_time"])
        revealed = self._revealed(s, now)
        preds = self._predictions(s, now)
        patients = []
        for pid in s["patient_ids"]:
            o = revealed[revealed[PATIENT_ID] == pid].sort_values(TIMESTAMP)
            p = preds[preds[PATIENT_ID] == pid].sort_values(TIMESTAMP) if not preds.empty else preds
            mine = [a for a in alerts if a["patient_id"] == pid]
            latest = None
            if len(p):
                r = p.iloc[-1]
                latest = {
                    "timestamp": _iso(r[TIMESTAMP]),
                    "probability": float(r["probability"]),
                    "risk_category": str(r["risk_category"]),
                    "above_threshold": bool(r["probability"] >= s["threshold"]),
                }
            ended = len(o) > 0 and o[TIMESTAMP].iloc[-1] < now
            patients.append(
                {
                    "patient_id": pid,
                    "status": "not_started" if o.empty else ("record_ended" if ended else "active"),
                    "n_revealed_observations": len(o),
                    "latest_observation": records(o.iloc[[-1]])[0] if len(o) else None,
                    "latest_prediction": latest,
                    "n_alerts": len(mine),
                    "n_unacknowledged_alerts": sum(a["acknowledged_at"] is None for a in mine),
                    "last_alert_time": mine[0]["observation_time"] if mine else None,
                }
            )
        pending = self._pending_steps(s)
        current = now if now >= start else None
        span = (end - start).total_seconds()
        progress = (
            0.0
            if current is None
            else (1.0 if span == 0 else min(1.0, (now - start).total_seconds() / span))
        )
        return {
            "session_id": session_id,
            "cohort_id": s["cohort_id"],
            "model": model_ref(entry, art),
            "status": s["status"],
            "start_time": s["start_time"],
            "end_time": s["end_time"],
            "current_time": None if current is None else _iso(current),
            "step_hours": int(s["step_hours"]),
            "speed": s["speed"],
            "alert_policy": {"threshold": s["threshold"], "cooldown_hours": s["cooldown_hours"]},
            "patients": patients,
            "alerts": alert_counts,
            "progress": round(progress, 4),
            "clock": {"pending_steps": pending, "sync_required": pending > 0},
            "notes": NOTES,
            "disclaimer": DISCLAIMER,
        }

    def patient_observations(self, session_id: str, patient_id: str, limit: int, offset: int):
        s, now = self._checked(session_id, patient_id)
        o = self._revealed(s, now)
        o = o[o[PATIENT_ID] == patient_id].sort_values(TIMESTAMP)
        return records(o.iloc[offset : offset + limit]), len(o), _iso(now)

    def patient_risk(self, session_id: str, patient_id: str) -> dict[str, Any]:
        s, now = self._checked(session_id, patient_id)
        p = self._predictions(s, now)
        p = p[p[PATIENT_ID] == patient_id].sort_values(TIMESTAMP) if not p.empty else p
        alerts, _ = self.storage.list_alerts(
            session_id=session_id, patient_id=patient_id, limit=10_000
        )
        return {
            "session_id": session_id,
            "patient_id": patient_id,
            "current_time": _iso(now),
            "threshold": s["threshold"],
            "points": [
                {
                    "timestamp": _iso(r[TIMESTAMP]),
                    "probability": float(r["probability"]),
                    "risk_category": str(r["risk_category"]),
                    "above_threshold": bool(r["probability"] >= s["threshold"]),
                }
                for _, r in p.iterrows()
            ],
            "alert_times": sorted(a["observation_time"] for a in alerts),
            "disclaimer": DISCLAIMER,
        }

    def revealed_history(self, session_id: str, patient_id: str) -> tuple[dict, pd.DataFrame]:
        s, now = self._checked(session_id, patient_id)
        o = self._revealed(s, now)
        o = o[o[PATIENT_ID] == patient_id].sort_values(TIMESTAMP)
        if o.empty:
            raise ConflictError("no observations revealed for this patient yet; step first")
        return s, o

    def _checked(self, session_id: str, patient_id: str):
        # Side-effect-free: patient views use the persisted clock (see sync()).
        with self._lock(session_id):
            s = self._load(session_id)
        if patient_id not in s["patient_ids"]:
            raise NotFoundError(
                f"patient {patient_id!r} is not in this simulation", code="patient_not_found"
            )
        return s, pd.Timestamp(s["sim_time"])


def records_columns() -> set[str]:
    from sepsis_synth.config import AGE, VITAL_COLUMNS

    return {PATIENT_ID, TIMESTAMP, AGE, *VITAL_COLUMNS}
