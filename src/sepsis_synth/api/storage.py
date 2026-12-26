"""SQLite persistence (Python's built-in ``sqlite3``).

Stores small application state only: cohort definitions (generator configuration plus a
data fingerprint - observations are regenerated deterministically rather than copied),
simulation sessions, alerts with acknowledgements, and user preferences. Models and
reports remain file-based. All statements are parameterised; every write runs inside a
transaction; one connection per operation guarded by a process-wide lock keeps the
threaded FastAPI workers safe.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1
SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS cohorts (
    cohort_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    generator_json TEXT NOT NULL,
    fingerprint TEXT NOT NULL,
    n_patients INTEGER NOT NULL,
    n_observations INTEGER NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS sessions (
    session_id TEXT PRIMARY KEY,
    cohort_id TEXT NOT NULL REFERENCES cohorts(cohort_id),
    model_id TEXT NOT NULL,
    patient_ids_json TEXT NOT NULL,
    status TEXT NOT NULL,
    start_time TEXT NOT NULL,
    end_time TEXT NOT NULL,
    sim_time TEXT NOT NULL,
    step_hours REAL NOT NULL,
    speed REAL NOT NULL,
    threshold REAL NOT NULL,
    cooldown_hours REAL NOT NULL,
    clock_anchor REAL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS alerts (
    alert_id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
    patient_id TEXT NOT NULL,
    model_id TEXT NOT NULL,
    model_version TEXT NOT NULL,
    observation_time TEXT NOT NULL,
    probability REAL NOT NULL,
    threshold REAL NOT NULL,
    risk_category TEXT NOT NULL,
    created_at TEXT NOT NULL,
    acknowledged_at TEXT,
    acknowledged_note TEXT,
    UNIQUE (session_id, patient_id, observation_time)
);
CREATE INDEX IF NOT EXISTS alerts_by_session ON alerts(session_id, patient_id);
CREATE TABLE IF NOT EXISTS preferences (key TEXT PRIMARY KEY, value_json TEXT NOT NULL);
"""


def now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class Storage:
    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.RLock()

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            conn = sqlite3.connect(self.path, timeout=10, isolation_level=None)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys = ON")
            try:
                yield conn
            finally:
                conn.close()

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        with self.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                yield conn
            except BaseException:
                conn.execute("ROLLBACK")
                raise
            conn.execute("COMMIT")

    def init(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as conn:
            conn.executescript(SCHEMA)
            row = conn.execute("SELECT value FROM meta WHERE key = 'schema_version'").fetchone()
            if row is None:
                conn.execute(
                    "INSERT INTO meta(key, value) VALUES ('schema_version', ?)",
                    (str(SCHEMA_VERSION),),
                )
            elif int(row["value"]) != SCHEMA_VERSION:
                raise RuntimeError("unsupported database schema version")
            conn.execute("PRAGMA journal_mode = WAL")

    def ping(self) -> bool:
        try:
            with self.connect() as conn:
                conn.execute("SELECT 1 FROM meta LIMIT 1").fetchone()
            return True
        except sqlite3.Error:
            return False

    # --- cohorts --------------------------------------------------------------------
    def insert_cohort(self, row: dict[str, Any]) -> None:
        with self.transaction() as c:
            c.execute(
                "INSERT INTO cohorts(cohort_id, name, generator_json, fingerprint, n_patients,"
                " n_observations, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    row["cohort_id"],
                    row["name"],
                    json.dumps(row["generator"]),
                    row["fingerprint"],
                    row["n_patients"],
                    row["n_observations"],
                    row.get("created_at") or now_iso(),
                ),
            )

    def get_cohort(self, cohort_id: str) -> dict[str, Any] | None:
        with self.connect() as c:
            r = c.execute("SELECT * FROM cohorts WHERE cohort_id = ?", (cohort_id,)).fetchone()
        return _cohort(r) if r else None

    def list_cohorts(self, limit: int, offset: int) -> tuple[list[dict[str, Any]], int]:
        with self.connect() as c:
            total = c.execute("SELECT COUNT(*) FROM cohorts").fetchone()[0]
            rows = c.execute(
                "SELECT * FROM cohorts ORDER BY created_at, cohort_id LIMIT ? OFFSET ?",
                (limit, offset),
            ).fetchall()
        return [_cohort(r) for r in rows], total

    # --- sessions -------------------------------------------------------------------
    def insert_session(self, row: dict[str, Any], max_sessions: int | None = None) -> bool:
        """Insert a session; with ``max_sessions`` the count check and the insert run in
        one ``BEGIN IMMEDIATE`` transaction (no check-then-insert race). Returns False if
        the limit is reached."""
        cols = [
            "session_id",
            "cohort_id",
            "model_id",
            "patient_ids_json",
            "status",
            "start_time",
            "end_time",
            "sim_time",
            "step_hours",
            "speed",
            "threshold",
            "cooldown_hours",
            "clock_anchor",
            "created_at",
            "updated_at",
        ]
        values = {**row, "patient_ids_json": json.dumps(row["patient_ids"])}
        with self.transaction() as c:
            count = c.execute("SELECT COUNT(*) FROM sessions").fetchone()[0]
            if max_sessions is not None and count >= max_sessions:
                return False
            # Column names are the fixed list above; values are bound parameters.
            c.execute(
                f"INSERT INTO sessions({', '.join(cols)}) VALUES ({', '.join('?' for _ in cols)})",
                [values[k] for k in cols],
            )
        return True

    _SESSION_UPDATABLE = frozenset({"status", "sim_time", "speed", "clock_anchor", "updated_at"})

    def update_session(
        self, session_id: str, conn: sqlite3.Connection | None = None, **fields: Any
    ) -> None:
        bad = set(fields) - self._SESSION_UPDATABLE
        if bad:
            raise ValueError(f"cannot update {sorted(bad)}")
        fields["updated_at"] = now_iso()
        assignments = ", ".join(f"{k} = ?" for k in fields)  # keys are whitelisted above
        sql = f"UPDATE sessions SET {assignments} WHERE session_id = ?"
        if conn is not None:
            conn.execute(sql, [*fields.values(), session_id])
        else:
            with self.transaction() as c:
                c.execute(sql, [*fields.values(), session_id])

    def get_session(self, session_id: str) -> dict[str, Any] | None:
        with self.connect() as c:
            r = c.execute("SELECT * FROM sessions WHERE session_id = ?", (session_id,)).fetchone()
        return _session(r) if r else None

    def list_sessions(self, limit: int, offset: int) -> tuple[list[dict[str, Any]], int]:
        with self.connect() as c:
            total = c.execute("SELECT COUNT(*) FROM sessions").fetchone()[0]
            rows = c.execute(
                "SELECT * FROM sessions ORDER BY updated_at DESC, session_id LIMIT ? OFFSET ?",
                (limit, offset),
            ).fetchall()
        return [_session(r) for r in rows], total

    def count_sessions(self) -> int:
        with self.connect() as c:
            return c.execute("SELECT COUNT(*) FROM sessions").fetchone()[0]

    def delete_session(self, session_id: str) -> bool:
        with self.transaction() as c:
            c.execute("DELETE FROM alerts WHERE session_id = ?", (session_id,))
            cur = c.execute("DELETE FROM sessions WHERE session_id = ?", (session_id,))
        return cur.rowcount > 0

    # --- alerts ---------------------------------------------------------------------
    def insert_alerts(self, conn: sqlite3.Connection, alerts: list[dict[str, Any]]) -> int:
        n = 0
        for a in alerts:
            cur = conn.execute(
                "INSERT OR IGNORE INTO alerts(session_id, patient_id, model_id, model_version,"
                " observation_time, probability, threshold, risk_category, created_at)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    a["session_id"],
                    a["patient_id"],
                    a["model_id"],
                    a["model_version"],
                    a["observation_time"],
                    a["probability"],
                    a["threshold"],
                    a["risk_category"],
                    now_iso(),
                ),
            )
            n += cur.rowcount
        return n

    def delete_session_alerts(self, conn: sqlite3.Connection, session_id: str) -> None:
        conn.execute("DELETE FROM alerts WHERE session_id = ?", (session_id,))

    def list_alerts(
        self,
        *,
        session_id: str | None = None,
        patient_id: str | None = None,
        risk_category: str | None = None,
        acknowledged: bool | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> tuple[list[dict[str, Any]], int]:
        where, params = [], []
        for col, val in (
            ("session_id", session_id),
            ("patient_id", patient_id),
            ("risk_category", risk_category),
        ):
            if val is not None:
                where.append(f"{col} = ?")
                params.append(val)
        if acknowledged is not None:
            where.append(
                "acknowledged_at IS NOT NULL" if acknowledged else "acknowledged_at IS NULL"
            )
        clause = f"WHERE {' AND '.join(where)}" if where else ""
        with self.connect() as c:
            total = c.execute(f"SELECT COUNT(*) FROM alerts {clause}", params).fetchone()[0]
            rows = c.execute(
                f"SELECT * FROM alerts {clause} ORDER BY observation_time DESC, alert_id DESC "
                "LIMIT ? OFFSET ?",
                [*params, limit, offset],
            ).fetchall()
        return [dict(r) for r in rows], total

    def get_alert(self, alert_id: int) -> dict[str, Any] | None:
        with self.connect() as c:
            r = c.execute("SELECT * FROM alerts WHERE alert_id = ?", (alert_id,)).fetchone()
        return dict(r) if r else None

    def acknowledge_alert(self, alert_id: int, note: str | None) -> dict[str, Any] | None:
        with self.transaction() as c:
            r = c.execute(
                "SELECT acknowledged_at FROM alerts WHERE alert_id = ?", (alert_id,)
            ).fetchone()
            if r is None:
                return None
            if r["acknowledged_at"] is None:
                c.execute(
                    "UPDATE alerts SET acknowledged_at = ?, acknowledged_note = ? "
                    "WHERE alert_id = ?",
                    (now_iso(), note, alert_id),
                )
        return self.get_alert(alert_id)

    def alert_counts(self, session_id: str | None = None) -> dict[str, Any]:
        clause, params = ("WHERE session_id = ?", [session_id]) if session_id else ("", [])
        with self.connect() as c:
            rows = c.execute(
                "SELECT risk_category, acknowledged_at IS NOT NULL AS ack, COUNT(*) AS n "
                f"FROM alerts {clause} GROUP BY risk_category, ack",
                params,
            ).fetchall()
        by_cat: dict[str, int] = {}
        total = unack = 0
        for r in rows:
            by_cat[r["risk_category"]] = by_cat.get(r["risk_category"], 0) + r["n"]
            total += r["n"]
            if not r["ack"]:
                unack += r["n"]
        return {"total": total, "unacknowledged": unack, "by_risk_category": by_cat}

    # --- preferences ----------------------------------------------------------------
    def get_preferences(self) -> dict[str, Any]:
        with self.connect() as c:
            rows = c.execute("SELECT key, value_json FROM preferences").fetchall()
        return {r["key"]: json.loads(r["value_json"]) for r in rows}

    def set_preferences(self, values: dict[str, Any]) -> dict[str, Any]:
        with self.transaction() as c:
            for k, v in values.items():
                if v is None:
                    c.execute("DELETE FROM preferences WHERE key = ?", (k,))
                else:
                    c.execute(
                        "INSERT INTO preferences(key, value_json) VALUES (?, ?) "
                        "ON CONFLICT(key) DO UPDATE SET value_json = excluded.value_json",
                        (k, json.dumps(v)),
                    )
        return self.get_preferences()


def _cohort(r: sqlite3.Row) -> dict[str, Any]:
    d = dict(r)
    d["generator"] = json.loads(d.pop("generator_json"))
    return d


def _session(r: sqlite3.Row) -> dict[str, Any]:
    d = dict(r)
    d["patient_ids"] = json.loads(d.pop("patient_ids_json"))
    return d
