"""Bounded, in-memory background jobs for expensive explanations (KNN/SVM SHAP).

* **Non-durable**: jobs live in process memory; a restart loses them (documented).
* **Bounded**: ``job_workers`` threads; at most ``job_queue_size`` jobs holding a slot,
  further submissions get HTTP 429. A job holds its slot while pending, running, *or
  still executing after it was marked failed/cancelled*: the slot is released only when
  the computation actually returns.
* **Time limit**: a job still running after ``job_timeout_seconds`` is marked ``failed``
  and its eventual result is discarded. Python threads cannot be killed, so the
  computation itself finishes in the background (``still_executing: true``). A repeat of
  the same request (same key) is refused with 429 until then, so retries after timeouts
  cannot pile up executions.
* **Cancellation**: pending jobs are cancelled immediately; a running job is marked
  ``cancelled`` and its result discarded.
* **Expiry**: finished jobs are removed ``job_ttl_seconds`` after completion.
* **Shutdown**: active jobs are marked cancelled (results discarded); workers are daemon
  threads and are not waited for, so the process exits promptly.
* **Side effects** (cache writes) happen only through ``on_success`` for completed jobs.
"""

from __future__ import annotations

import logging
import queue
import secrets
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from sepsis_synth.api.errors import ApiError, NotFoundError, TooManyRequestsError

log = logging.getLogger("sepsis_synth.api")
ACTIVE = ("pending", "running")


def _iso(t: float | None) -> str | None:
    return None if t is None else datetime.fromtimestamp(t, UTC).isoformat(timespec="seconds")


@dataclass
class JobRecord:
    job_id: str
    kind: str
    key: str | None
    status: str = "pending"
    created: float = field(default_factory=time.time)
    started: float | None = None
    finished: float | None = None
    error: str | None = None
    result: Any = None
    fn: Callable[[], Any] | None = None
    on_success: Callable[[Any], None] | None = None
    #: True while the worker thread is inside ``fn``; stays True after a timeout or
    #: cancellation until the computation really returns.
    executing: bool = False

    @property
    def holds_slot(self) -> bool:
        """Counts against the queue bound: pending, running, or still executing after
        being marked failed/cancelled (threads cannot be interrupted)."""
        return self.status in ACTIVE or self.executing

    def view(self, ttl: float, include_result: bool = True) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "kind": self.kind,
            "status": self.status,
            "progress": 1.0
            if self.status == "completed"
            else (0.0 if self.status == "pending" else None),
            "created_at": _iso(self.created),
            "started_at": _iso(self.started),
            "finished_at": _iso(self.finished),
            "expires_at": _iso(self.finished + ttl) if self.finished else None,
            "error": self.error,
            "result": self.result if include_result and self.status == "completed" else None,
            "still_executing": self.executing and self.status not in ACTIVE,
        }


class JobManager:
    def __init__(self, workers: int, queue_size: int, timeout: float, ttl: float) -> None:
        self.queue_size = queue_size
        self.timeout = timeout
        self.ttl = ttl
        self._queue: queue.Queue[JobRecord | None] = queue.Queue()
        self._jobs: dict[str, JobRecord] = {}
        self._lock = threading.Lock()
        self._closed = False
        # Daemon workers: interpreter exit never waits for a running SHAP computation
        # (a ThreadPoolExecutor's workers are joined at exit).
        self._workers = [
            threading.Thread(target=self._worker, name=f"api-job-{i}", daemon=True)
            for i in range(workers)
        ]
        for t in self._workers:
            t.start()

    def _worker(self) -> None:
        while True:
            job = self._queue.get()
            if job is None:
                return
            self._run(job)

    def _expire(self) -> None:
        now = time.time()
        for j in list(self._jobs.values()):
            if j.status == "running" and j.started and now - j.started > self.timeout:
                j.status, j.finished = "failed", now
                j.error = f"time limit of {self.timeout:.0f} s exceeded"
            # A record is kept while its computation still runs, so it stays counted.
            if j.finished and now - j.finished > self.ttl and not j.executing:
                del self._jobs[j.job_id]

    def submit(
        self,
        kind: str,
        fn: Callable[[], Any],
        key: str | None = None,
        on_success: Callable[[Any], None] | None = None,
    ) -> JobRecord:
        """Run ``fn`` on a worker. Identical ``key`` reuses an active or completed job.
        ``on_success(result)`` runs only if the job ends ``completed`` (never for a
        cancelled, timed-out or failed job), e.g. to populate a cache."""
        with self._lock:
            if self._closed:
                raise TooManyRequestsError("server is shutting down")
            self._expire()
            if key is not None:
                for j in self._jobs.values():
                    if j.key == key and j.status in (*ACTIVE, "completed"):
                        return j
                    if j.key == key and j.executing:
                        # A timed-out/cancelled run of the same request is still
                        # computing: do not queue a duplicate behind it.
                        raise TooManyRequestsError(
                            "a previous run of this request is still executing; retry later"
                        )
            active = sum(j.holds_slot for j in self._jobs.values())
            if active >= self.queue_size:
                raise TooManyRequestsError(
                    f"job queue is full ({self.queue_size} active or still-executing jobs); "
                    "retry later"
                )
            job = JobRecord(f"job-{secrets.token_hex(8)}", kind, key, fn=fn, on_success=on_success)
            self._jobs[job.job_id] = job
            self._queue.put(job)
            return job

    def _run(self, job: JobRecord) -> None:
        with self._lock:
            if job.status != "pending":
                return
            job.status, job.started, job.executing = "running", time.time(), True
        try:
            result, error = job.fn(), None
        except ApiError as exc:
            result, error = None, exc.message
        except Exception as exc:  # logged server-side; client sees a generic message
            log.error(
                "job failed", exc_info=exc, extra={"event": "job_failed", "job_id": job.job_id}
            )
            result, error = None, f"job failed ({type(exc).__name__})"
        completed = False
        with self._lock:
            job.fn, job.executing = None, False  # the slot is released only now
            if job.status != "running":  # cancelled or timed out meanwhile: discard
                return
            job.finished = time.time()
            if error is None and job.finished - job.started > self.timeout:
                job.status, job.error = "failed", f"time limit of {self.timeout:.0f} s exceeded"
            elif error is None:
                job.status, job.result = "completed", result
                completed = True
            else:
                job.status, job.error = "failed", error
        if completed and job.on_success is not None:
            try:
                job.on_success(result)
            except Exception as exc:  # a cache write failure must not fail the job
                log.error(
                    "job result callback failed",
                    exc_info=exc,
                    extra={"event": "job_callback_failed", "job_id": job.job_id},
                )

    def get(self, job_id: str) -> JobRecord:
        with self._lock:
            self._expire()
            job = self._jobs.get(job_id)
        if job is None:
            raise NotFoundError(
                f"job {job_id!r} not found (unknown or expired)", code="job_not_found"
            )
        return job

    def cancel(self, job_id: str) -> JobRecord:
        job = self.get(job_id)
        with self._lock:
            if job.status in ACTIVE:  # a pending job is skipped by the worker
                job.status, job.finished = "cancelled", time.time()
        return job

    def list(self) -> list[JobRecord]:
        with self._lock:
            self._expire()
            return sorted(self._jobs.values(), key=lambda j: j.created, reverse=True)

    def counts(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for j in self.list():
            out[j.status] = out.get(j.status, 0) + 1
            if j.executing and j.status not in ACTIVE:
                out["still_executing"] = out.get("still_executing", 0) + 1
        return out

    def shutdown(self) -> None:
        with self._lock:
            self._closed = True
            for j in self._jobs.values():
                if j.status in ACTIVE:
                    j.status, j.finished = "cancelled", time.time()
        for _ in self._workers:
            self._queue.put(None)  # workers exit after their current job; not joined
