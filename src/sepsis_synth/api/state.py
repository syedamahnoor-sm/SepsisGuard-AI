"""Application state: one instance per app, built in the lifespan handler."""

from __future__ import annotations

from typing import Any

from sepsis_synth import __version__
from sepsis_synth.api.config import Settings
from sepsis_synth.api.registry import ModelRegistry
from sepsis_synth.api.services.analytics import ModelCurves, ReportRepository
from sepsis_synth.api.services.anomaly import AnomalyService
from sepsis_synth.api.services.cohorts import CohortService
from sepsis_synth.api.services.explain import ExplainService
from sepsis_synth.api.services.jobs import JobManager
from sepsis_synth.api.services.nlp import NLPService
from sepsis_synth.api.services.prediction import ModelResolver, PredictionService
from sepsis_synth.api.services.simulation import SimulationService
from sepsis_synth.api.storage import Storage


class AppState:
    def __init__(self, settings: Settings) -> None:
        s = settings
        self.settings = s
        self.version = __version__
        self.storage = Storage(s.db_path)
        self.registry = ModelRegistry(s.models_dir)
        self.resolver = ModelResolver(self.registry, self.storage)
        self.jobs = JobManager(
            s.job_workers, s.job_queue_size, s.job_timeout_seconds, s.job_ttl_seconds
        )
        self.prediction = PredictionService(s, self.resolver)
        self.cohorts = CohortService(s, self.storage, self.registry)
        self.simulation = SimulationService(s, self.storage, self.cohorts, self.resolver)
        self.explain = ExplainService(s, self.resolver, self.jobs)
        self.nlp = NLPService(s)
        self.reports = ReportRepository(s)
        self.curves = ModelCurves(self.resolver)
        self.anomaly = AnomalyService(s)

    def startup(self) -> None:
        self.settings.data_dir.mkdir(parents=True, exist_ok=True)
        self.storage.init()
        self.simulation.pause_all()
        self.refresh()

    def refresh(self) -> None:
        self.registry.refresh()
        self.nlp.refresh()
        self.reports.refresh()
        self.anomaly.load()

    def shutdown(self) -> None:
        self.jobs.shutdown()

    def readiness(self) -> dict[str, Any]:
        entries = self.registry.entries()
        available = [e for e in entries if e.status == "available"]
        db_ok = self.storage.ping()
        components = {
            "storage": {"ok": db_ok},
            "models": {
                "ok": bool(available),
                "available": len(available),
                "total": len(entries),
                "unavailable": [
                    {"model_id": e.model_id, "status": e.status}
                    for e in entries
                    if e.status != "available"
                ],
                "provenance": {
                    st: sum(e.provenance.status == st for e in entries)
                    for st in ("verified", "unverifiable", "failed")
                },
            },
            "text_models": {
                "available": sum(m["status"] == "available" for m in self.nlp.models())
            },
            "reports": {"available": len(self.reports.list())},
            "anomaly_fences": {"available": self.anomaly.info()["available"]},
            "jobs": self.jobs.counts(),
        }
        if not db_ok or not available:
            status = "not_ready"
        elif len(available) < len(entries) or not components["reports"]["available"]:
            status = "degraded"
        else:
            status = "ready"
        return {"status": status, "components": components}
