"""Structured (JSON-lines) logging. Request bodies are never logged."""

from __future__ import annotations

import json
import logging
import sys
from datetime import UTC, datetime

from sepsis_synth.api.context import request_id_var

_FIELDS = (
    "event",
    "method",
    "path",
    "status",
    "duration_ms",
    "error_type",
    "model_id",
    "job_id",
    "detail",
)


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        doc = {
            "time": datetime.fromtimestamp(record.created, UTC).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "request_id": request_id_var.get(),
        }
        for key in _FIELDS:
            if hasattr(record, key):
                doc[key] = getattr(record, key)
        if record.exc_info:  # server-side only; never sent to clients
            doc["exception"] = self.formatException(record.exc_info)
        return json.dumps(doc, default=str)


def configure_logging(level: str = "INFO") -> logging.Logger:
    logger = logging.getLogger("sepsis_synth.api")
    logger.setLevel(level.upper())
    if not any(getattr(h, "_sepsis_json", False) for h in logger.handlers):
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(JsonFormatter())
        handler._sepsis_json = True  # type: ignore[attr-defined]
        logger.addHandler(handler)
    logger.propagate = False
    return logger
