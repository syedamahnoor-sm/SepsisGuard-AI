"""FastAPI backend for the sepsis_synth educational prototype (Phase 7).

Local-only, synthetic-data application. Not a medical device and not clinically
validated. See ``README.md`` (Phase 7) for the architecture and security assumptions.
``create_app`` and ``Settings`` are imported lazily so the CLI does not load FastAPI.
"""

from __future__ import annotations

from typing import Any

__all__ = ["Settings", "create_app"]


def __getattr__(name: str) -> Any:
    if name == "create_app":
        from sepsis_synth.api.app import create_app

        return create_app
    if name == "Settings":
        from sepsis_synth.api.config import Settings

        return Settings
    raise AttributeError(name)
