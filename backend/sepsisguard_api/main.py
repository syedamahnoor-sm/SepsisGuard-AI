"""FastAPI application. Phase 1 exposes only a health/metadata endpoint.

Run (after `uv sync --extra api`):
    uv run uvicorn sepsisguard_api.main:app --reload
"""

from __future__ import annotations

from fastapi import FastAPI

from sepsisguard import DISCLAIMER, __version__

app = FastAPI(
    title="SepsisGuard AI API",
    version=__version__,
    description=DISCLAIMER,
)


@app.get("/health")
def health() -> dict[str, str]:
    """Liveness check. No model is loaded in Phase 1."""
    return {"status": "ok", "version": __version__, "disclaimer": DISCLAIMER}
