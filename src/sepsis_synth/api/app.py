"""Application factory.

``create_app(settings)`` builds a FastAPI app with a lifespan handler (storage
initialisation, registry discovery, job shutdown), request-ID / size-limit middleware,
explicit CORS origins, sanitised error handlers and the ``/api/v1`` routes. OpenAPI is at
``/api/v1/openapi.json`` and Swagger UI at ``/docs``.
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from sepsis_synth import __version__
from sepsis_synth.api.config import Settings
from sepsis_synth.api.errors import install_error_handlers
from sepsis_synth.api.logging_setup import configure_logging
from sepsis_synth.api.middleware import RequestContextMiddleware
from sepsis_synth.api.routers import router
from sepsis_synth.api.state import AppState

DESCRIPTION = """
Local-only backend for the **sepsis_synth** educational prototype.

* Interactive patient data and predictions are **synthetic**. The PhysioNet endpoint
  serves aggregate research results. This prototype is not clinically validated.
* No authentication is implemented: the server binds to localhost only and is intended for
  a single local user.
* Errors use one envelope: `{"error": {"code", "message", "details", "request_id"}}`.
"""


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = (settings or Settings.from_env()).resolved()
    log = configure_logging(settings.log_level)
    state = AppState(settings)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        state.startup()
        log.info(
            "startup complete", extra={"event": "startup", "detail": state.readiness()["status"]}
        )
        yield
        state.shutdown()
        log.info("shutdown complete", extra={"event": "shutdown"})

    app = FastAPI(
        title="sepsis_synth API",
        version=__version__,
        description=DESCRIPTION,
        lifespan=lifespan,
        openapi_url="/api/v1/openapi.json",
        docs_url="/docs",
        redoc_url=None,
    )
    app.state.svc = state
    app.state.settings = settings
    install_error_handlers(app)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.cors_origins),
        allow_credentials=False,
        allow_methods=["GET", "POST", "PUT", "DELETE"],
        allow_headers=["Content-Type", "X-Request-ID"],
        expose_headers=["X-Request-ID", "Location"],
        max_age=600,
    )
    # Outermost: request IDs and size limit apply to every response, CORS included.
    app.add_middleware(
        RequestContextMiddleware,
        max_body_bytes=settings.max_request_bytes,
        allowed_hosts=settings.allowed_hosts,
    )
    app.include_router(router)
    logging.getLogger("uvicorn.access").disabled = True  # replaced by structured access log
    return app
