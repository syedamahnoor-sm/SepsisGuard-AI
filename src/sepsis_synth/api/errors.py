"""Error types and the sanitised error envelope.

Every error response has the shape::

    {"error": {"code": "...", "message": "...", "details": [...], "request_id": "..."}}

Messages are written by this package. Unexpected exceptions become a generic 500 whose
details are logged server-side only (never stack traces, paths or environment values).
"""

from __future__ import annotations

import logging
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from sepsis_synth.api.context import request_id_var

log = logging.getLogger("sepsis_synth.api")


class ApiError(Exception):
    status_code = 400
    code = "bad_request"

    def __init__(
        self,
        message: str,
        *,
        details: list[Any] | None = None,
        code: str | None = None,
        status_code: int | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.details = details or []
        if code:
            self.code = code
        if status_code:
            self.status_code = status_code


class NotFoundError(ApiError):
    status_code = 404
    code = "not_found"


class ConflictError(ApiError):
    status_code = 409
    code = "conflict"


class UnprocessableError(ApiError):
    status_code = 422
    code = "invalid_input"


class LimitExceededError(ApiError):
    status_code = 413
    code = "limit_exceeded"


class UnavailableError(ApiError):
    status_code = 503
    code = "unavailable"


class TooManyRequestsError(ApiError):
    status_code = 429
    code = "capacity_exceeded"


def error_body(code: str, message: str, details: list[Any] | None = None) -> dict[str, Any]:
    return {
        "error": {
            "code": code,
            "message": message,
            "details": details or [],
            "request_id": request_id_var.get(),
        }
    }


def _sanitise_validation(errors: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep location, message and type; drop echoed input values and context objects."""
    out = []
    for e in errors[:50]:
        out.append(
            {
                "loc": [str(p) for p in e.get("loc", ())],
                "msg": str(e.get("msg", ""))[:300],
                "type": str(e.get("type", "")),
            }
        )
    return out


def install_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(ApiError)
    async def _api_error(_: Request, exc: ApiError) -> JSONResponse:
        return JSONResponse(
            error_body(exc.code, exc.message, exc.details), status_code=exc.status_code
        )

    @app.exception_handler(RequestValidationError)
    async def _validation(_: Request, exc: RequestValidationError) -> JSONResponse:
        return JSONResponse(
            error_body(
                "invalid_input", "request failed validation", _sanitise_validation(exc.errors())
            ),
            status_code=422,
        )

    @app.exception_handler(StarletteHTTPException)
    async def _http(_: Request, exc: StarletteHTTPException) -> JSONResponse:
        code = {404: "not_found", 405: "method_not_allowed", 413: "limit_exceeded"}.get(
            exc.status_code, "http_error"
        )
        message = (
            exc.detail
            if isinstance(exc.detail, str) and exc.status_code < 500
            else ("request could not be processed")
        )
        return JSONResponse(error_body(code, message), status_code=exc.status_code)

    @app.exception_handler(Exception)
    async def _unexpected(_: Request, exc: Exception) -> JSONResponse:
        log.error(
            "unhandled error",
            exc_info=exc,
            extra={"event": "unhandled_error", "error_type": type(exc).__name__},
        )
        return JSONResponse(error_body("internal_error", "internal server error"), status_code=500)
