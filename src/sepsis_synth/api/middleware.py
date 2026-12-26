"""ASGI middleware: request identifiers, access logging, body-size limit, headers."""

from __future__ import annotations

import json
import logging
import re
import time
import uuid

from sepsis_synth.api.context import request_id_var
from sepsis_synth.api.errors import error_body

log = logging.getLogger("sepsis_synth.api")
_REQUEST_ID = re.compile(r"^[A-Za-z0-9._-]{1,64}$")


def _host_name(host: str) -> str:
    """Host header without port; handles bracketed IPv6 (``[::1]:8000`` -> ``::1``)."""
    host = host.strip().lower()
    if host.startswith("["):
        return host[1 : host.find("]")] if "]" in host else ""
    return host.rsplit(":", 1)[0] if host.count(":") == 1 else host


class RequestContextMiddleware:
    """Assigns ``X-Request-ID`` (client value kept only if well-formed), enforces the
    request-body limit, adds defensive headers and writes one access-log line.

    The body limit is checked against ``Content-Length`` and, for streamed bodies,
    against the bytes actually received.
    """

    def __init__(self, app, max_body_bytes: int, allowed_hosts: tuple[str, ...]) -> None:
        self.app = app
        self.max_body = max_body_bytes
        self.allowed_hosts = frozenset(allowed_hosts)

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        headers = {
            k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope.get("headers", [])
        }
        rid = headers.get("x-request-id", "")
        if not _REQUEST_ID.match(rid):
            rid = uuid.uuid4().hex
        token = request_id_var.set(rid)
        start = time.perf_counter()
        status_holder = {"status": 500}
        started = {"value": False}

        async def send_wrapper(message):
            if message["type"] == "http.response.start":
                started["value"] = True
                status_holder["status"] = message["status"]
                extra = [
                    (b"x-request-id", rid.encode()),
                    (b"x-content-type-options", b"nosniff"),
                    (b"cache-control", b"no-store"),
                    (b"referrer-policy", b"no-referrer"),
                ]
                message = {**message, "headers": list(message.get("headers", [])) + extra}
            await send(message)

        async def reject(status: int, code: str, msg: str):
            body = json.dumps(error_body(code, msg)).encode()
            await send_wrapper(
                {
                    "type": "http.response.start",
                    "status": status,
                    "headers": [
                        (b"content-type", b"application/json"),
                        (b"content-length", str(len(body)).encode()),
                    ],
                }
            )
            await send({"type": "http.response.body", "body": body})

        try:
            if _host_name(headers.get("host", "")) not in self.allowed_hosts:
                await reject(400, "invalid_host", "Host header is not allowed")
                return
            length = headers.get("content-length")
            if length is not None:
                if not length.isdigit():
                    await reject(400, "bad_request", "invalid Content-Length header")
                    return
                if int(length) > self.max_body:
                    await reject(
                        413, "limit_exceeded", f"request body exceeds {self.max_body} bytes"
                    )
                    return
            # Buffer the body (bounded by max_body) so streamed/chunked bodies are also
            # rejected before the application parses anything, then replay it.
            chunks: list[bytes] = []
            received = 0
            more = scope.get("method") not in ("GET", "HEAD", "OPTIONS", "DELETE")
            while more:
                message = await receive()
                if message["type"] != "http.request":
                    break
                body = message.get("body", b"")
                received += len(body)
                if received > self.max_body:
                    await reject(
                        413, "limit_exceeded", f"request body exceeds {self.max_body} bytes"
                    )
                    return
                chunks.append(body)
                more = message.get("more_body", False)
            replayed = False

            async def replay_receive():
                nonlocal replayed
                if not replayed:
                    replayed = True
                    return {"type": "http.request", "body": b"".join(chunks), "more_body": False}
                return await receive()

            try:
                await self.app(scope, replay_receive, send_wrapper)
            except Exception as exc:  # sanitised 500; details go to the server log only
                log.error(
                    "unhandled error",
                    exc_info=exc,
                    extra={"event": "unhandled_error", "error_type": type(exc).__name__},
                )
                if not started["value"]:
                    await reject(500, "internal_error", "internal server error")
        finally:
            log.info(
                "request",
                extra={
                    "event": "access",
                    "method": scope.get("method"),
                    "path": scope.get("path"),  # path only: query strings are not logged
                    "status": status_holder["status"],
                    "duration_ms": round(1000 * (time.perf_counter() - start), 2),
                },
            )
            request_id_var.reset(token)
