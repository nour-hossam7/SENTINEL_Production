"""Request correlation ID propagation and structured access logging middleware."""
from __future__ import annotations

import time
import uuid

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response

from ..core.logging import correlation_id_ctx, get_logger

logger = get_logger("http")


class CorrelationIdMiddleware(BaseHTTPMiddleware):
    """Attach a correlation ID to each request/response and log request summaries safely."""

    async def dispatch(self, request: Request, call_next) -> Response:
        incoming = request.headers.get("X-Request-ID") or request.headers.get("X-Correlation-ID")
        cid = (incoming or "").strip()[:64] or uuid.uuid4().hex
        token = correlation_id_ctx.set(cid)
        started = time.perf_counter()
        try:
            response = await call_next(request)
            elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
            response.headers["X-Request-ID"] = cid
            logger.info(
                "%s %s -> %s (%.2fms)",
                request.method,
                request.url.path,
                response.status_code,
                elapsed_ms,
                extra={
                    "correlation_id": cid,
                    "extra_data": {
                        "method": request.method,
                        "path": request.url.path,
                        "status_code": response.status_code,
                        "duration_ms": elapsed_ms,
                    },
                },
            )
            return response
        finally:
            correlation_id_ctx.reset(token)
