"""Centralized domain exceptions and FastAPI error handlers."""
from __future__ import annotations

from typing import Any, Optional

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from .logging import correlation_id_ctx, get_logger

logger = get_logger("exceptions")


class SentinelError(Exception):
    """Base domain exception mapped to structured HTTP error responses."""

    status_code: int = status.HTTP_400_BAD_REQUEST
    error_code: str = "sentinel_error"

    def __init__(self, message: str, *, details: Optional[Any] = None, status_code: Optional[int] = None, error_code: Optional[str] = None):
        super().__init__(message)
        self.message = message
        self.details = details
        if status_code is not None:
            self.status_code = status_code
        if error_code is not None:
            self.error_code = error_code


class AuthenticationError(SentinelError):
    status_code = status.HTTP_401_UNAUTHORIZED
    error_code = "authentication_failed"


class AuthorizationError(SentinelError):
    status_code = status.HTTP_403_FORBIDDEN
    error_code = "permission_denied"


class NotFoundError(SentinelError):
    status_code = status.HTTP_404_NOT_FOUND
    error_code = "not_found"


class ConflictError(SentinelError):
    status_code = status.HTTP_409_CONFLICT
    error_code = "conflict"


class DomainValidationError(SentinelError):
    status_code = status.HTTP_422_UNPROCESSABLE_CONTENT
    error_code = "validation_error"


class ServiceUnavailableError(SentinelError):
    status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    error_code = "service_unavailable"


def _error_body(code: str, message: str, details: Optional[Any] = None) -> dict[str, Any]:
    body: dict[str, Any] = {
        "error": {
            "code": code,
            "message": message,
            "correlation_id": correlation_id_ctx.get(),
        }
    }
    if details is not None:
        body["error"]["details"] = details
    return body


def register_exception_handlers(app: FastAPI) -> None:
    """Attach centralized JSON exception handlers to the FastAPI application."""

    @app.exception_handler(SentinelError)
    async def handle_sentinel_error(_request: Request, exc: SentinelError) -> JSONResponse:
        headers = {"WWW-Authenticate": "Bearer"} if exc.status_code == status.HTTP_401_UNAUTHORIZED else None
        return JSONResponse(
            status_code=exc.status_code,
            content=_error_body(exc.error_code, exc.message, exc.details),
            headers=headers,
        )

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(_request: Request, exc: RequestValidationError) -> JSONResponse:
        safe_errors = [
            {
                "loc": list(err.get("loc", ())),
                "msg": str(err.get("msg", "Invalid input")),
                "type": str(err.get("type", "value_error")),
            }
            for err in exc.errors()
        ]
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            content=_error_body("request_validation_error", "Request validation failed", safe_errors),
        )

    @app.exception_handler(Exception)
    async def handle_unexpected_error(_request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled backend exception: %s", type(exc).__name__)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content=_error_body("internal_server_error", "An internal server error occurred"),
        )
