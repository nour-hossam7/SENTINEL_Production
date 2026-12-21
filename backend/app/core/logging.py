"""Structured JSON logging and sensitive-data scrubbing utilities."""
from __future__ import annotations

from contextvars import ContextVar
from datetime import datetime, timezone
import json
import logging
import re
from typing import Any


correlation_id_ctx: ContextVar[str] = ContextVar("sentinel_correlation_id", default="-")

SENSITIVE_KEY_TOKENS = frozenset({
    "password",
    "passwd",
    "password_hash",
    "secret",
    "jwt",
    "token",
    "access_token",
    "refresh_token",
    "authorization",
    "cookie",
    "mfa_secret",
    "totp_secret",
    "recovery_code",
    "recovery_codes",
    "client_secret",
    "api_key",
    "private_key",
    "rtsp_url",
    "stream_url",
    "credentials",
    "appearance_feature",
    "appearance_features",
    "embedding",
    "embeddings",
    "feature",
})

_URL_CRED_RE = re.compile(r"(rtsp|rtsps|http|https|postgresql(?:\+\w+)?)://[^/\s@]+@", re.IGNORECASE)


def sanitize_value(value: Any, *, key_name: str = "") -> Any:
    """Recursively redact sensitive fields, credentials, and appearance features."""
    lowered = key_name.lower()
    if lowered and any(tok in lowered for tok in SENSITIVE_KEY_TOKENS):
        return "[REDACTED]"

    if isinstance(value, dict):
        sanitized: dict[str, Any] = {}
        for k, v in value.items():
            k_str = str(k)
            k_low = k_str.lower()
            if any(tok in k_low for tok in SENSITIVE_KEY_TOKENS):
                continue
            sanitized[k_str] = sanitize_value(v, key_name=k_str)
        return sanitized

    if isinstance(value, (list, tuple)):
        return [sanitize_value(item) for item in value]

    if isinstance(value, str):
        return _URL_CRED_RE.sub(r"\1://[REDACTED]@", value)

    return value


class StructuredJsonFormatter(logging.Formatter):
    """Emit structured JSON log entries including request correlation IDs."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "correlation_id": getattr(record, "correlation_id", None) or correlation_id_ctx.get(),
            "message": sanitize_value(record.getMessage()),
        }
        extra_data = getattr(record, "extra_data", None)
        if isinstance(extra_data, dict):
            payload["data"] = sanitize_value(extra_data)
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def configure_logging(level: str = "INFO") -> None:
    """Configure structured JSON logging for the SENTINEL backend."""
    root = logging.getLogger("sentinel.backend")
    root.setLevel(getattr(logging, str(level or "INFO").upper(), logging.INFO))
    if not root.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(StructuredJsonFormatter())
        root.addHandler(handler)
    root.propagate = False


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(f"sentinel.backend.{name}")
