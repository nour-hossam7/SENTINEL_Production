"""Environment-driven configuration for SENTINEL Backend API.

Never hardcodes production secrets. In production mode, explicit strong secrets
must be provided via environment variables.
"""
from __future__ import annotations

from functools import lru_cache
import secrets
from typing import Optional

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


_PLACEHOLDER_MARKERS = ("change_me", "changeme", "replace_me", "example", "default_secret")


class Settings(BaseSettings):
    """Application settings sourced from ``SENTINEL_*`` environment variables."""

    model_config = SettingsConfigDict(
        env_prefix="SENTINEL_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    env: str = Field(default="development", description="Runtime environment: development, test, staging, production")
    app_name: str = Field(default="SENTINEL Backend API")
    app_version: str = Field(default="1.0.0")
    api_prefix: str = Field(default="/api/v1")
    log_level: str = Field(default="INFO")
    cors_origins: str = Field(default="http://localhost:8501,http://localhost:3000")

    # Database (PostgreSQL primary; SQLite permitted for isolated automated tests)
    database_url: str = Field(
        default="postgresql+psycopg://sentinel_user:CHANGE_ME_DB_PASSWORD@localhost:5432/sentinel_db"
    )
    db_pool_size: int = Field(default=10, ge=1, le=100)
    db_max_overflow: int = Field(default=20, ge=0, le=200)
    db_pool_timeout: int = Field(default=30, ge=1, le=300)
    db_echo: bool = Field(default=False)

    # JWT & cryptographic settings (must be set via env in non-dev environments)
    jwt_secret_key: str = Field(default="")
    jwt_algorithm: str = Field(default="HS256")
    access_token_expire_minutes: int = Field(default=15, ge=1, le=1440)
    refresh_token_expire_days: int = Field(default=7, ge=1, le=90)
    mfa_encryption_key: str = Field(default="")
    mfa_issuer_name: str = Field(default="SENTINEL")

    # Authentication policy
    allow_self_registration: bool = Field(default=True)
    max_login_failures: int = Field(default=5, ge=1, le=50)
    login_lockout_minutes: int = Field(default=15, ge=1, le=1440)
    password_reset_token_expire_minutes: int = Field(default=30, ge=5, le=1440)

    # OIDC SSO adapter configuration (deferred until external IdP is configured)
    oidc_enabled: bool = Field(default=False)
    oidc_provider_name: str = Field(default="oidc")
    oidc_issuer_url: Optional[str] = Field(default=None)
    oidc_client_id: Optional[str] = Field(default=None)
    oidc_client_secret: Optional[str] = Field(default=None)
    oidc_redirect_uri: Optional[str] = Field(default=None)
    oidc_scopes: str = Field(default="openid profile email")
    oidc_timeout_seconds: float = Field(default=5.0, ge=0.5, le=30.0)

    # VMS integration
    vms_adapter: str = Field(default="mock")
    vms_base_url: Optional[str] = Field(default=None)
    vms_timeout_seconds: float = Field(default=5.0, ge=0.5, le=60.0)

    # Person 1 / Person 2 integration paths
    bridge_status_path: str = Field(default="live_output/bridge_status.json")
    bridge_events_db_path: str = Field(default="live_output/events.sqlite3")
    evidence_storage_root: str = Field(default="live_output/evidence")

    # Transactional outbox worker
    outbox_batch_size: int = Field(default=50, ge=1, le=500)
    outbox_poll_interval_seconds: float = Field(default=2.0, ge=0.1, le=60.0)
    outbox_max_attempts: int = Field(default=5, ge=1, le=50)
    outbox_base_backoff_seconds: float = Field(default=2.0, ge=0.1, le=300.0)

    @field_validator("env")
    @classmethod
    def _normalize_env(cls, value: str) -> str:
        normalized = str(value or "development").strip().lower()
        if normalized not in {"development", "test", "staging", "production"}:
            raise ValueError("SENTINEL_ENV must be one of: development, test, staging, production")
        return normalized

    @field_validator("jwt_algorithm")
    @classmethod
    def _validate_jwt_algorithm(cls, value: str) -> str:
        algo = str(value or "HS256").strip().upper()
        if algo not in {"HS256", "HS384", "HS512"}:
            raise ValueError("Unsupported JWT symmetric algorithm; use HS256, HS384, or HS512")
        return algo

    @model_validator(mode="after")
    def _validate_secrets(self) -> "Settings":
        key = (self.jwt_secret_key or "").strip()
        is_placeholder = any(marker in key.lower() for marker in _PLACEHOLDER_MARKERS)
        if self.env in {"production", "staging"}:
            if not key or len(key) < 32 or is_placeholder:
                raise ValueError(
                    "SENTINEL_JWT_SECRET_KEY must be explicitly set to a strong >=32-char secret in staging/production"
                )
        else:
            if not key or is_placeholder:
                # Ephemeral process-local secret for dev/test when env var is unset.
                object.__setattr__(self, "jwt_secret_key", secrets.token_urlsafe(48))

        if self.env == "production" and str(self.vms_adapter or "").strip().lower() == "mock":
            raise ValueError(
                "SENTINEL_VMS_ADAPTER='mock' is prohibited in production; configure a verified vendor adapter"
            )
        return self

    @property
    def cors_origin_list(self) -> list[str]:
        return [item.strip() for item in self.cors_origins.split(",") if item.strip()]

    @property
    def is_sqlite(self) -> bool:
        return self.database_url.lower().startswith("sqlite")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached process settings (override in tests via FastAPI dependency or cache_clear)."""
    return Settings()
