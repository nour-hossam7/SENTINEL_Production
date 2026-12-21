"""FastAPI application factory for SENTINEL Production Backend (Person 3)."""
from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .api.v1.endpoints import health as health_endpoints
from .api.v1.router import api_v1_router
from .core.config import Settings, get_settings
from .core.exceptions import register_exception_handlers
from .core.logging import configure_logging, get_logger
from .db.session import DatabaseManager
from .integrations.vms import VMSAdapter, VMSConnectionError, VMSNotConfiguredError, create_vms_adapter
from .middleware.correlation import CorrelationIdMiddleware

logger = get_logger("main")


def create_app(
    *,
    settings: Optional[Settings] = None,
    db_manager: Optional[DatabaseManager] = None,
    vms_adapter: Optional[VMSAdapter] = None,
) -> FastAPI:
    """Create and configure a modular SENTINEL FastAPI application instance."""
    resolved_settings = settings or get_settings()
    configure_logging(resolved_settings.log_level)

    resolved_db = db_manager or DatabaseManager(resolved_settings)
    resolved_vms = vms_adapter or create_vms_adapter(resolved_settings)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        try:
            if resolved_vms.is_mock:
                resolved_vms.connect()
        except (VMSConnectionError, VMSNotConfiguredError) as exc:
            logger.warning("VMS adapter not connected at startup: %s", exc)
        yield
        try:
            resolved_vms.disconnect()
        except Exception:
            pass
        if db_manager is None:
            resolved_db.dispose()

    app = FastAPI(
        title=resolved_settings.app_name,
        version=resolved_settings.app_version,
        description=(
            "SENTINEL Production Person 3 Backend API: authentication, RBAC, MFA, OIDC SSO adapter, "
            "Person 1/2 observation & idempotent event ingestion, human-in-the-loop reviews, "
            "secure evidence metadata, append-only audit logging, transactional outbox, and VMS abstraction."
        ),
        openapi_url=f"{resolved_settings.api_prefix}/openapi.json",
        docs_url=f"{resolved_settings.api_prefix}/docs",
        redoc_url=f"{resolved_settings.api_prefix}/redoc",
        lifespan=lifespan,
    )

    app.state.settings = resolved_settings
    app.state.db_manager = resolved_db
    app.state.vms_adapter = resolved_vms

    app.add_middleware(CorrelationIdMiddleware)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=resolved_settings.cors_origin_list,
        allow_credentials=True,
        allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type", "X-Request-ID", "X-Correlation-ID"],
    )

    register_exception_handlers(app)
    app.include_router(api_v1_router, prefix=resolved_settings.api_prefix)
    # Also mount unversioned /health and /ready probes for container orchestrators.
    app.include_router(health_endpoints.router)
    return app


app = create_app()
