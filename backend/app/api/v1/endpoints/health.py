"""Health and readiness probe endpoints."""
from __future__ import annotations

from fastapi import APIRouter, Depends, Request, Response, status
from sqlalchemy.orm import Session

from ....core.config import Settings
from ....core.permissions import get_app_settings, get_db_session
from ....schemas.common import HealthResponse, ReadinessResponse
from ....services.camera_service import CameraService
from ....services.sso_service import OIDCProviderAdapter

router = APIRouter(tags=["Health"])


@router.get("/health", response_model=HealthResponse)
def health_check(settings: Settings = Depends(get_app_settings)) -> HealthResponse:
    return HealthResponse(
        status="ok",
        app_name=settings.app_name,
        version=settings.app_version,
        environment=settings.env,
    )


@router.get("/ready", response_model=ReadinessResponse)
def readiness_check(
    request: Request,
    response: Response,
    db: Session = Depends(get_db_session),
    settings: Settings = Depends(get_app_settings),
) -> ReadinessResponse:
    db_ok = request.app.state.db_manager.check_health()
    vms_health = request.app.state.vms_adapter.check_health()
    oidc_configured = OIDCProviderAdapter(settings).is_configured
    _payload, freshness = CameraService(db, settings).read_bridge_status()
    bridge_fresh = (not bool(freshness["stale"])) if freshness is not None else None

    overall = "ready" if db_ok else "not_ready"
    if not db_ok:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return ReadinessResponse(
        status=overall,
        database="ok" if db_ok else "unavailable",
        vms_adapter=vms_health.adapter,
        vms_connected=vms_health.connected,
        oidc_configured=oidc_configured,
        bridge_status_fresh=bridge_fresh,
    )
