"""Camera registry, CameraHealth, and VMS metadata endpoints."""
from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends, Query, Request, status
from sqlalchemy.orm import Session

from ....core.config import Settings
from ....core.exceptions import NotFoundError, ServiceUnavailableError
from ....core.permissions import (
    Permissions,
    enforce_site_access,
    get_app_settings,
    get_db_session,
    permitted_sites_for_user,
    require_permissions,
)
from ....integrations.vms import VMSConnectionError, VMSNotConfiguredError
from ....models.auth import User
from ....models.surveillance import Camera
from ....repositories.surveillance import CameraRepository
from ....schemas.cameras import (
    CameraCreate,
    CameraHealthRead,
    CameraRead,
    CameraUpdate,
    VMSCameraRead,
    VMSHealthRead,
)
from ....schemas.common import PaginatedResponse
from ....services.camera_service import CameraService

router = APIRouter(tags=["Cameras & VMS"])


def _to_camera_read(cam: Camera) -> CameraRead:
    return CameraRead(
        id=cam.id,
        camera_id=cam.camera_id,
        site_id=cam.site_id,
        name=cam.name,
        location=cam.location,
        status=cam.status,
        configuration=dict(cam.configuration or {}),
        clock_sync_verified=cam.clock_sync_verified,
        clock_uncertainty_ms=cam.clock_uncertainty_ms,
        created_at=cam.created_at,
        updated_at=cam.updated_at,
    )


@router.get("/cameras", response_model=PaginatedResponse[CameraRead])
def list_cameras(
    site_id: Optional[str] = Query(default=None),
    status_filter: Optional[str] = Query(default=None, alias="status"),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    actor: User = Depends(require_permissions(Permissions.CAMERAS_READ)),
    db: Session = Depends(get_db_session),
) -> PaginatedResponse[CameraRead]:
    if site_id is not None:
        enforce_site_access(actor, site_id)
    items, total = CameraRepository(db).list_cameras(
        site_id=site_id,
        allowed_sites=permitted_sites_for_user(actor),
        status=status_filter,
        limit=limit,
        offset=offset,
    )
    return PaginatedResponse(items=[_to_camera_read(c) for c in items], total=total, limit=limit, offset=offset)


@router.get("/cameras/{camera_identifier}", response_model=CameraRead)
def get_camera(
    camera_identifier: str,
    actor: User = Depends(require_permissions(Permissions.CAMERAS_READ)),
    db: Session = Depends(get_db_session),
) -> CameraRead:
    cam = CameraRepository(db).get_by_id_or_camera_id(camera_identifier)
    if cam is None:
        raise NotFoundError(f"Camera '{camera_identifier}' not found")
    enforce_site_access(actor, cam.site_id)
    return _to_camera_read(cam)


@router.post("/cameras", response_model=CameraRead, status_code=status.HTTP_201_CREATED)
def create_camera(
    payload: CameraCreate,
    actor: User = Depends(require_permissions(Permissions.CAMERAS_WRITE)),
    db: Session = Depends(get_db_session),
    settings: Settings = Depends(get_app_settings),
) -> CameraRead:
    enforce_site_access(actor, payload.site_id)
    cam = CameraService(db, settings).create_camera(
        camera_id=payload.camera_id,
        site_id=payload.site_id,
        name=payload.name,
        location=payload.location,
        status=payload.status,
        configuration=payload.configuration,
        clock_sync_verified=payload.clock_sync_verified,
        clock_uncertainty_ms=payload.clock_uncertainty_ms,
        actor=actor,
    )
    return _to_camera_read(cam)


@router.patch("/cameras/{camera_identifier}", response_model=CameraRead)
def update_camera(
    camera_identifier: str,
    payload: CameraUpdate,
    actor: User = Depends(require_permissions(Permissions.CAMERAS_WRITE)),
    db: Session = Depends(get_db_session),
    settings: Settings = Depends(get_app_settings),
) -> CameraRead:
    existing = CameraRepository(db).get_by_id_or_camera_id(camera_identifier)
    if existing is not None:
        enforce_site_access(actor, existing.site_id)
    if payload.site_id is not None:
        enforce_site_access(actor, payload.site_id)
    cam = CameraService(db, settings).update_camera(
        camera_identifier,
        site_id=payload.site_id,
        name=payload.name,
        location=payload.location,
        status=payload.status,
        configuration=payload.configuration,
        clock_sync_verified=payload.clock_sync_verified,
        clock_uncertainty_ms=payload.clock_uncertainty_ms,
        actor=actor,
    )
    return _to_camera_read(cam)


@router.get("/cameras/{camera_identifier}/health", response_model=CameraHealthRead)
def get_camera_health(
    camera_identifier: str,
    actor: User = Depends(require_permissions(Permissions.CAMERAS_READ)),
    db: Session = Depends(get_db_session),
    settings: Settings = Depends(get_app_settings),
) -> CameraHealthRead:
    existing = CameraRepository(db).get_by_id_or_camera_id(camera_identifier)
    if existing is not None:
        enforce_site_access(actor, existing.site_id)
    return CameraHealthRead(**CameraService(db, settings).get_camera_health(camera_identifier))


@router.get("/vms/health", response_model=VMSHealthRead)
def get_vms_health(
    request: Request,
    _actor: User = Depends(require_permissions(Permissions.VMS_READ)),
) -> VMSHealthRead:
    health = request.app.state.vms_adapter.check_health()
    return VMSHealthRead(
        adapter=health.adapter,
        is_mock=health.is_mock,
        connected=health.connected,
        status=health.status,
        camera_count=health.camera_count,
        message=health.message,
    )


@router.get("/vms/cameras", response_model=list[VMSCameraRead])
def list_vms_cameras(
    request: Request,
    _actor: User = Depends(require_permissions(Permissions.VMS_READ)),
) -> list[VMSCameraRead]:
    adapter = request.app.state.vms_adapter
    try:
        cams = adapter.list_cameras()
    except (VMSConnectionError, VMSNotConfiguredError) as exc:
        raise ServiceUnavailableError(str(exc), error_code="vms_unavailable") from exc

    results: list[VMSCameraRead] = []
    for cam in cams:
        stream = adapter.get_stream_metadata(cam.vms_camera_id)
        recs = adapter.list_recordings(cam.vms_camera_id)
        results.append(
            VMSCameraRead(
                vms_camera_id=cam.vms_camera_id,
                name=cam.name,
                location=cam.location,
                online=cam.online,
                stream_profile=(
                    {
                        "codec": stream.codec,
                        "width": stream.width,
                        "height": stream.height,
                        "fps": stream.fps,
                        "transport": stream.transport,
                        "stream_handle": stream.stream_handle,
                    }
                    if stream
                    else {}
                ),
                recordings_available=any(r.available for r in recs),
            )
        )
    return results
