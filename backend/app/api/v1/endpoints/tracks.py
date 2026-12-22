"""Camera- and epoch-scoped TrackSegment query endpoints."""
from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from ....core.exceptions import NotFoundError
from ....core.permissions import (
    Permissions,
    enforce_site_access,
    get_db_session,
    permitted_sites_for_user,
    require_permissions,
)
from ....models.auth import User
from ....models.surveillance import TrackSegmentRecord
from ....repositories.surveillance import CameraRepository, TrackingRepository
from ....schemas.common import PaginatedResponse
from ....schemas.surveillance import TrackSegmentRead

router = APIRouter(prefix="/tracks", tags=["Tracks"])


def to_track_segment_read(row: TrackSegmentRecord) -> TrackSegmentRead:
    return TrackSegmentRead(
        id=row.id,
        segment_id=row.segment_id,
        camera_id=row.camera_id,
        tracker_epoch=row.tracker_epoch,
        local_track_id=row.local_track_id,
        start_sec=row.start_sec,
        end_sec=row.end_sec,
        start_at=row.start_at,
        end_at=row.end_at,
        coverage_state=row.coverage_state,
        model_version=row.model_version,
        samples=row.samples,
        mean_conf=row.mean_conf,
        clock_uncertainty_ms=row.clock_uncertainty_ms,
        provisional_global_id=row.provisional_global_id,
        identity_verified=row.identity_verified,
        created_at=row.created_at,
        updated_at=row.updated_at,
    )


@router.get("", response_model=PaginatedResponse[TrackSegmentRead])
def list_tracks(
    camera_id: Optional[str] = Query(default=None),
    tracker_epoch: Optional[int] = Query(default=None, ge=1),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    actor: User = Depends(require_permissions(Permissions.TRACKS_READ)),
    db: Session = Depends(get_db_session),
) -> PaginatedResponse[TrackSegmentRead]:
    rows, total = TrackingRepository(db).list_segments(
        camera_id=camera_id,
        tracker_epoch=tracker_epoch,
        allowed_sites=permitted_sites_for_user(actor),
        limit=limit,
        offset=offset,
    )
    return PaginatedResponse(items=[to_track_segment_read(r) for r in rows], total=total, limit=limit, offset=offset)


@router.get("/{track_identifier}", response_model=TrackSegmentRead)
def get_track(
    track_identifier: str,
    actor: User = Depends(require_permissions(Permissions.TRACKS_READ)),
    db: Session = Depends(get_db_session),
) -> TrackSegmentRead:
    row = TrackingRepository(db).get_segment_by_id_or_segment_id(track_identifier)
    if row is None:
        raise NotFoundError(f"Track segment '{track_identifier}' not found")
    cam = CameraRepository(db).get_by_camera_id(row.camera_id)
    if cam is not None:
        enforce_site_access(actor, cam.site_id)
    return to_track_segment_read(row)
