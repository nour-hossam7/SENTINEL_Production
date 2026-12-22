"""Tracking observation ingestion and query endpoints (Person 1 -> Person 2 contract)."""
from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends, Query, status
from sqlalchemy.orm import Session

from ....core.config import Settings
from ....core.permissions import (
    Permissions,
    get_app_settings,
    get_db_session,
    permitted_sites_for_user,
    require_permissions,
)
from ....models.auth import User
from ....models.surveillance import TrackingObservationRecord
from ....repositories.surveillance import TrackingRepository
from ....schemas.common import PaginatedResponse
from ....schemas.surveillance import BridgeSyncResponse, ObservationIngestRequest, ObservationRead
from ....services.ingestion_service import IngestionService

router = APIRouter(prefix="/observations", tags=["Observations"])


def _to_obs_read(row: TrackingObservationRecord) -> ObservationRead:
    frame_size = (
        [row.frame_width, row.frame_height]
        if row.frame_width is not None and row.frame_height is not None
        else None
    )
    return ObservationRead(
        id=row.id,
        camera_id=row.camera_id,
        frame_id=row.frame_id,
        frame_timestamp=row.frame_timestamp,
        timestamp_source=row.timestamp_source,
        timestamp_uncertainty_ms=row.timestamp_uncertainty_ms,
        local_track_id=row.local_track_id,
        tracker_epoch=row.tracker_epoch,
        track_segment_id=row.track_segment_id,
        bbox=[row.bbox_x1, row.bbox_y1, row.bbox_x2, row.bbox_y2],
        confidence=row.confidence,
        camera_health_state=row.camera_health_state,
        coverage_gap_active=row.coverage_gap_active,
        media_timestamp=row.media_timestamp,
        frame_size=frame_size,
        created_at=row.created_at,
    )


@router.post("", response_model=ObservationRead, status_code=status.HTTP_201_CREATED)
def ingest_observation(
    payload: ObservationIngestRequest,
    actor: User = Depends(require_permissions(Permissions.OBSERVATIONS_WRITE)),
    db: Session = Depends(get_db_session),
    settings: Settings = Depends(get_app_settings),
) -> ObservationRead:
    obs, _created = IngestionService(db, settings).ingest_observation(
        payload.model_dump(exclude_none=True),
        actor=actor,
    )
    return _to_obs_read(obs)


@router.get("", response_model=PaginatedResponse[ObservationRead])
def list_observations(
    camera_id: Optional[str] = Query(default=None),
    track_segment_id: Optional[str] = Query(default=None),
    tracker_epoch: Optional[int] = Query(default=None, ge=1),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    actor: User = Depends(require_permissions(Permissions.OBSERVATIONS_READ)),
    db: Session = Depends(get_db_session),
) -> PaginatedResponse[ObservationRead]:
    rows, total = TrackingRepository(db).list_observations(
        camera_id=camera_id,
        track_segment_id=track_segment_id,
        tracker_epoch=tracker_epoch,
        allowed_sites=permitted_sites_for_user(actor),
        limit=limit,
        offset=offset,
    )
    return PaginatedResponse(items=[_to_obs_read(r) for r in rows], total=total, limit=limit, offset=offset)


@router.post("/sync-bridge", response_model=BridgeSyncResponse)
def sync_from_live_bridge(
    actor: User = Depends(require_permissions(Permissions.OBSERVATIONS_WRITE, Permissions.EVENTS_WRITE)),
    db: Session = Depends(get_db_session),
    settings: Settings = Depends(get_app_settings),
) -> BridgeSyncResponse:
    summary = IngestionService(db, settings).sync_from_bridge_artifacts(actor=actor)
    return BridgeSyncResponse(**summary)
