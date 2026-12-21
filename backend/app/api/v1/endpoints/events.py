"""Idempotent Event ingestion, listing, detail, and timeline endpoints."""
from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends, Query, Response, status
from sqlalchemy.orm import Session

from ....core.config import Settings
from ....core.exceptions import NotFoundError
from ....core.permissions import Permissions, get_app_settings, get_db_session, require_permissions
from ....models.auth import User
from ....models.surveillance import EventRecord
from ....repositories.surveillance import EventRepository, TrackingRepository
from ....schemas.common import PaginatedResponse
from ....schemas.surveillance import (
    EventIngestRequest,
    EventIngestResponse,
    EventRead,
    EventTimelineRead,
    EvidenceRead,
    ReviewRead,
)
from ....services.evidence_service import EvidenceService
from ....services.ingestion_service import IngestionService
from .tracks import to_track_segment_read

router = APIRouter(prefix="/events", tags=["Events"])


def to_event_read(row: EventRecord) -> EventRead:
    return EventRead(
        id=row.id,
        event_id=row.event_id,
        event_type=row.event_type,
        rule_id=row.rule_id,
        rule_version=row.rule_version,
        site_id=row.site_id,
        camera_id=row.camera_id,
        zone_id=row.zone_id,
        segment_id=row.segment_id,
        observed_interval=dict(row.observed_interval or {}),
        confirmed_intervals=list(row.confirmed_intervals or []),
        missing_intervals=list(row.missing_intervals or []),
        uncertain_boundaries=row.uncertain_boundaries,
        duration_sec=row.duration_sec,
        event_confidence=row.event_confidence,
        quality_state=row.quality_state,
        clock_uncertainty_ms=row.clock_uncertainty_ms,
        coverage_gaps=list(row.coverage_gaps or []),
        related_candidate_links=list(row.related_candidate_links or []),
        detection_source=row.detection_source,
        event_status=row.event_status,
        severity=row.severity,
        description=row.description,
        review_state=row.review_state,
        identity_verified=row.identity_verified,
        metadata=dict(row.metadata_json or {}),
        source_created_at=row.source_created_at,
        created_at=row.created_at,
        updated_at=row.updated_at,
    )


@router.post("", response_model=EventIngestResponse, status_code=status.HTTP_201_CREATED)
def ingest_event(
    payload: EventIngestRequest,
    response: Response,
    actor: User = Depends(require_permissions(Permissions.EVENTS_WRITE)),
    db: Session = Depends(get_db_session),
    settings: Settings = Depends(get_app_settings),
) -> EventIngestResponse:
    row, created, outbox_enqueued = IngestionService(db, settings).ingest_event(
        payload.model_dump(),
        actor=actor,
    )
    if not created:
        response.status_code = status.HTTP_200_OK
    return EventIngestResponse(
        event=to_event_read(row),
        created=created,
        idempotent_replay=not created,
        outbox_enqueued=outbox_enqueued,
    )


@router.get("", response_model=PaginatedResponse[EventRead])
def list_events(
    camera_id: Optional[str] = Query(default=None),
    event_type: Optional[str] = Query(default=None),
    review_state: Optional[str] = Query(default=None),
    zone_id: Optional[str] = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    _actor: User = Depends(require_permissions(Permissions.EVENTS_READ)),
    db: Session = Depends(get_db_session),
) -> PaginatedResponse[EventRead]:
    rows, total = EventRepository(db).list_events(
        camera_id=camera_id,
        event_type=event_type,
        review_state=review_state,
        zone_id=zone_id,
        limit=limit,
        offset=offset,
    )
    return PaginatedResponse(items=[to_event_read(r) for r in rows], total=total, limit=limit, offset=offset)


@router.get("/{event_identifier}", response_model=EventRead)
def get_event(
    event_identifier: str,
    _actor: User = Depends(require_permissions(Permissions.EVENTS_READ)),
    db: Session = Depends(get_db_session),
) -> EventRead:
    row = EventRepository(db).get_by_id_or_event_id(event_identifier)
    if row is None:
        raise NotFoundError(f"Event '{event_identifier}' not found")
    return to_event_read(row)


@router.get("/{event_identifier}/timeline", response_model=EventTimelineRead)
def get_event_timeline(
    event_identifier: str,
    actor: User = Depends(require_permissions(Permissions.EVENTS_READ)),
    db: Session = Depends(get_db_session),
    settings: Settings = Depends(get_app_settings),
) -> EventTimelineRead:
    row = EventRepository(db).get_by_id_or_event_id(event_identifier, with_relations=True)
    if row is None:
        raise NotFoundError(f"Event '{event_identifier}' not found")

    segment_read = None
    if row.segment_id:
        seg = TrackingRepository(db).get_segment_by_segment_id(row.segment_id)
        if seg is not None:
            segment_read = to_track_segment_read(seg)

    # Evidence items are included only when caller holds evidence:read permission.
    evidence_items: list[EvidenceRead] = []
    if Permissions.EVIDENCE_READ in actor.permission_names:
        ev_svc = EvidenceService(db, settings)
        evidence_items = [EvidenceRead(**ev_svc.to_safe_response(item)) for item in row.evidence_items]

    reviews = [
        ReviewRead(
            id=r.id,
            event_id=r.event_id,
            reviewer_id=r.reviewer_id,
            reviewer_username=r.reviewer_username,
            previous_state=r.previous_state,
            new_state=r.new_state,
            note=r.note,
            identity_verified_set=r.identity_verified_set,
            reviewed_at=r.reviewed_at,
        )
        for r in row.reviews
    ]
    return EventTimelineRead(
        event=to_event_read(row),
        segment=segment_read,
        evidence=evidence_items,
        reviews=reviews,
    )
