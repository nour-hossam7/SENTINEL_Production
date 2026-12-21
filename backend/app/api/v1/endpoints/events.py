"""Idempotent Event ingestion, listing, detail, and timeline endpoints."""
from __future__ import annotations

from datetime import datetime
from typing import Optional

from fastapi import APIRouter, Depends, Query, Response, status
from sqlalchemy.orm import Session

from ....core.config import Settings
from ....core.exceptions import DomainValidationError, NotFoundError
from ....core.permissions import (
    Permissions,
    enforce_site_access,
    get_app_settings,
    get_db_session,
    permitted_sites_for_user,
    require_permissions,
)
from ....core.security import utcnow
from ....models.auth import User
from ....models.surveillance import EventRecord
from ....repositories.surveillance import EventRepository, TrackingRepository
from ....schemas.common import PaginatedResponse
from ....schemas.surveillance import (
    EventExportResponse,
    EventIngestRequest,
    EventIngestResponse,
    EventRead,
    EventTimelineRead,
    EvidenceRead,
    ReviewRead,
)
from ....services.audit_service import AuditService
from ....services.evidence_service import EvidenceService
from ....services.ingestion_service import IngestionService
from .tracks import to_track_segment_read

router = APIRouter(prefix="/events", tags=["Events"])


def to_event_read(row: EventRecord) -> EventRead:
    return EventRead(
        schema_version="1.0",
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
    enforce_site_access(actor, payload.site_id)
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
    site_id: Optional[str] = Query(default=None),
    camera_id: Optional[str] = Query(default=None),
    event_type: Optional[str] = Query(default=None),
    review_state: Optional[str] = Query(default=None),
    zone_id: Optional[str] = Query(default=None),
    created_after: Optional[datetime] = Query(default=None),
    created_before: Optional[datetime] = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    actor: User = Depends(require_permissions(Permissions.EVENTS_READ)),
    db: Session = Depends(get_db_session),
) -> PaginatedResponse[EventRead]:
    if created_after is not None and created_before is not None and created_after > created_before:
        raise DomainValidationError("created_after must be earlier than or equal to created_before")
    if site_id is not None:
        enforce_site_access(actor, site_id)
    rows, total = EventRepository(db).list_events(
        site_id=site_id,
        allowed_sites=permitted_sites_for_user(actor),
        camera_id=camera_id,
        event_type=event_type,
        review_state=review_state,
        zone_id=zone_id,
        created_after=created_after,
        created_before=created_before,
        limit=limit,
        offset=offset,
    )
    return PaginatedResponse(items=[to_event_read(r) for r in rows], total=total, limit=limit, offset=offset)


@router.get("/export", response_model=EventExportResponse)
def export_events(
    site_id: Optional[str] = Query(default=None),
    camera_id: Optional[str] = Query(default=None),
    event_type: Optional[str] = Query(default=None),
    review_state: Optional[str] = Query(default=None),
    zone_id: Optional[str] = Query(default=None),
    created_after: Optional[datetime] = Query(default=None),
    created_before: Optional[datetime] = Query(default=None),
    limit: int = Query(default=200, ge=1, le=500),
    actor: User = Depends(require_permissions(Permissions.EVENTS_EXPORT)),
    db: Session = Depends(get_db_session),
) -> EventExportResponse:
    """Export authorized event metadata (audited; never includes appearance features or raw paths)."""
    if created_after is not None and created_before is not None and created_after > created_before:
        raise DomainValidationError("created_after must be earlier than or equal to created_before")
    if site_id is not None:
        enforce_site_access(actor, site_id)
    rows, _total = EventRepository(db).list_events(
        site_id=site_id,
        allowed_sites=permitted_sites_for_user(actor),
        camera_id=camera_id,
        event_type=event_type,
        review_state=review_state,
        zone_id=zone_id,
        created_after=created_after,
        created_before=created_before,
        limit=limit,
        offset=0,
    )
    filters = {
        k: v
        for k, v in {
            "site_id": site_id,
            "camera_id": camera_id,
            "event_type": event_type,
            "review_state": review_state,
            "zone_id": zone_id,
            "created_after": created_after.isoformat() if created_after else None,
            "created_before": created_before.isoformat() if created_before else None,
            "limit": limit,
        }.items()
        if v is not None
    }
    AuditService(db).record(
        action="event.export",
        resource_type="event",
        resource_id=site_id or "all",
        result="success",
        actor=actor,
        metadata={"exported_count": len(rows), "filters": filters},
        commit=True,
    )
    return EventExportResponse(
        schema_version="1.0",
        exported_at=utcnow(),
        exported_by=actor.username,
        count=len(rows),
        filters=filters,
        events=[to_event_read(r) for r in rows],
    )


@router.get("/{event_identifier}", response_model=EventRead)
def get_event(
    event_identifier: str,
    actor: User = Depends(require_permissions(Permissions.EVENTS_READ)),
    db: Session = Depends(get_db_session),
) -> EventRead:
    row = EventRepository(db).get_by_id_or_event_id(event_identifier)
    if row is None:
        raise NotFoundError(f"Event '{event_identifier}' not found")
    enforce_site_access(actor, row.site_id)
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
    enforce_site_access(actor, row.site_id)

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
