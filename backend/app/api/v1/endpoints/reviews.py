"""Human-in-the-loop event review endpoints."""
from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends, Query, status
from sqlalchemy.orm import Session

from ....core.config import Settings
from ....core.exceptions import NotFoundError
from ....core.permissions import (
    Permissions,
    enforce_site_access,
    get_app_settings,
    get_db_session,
    permitted_sites_for_user,
    require_permissions,
)
from ....models.auth import User
from ....models.surveillance import ReviewRecord
from ....repositories.surveillance import EventRepository, ReviewRepository
from ....schemas.common import PaginatedResponse
from ....schemas.surveillance import ReviewCreateRequest, ReviewRead
from ....services.review_service import ReviewService

router = APIRouter(tags=["Reviews"])


def _to_review_read(row: ReviewRecord) -> ReviewRead:
    return ReviewRead(
        id=row.id,
        event_id=row.event_id,
        reviewer_id=row.reviewer_id,
        reviewer_username=row.reviewer_username,
        previous_state=row.previous_state,
        new_state=row.new_state,
        note=row.note,
        identity_verified_set=row.identity_verified_set,
        reviewed_at=row.reviewed_at,
    )


@router.post("/events/{event_identifier}/review", response_model=ReviewRead, status_code=status.HTTP_201_CREATED)
def submit_event_review(
    event_identifier: str,
    payload: ReviewCreateRequest,
    reviewer: User = Depends(require_permissions(Permissions.EVENTS_REVIEW)),
    db: Session = Depends(get_db_session),
    settings: Settings = Depends(get_app_settings),
) -> ReviewRead:
    review_row, _event_row = ReviewService(db, settings).submit_review(
        event_identifier=event_identifier,
        review_state=payload.review_state,
        note=payload.note,
        identity_verified=payload.identity_verified,
        reviewer=reviewer,
    )
    return _to_review_read(review_row)


@router.get("/reviews", response_model=PaginatedResponse[ReviewRead])
def list_reviews(
    event_id: Optional[str] = Query(default=None),
    reviewer_id: Optional[int] = Query(default=None, ge=1),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    actor: User = Depends(require_permissions(Permissions.EVENTS_READ)),
    db: Session = Depends(get_db_session),
) -> PaginatedResponse[ReviewRead]:
    if event_id is not None:
        ev = EventRepository(db).get_by_id_or_event_id(event_id)
        if ev is not None:
            enforce_site_access(actor, ev.site_id)
    rows, total = ReviewRepository(db).list_reviews(
        event_id=event_id,
        reviewer_id=reviewer_id,
        allowed_sites=permitted_sites_for_user(actor),
        limit=limit,
        offset=offset,
    )
    return PaginatedResponse(items=[_to_review_read(r) for r in rows], total=total, limit=limit, offset=offset)


@router.get("/reviews/{review_id}", response_model=ReviewRead)
def get_review(
    review_id: int,
    actor: User = Depends(require_permissions(Permissions.EVENTS_READ)),
    db: Session = Depends(get_db_session),
) -> ReviewRead:
    row = ReviewRepository(db).get_by_id(review_id)
    if row is None:
        raise NotFoundError(f"Review {review_id} not found")
    ev = EventRepository(db).get_by_event_id(row.event_id)
    if ev is not None:
        enforce_site_access(actor, ev.site_id)
    return _to_review_read(row)
