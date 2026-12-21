"""Transactional Outbox visibility and audited replay endpoints (Admin/system:manage)."""
from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from ....core.exceptions import DomainValidationError, NotFoundError
from ....core.permissions import Permissions, get_db_session, require_permissions
from ....core.security import utcnow
from ....models.auth import User
from ....models.reliability import OutboxEvent
from ....repositories.reliability import OutboxRepository
from ....schemas.common import PaginatedResponse
from ....schemas.surveillance import OutboxEventRead
from ....services.audit_service import AuditService

router = APIRouter(prefix="/outbox", tags=["Outbox"])


def _to_outbox_read(row: OutboxEvent) -> OutboxEventRead:
    return OutboxEventRead(
        id=row.id,
        idempotency_key=row.idempotency_key,
        aggregate_type=row.aggregate_type,
        aggregate_id=row.aggregate_id,
        event_type=row.event_type,
        status=row.status,
        attempts=row.attempts,
        max_attempts=row.max_attempts,
        next_attempt_at=row.next_attempt_at,
        last_error=row.last_error,
        correlation_id=row.correlation_id,
        delivered_at=row.delivered_at,
        created_at=row.created_at,
        updated_at=row.updated_at,
    )


@router.get("", response_model=PaginatedResponse[OutboxEventRead])
def list_outbox_events(
    status_filter: Optional[str] = Query(default=None, alias="status"),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    _actor: User = Depends(require_permissions(Permissions.SYSTEM_MANAGE)),
    db: Session = Depends(get_db_session),
) -> PaginatedResponse[OutboxEventRead]:
    rows, total = OutboxRepository(db).list_paginated(status=status_filter, limit=limit, offset=offset)
    return PaginatedResponse(items=[_to_outbox_read(r) for r in rows], total=total, limit=limit, offset=offset)


@router.post("/{outbox_id}/replay", response_model=OutboxEventRead)
def replay_outbox_event(
    outbox_id: int,
    actor: User = Depends(require_permissions(Permissions.SYSTEM_MANAGE)),
    db: Session = Depends(get_db_session),
) -> OutboxEventRead:
    """Safely re-queue a failed or dead-lettered outbox record for bounded retry delivery."""
    repo = OutboxRepository(db)
    row = repo.get_by_id(outbox_id)
    if row is None:
        raise NotFoundError(f"Outbox event {outbox_id} not found")
    if row.status not in ("failed", "dead_letter"):
        raise DomainValidationError(
            f"Only 'failed' or 'dead_letter' outbox events can be replayed (current status: '{row.status}')"
        )

    previous_status = row.status
    row.status = "pending"
    row.attempts = 0
    row.next_attempt_at = utcnow()
    row.last_error = None

    AuditService(db).record(
        action="outbox.replay",
        resource_type="outbox_event",
        resource_id=str(row.id),
        result="success",
        actor=actor,
        metadata={
            "idempotency_key": row.idempotency_key,
            "previous_status": previous_status,
            "aggregate_id": row.aggregate_id,
        },
    )
    db.commit()
    return _to_outbox_read(row)
