"""Site-scoped Investigation / Review Case endpoints (/api/v1/cases)."""
from __future__ import annotations

from typing import Optional
import uuid

from fastapi import APIRouter, Depends, Query, status
from sqlalchemy.orm import Session

from ....core.exceptions import DomainValidationError, NotFoundError
from ....core.logging import sanitize_value
from ....core.permissions import (
    Permissions,
    enforce_site_access,
    get_db_session,
    permitted_sites_for_user,
    require_permissions,
)
from ....models.auth import User
from ....models.surveillance import CaseEventLink, CaseRecord
from ....repositories.surveillance import CaseRepository, EventRepository
from ....repositories.users import UserRepository
from ....schemas.common import PaginatedResponse
from ....schemas.surveillance import CaseCreateRequest, CaseRead, CaseUpdateRequest
from ....services.audit_service import AuditService

router = APIRouter(prefix="/cases", tags=["Cases"])


def _to_case_read(row: CaseRecord) -> CaseRead:
    return CaseRead(
        id=row.id,
        case_id=row.case_id,
        title=row.title,
        description=row.description,
        site_id=row.site_id,
        status=row.status,
        priority=row.priority,
        assigned_to_id=row.assigned_to_id,
        created_by_id=row.created_by_id,
        event_ids=sorted(link.event_id for link in row.event_links),
        metadata=dict(row.metadata_json or {}),
        created_at=row.created_at,
        updated_at=row.updated_at,
    )


@router.post("", response_model=CaseRead, status_code=status.HTTP_201_CREATED)
def create_case(
    payload: CaseCreateRequest,
    actor: User = Depends(require_permissions(Permissions.CASES_WRITE)),
    db: Session = Depends(get_db_session),
) -> CaseRead:
    enforce_site_access(actor, payload.site_id)
    if payload.assigned_to_id is not None and UserRepository(db).get_by_id(payload.assigned_to_id) is None:
        raise NotFoundError(f"Assigned user {payload.assigned_to_id} not found")

    event_repo = EventRepository(db)
    validated_events: list[str] = []
    for raw_ev_id in dict.fromkeys(payload.event_ids):
        ev = event_repo.get_by_id_or_event_id(raw_ev_id)
        if ev is None:
            raise NotFoundError(f"Event '{raw_ev_id}' not found")
        if ev.site_id != payload.site_id:
            raise DomainValidationError(
                f"Event '{ev.event_id}' belongs to site '{ev.site_id}', not case site '{payload.site_id}'"
            )
        enforce_site_access(actor, ev.site_id)
        validated_events.append(ev.event_id)

    case_id = f"case-{uuid.uuid4().hex[:16]}"
    case_row = CaseRecord(
        case_id=case_id,
        title=payload.title.strip(),
        description=payload.description,
        site_id=payload.site_id.strip(),
        status="open",
        priority=payload.priority,
        assigned_to_id=payload.assigned_to_id,
        created_by_id=actor.id,
        metadata_json=sanitize_value(dict(payload.metadata or {})),
    )
    CaseRepository(db).add(case_row)
    for ev_id in validated_events:
        db.add(CaseEventLink(case_id=case_row.case_id, event_id=ev_id, linked_by_id=actor.id))
    db.flush()

    AuditService(db).record(
        action="case.create",
        resource_type="case",
        resource_id=case_row.case_id,
        result="success",
        actor=actor,
        metadata={"site_id": case_row.site_id, "priority": case_row.priority, "linked_events": len(validated_events)},
    )
    db.commit()
    db.refresh(case_row)
    return _to_case_read(case_row)


@router.get("", response_model=PaginatedResponse[CaseRead])
def list_cases(
    site_id: Optional[str] = Query(default=None),
    status_filter: Optional[str] = Query(default=None, alias="status"),
    priority: Optional[str] = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    actor: User = Depends(require_permissions(Permissions.CASES_READ)),
    db: Session = Depends(get_db_session),
) -> PaginatedResponse[CaseRead]:
    if site_id is not None:
        enforce_site_access(actor, site_id)
    allowed_sites = permitted_sites_for_user(actor)
    rows, total = CaseRepository(db).list_cases(
        site_id=site_id,
        allowed_sites=allowed_sites,
        status=status_filter,
        priority=priority,
        limit=limit,
        offset=offset,
    )
    return PaginatedResponse(items=[_to_case_read(r) for r in rows], total=total, limit=limit, offset=offset)


@router.get("/{case_identifier}", response_model=CaseRead)
def get_case(
    case_identifier: str,
    actor: User = Depends(require_permissions(Permissions.CASES_READ)),
    db: Session = Depends(get_db_session),
) -> CaseRead:
    row = CaseRepository(db).get_by_id_or_case_id(case_identifier)
    if row is None:
        raise NotFoundError(f"Case '{case_identifier}' not found")
    enforce_site_access(actor, row.site_id)
    return _to_case_read(row)


@router.patch("/{case_identifier}", response_model=CaseRead)
def update_case(
    case_identifier: str,
    payload: CaseUpdateRequest,
    actor: User = Depends(require_permissions(Permissions.CASES_WRITE)),
    db: Session = Depends(get_db_session),
) -> CaseRead:
    row = CaseRepository(db).get_by_id_or_case_id(case_identifier)
    if row is None:
        raise NotFoundError(f"Case '{case_identifier}' not found")
    enforce_site_access(actor, row.site_id)

    changed: list[str] = []
    if payload.title is not None:
        row.title = payload.title.strip()
        changed.append("title")
    if payload.description is not None:
        row.description = payload.description
        changed.append("description")
    if payload.status is not None:
        row.status = payload.status
        changed.append("status")
    if payload.priority is not None:
        row.priority = payload.priority
        changed.append("priority")
    if payload.assigned_to_id is not None:
        if UserRepository(db).get_by_id(payload.assigned_to_id) is None:
            raise NotFoundError(f"Assigned user {payload.assigned_to_id} not found")
        row.assigned_to_id = payload.assigned_to_id
        changed.append("assigned_to_id")
    if payload.metadata is not None:
        row.metadata_json = sanitize_value(dict(payload.metadata))
        changed.append("metadata")

    AuditService(db).record(
        action="case.update",
        resource_type="case",
        resource_id=row.case_id,
        result="success",
        actor=actor,
        metadata={"site_id": row.site_id, "changed_fields": changed},
    )
    db.commit()
    db.refresh(row)
    return _to_case_read(row)


@router.post("/{case_identifier}/events/{event_identifier}", response_model=CaseRead)
def link_event_to_case(
    case_identifier: str,
    event_identifier: str,
    actor: User = Depends(require_permissions(Permissions.CASES_WRITE)),
    db: Session = Depends(get_db_session),
) -> CaseRead:
    case_row = CaseRepository(db).get_by_id_or_case_id(case_identifier)
    if case_row is None:
        raise NotFoundError(f"Case '{case_identifier}' not found")
    enforce_site_access(actor, case_row.site_id)

    ev_row = EventRepository(db).get_by_id_or_event_id(event_identifier)
    if ev_row is None:
        raise NotFoundError(f"Event '{event_identifier}' not found")
    enforce_site_access(actor, ev_row.site_id)
    if ev_row.site_id != case_row.site_id:
        raise DomainValidationError(
            f"Cannot link event from site '{ev_row.site_id}' into case for site '{case_row.site_id}'"
        )

    existing_ids = {link.event_id for link in case_row.event_links}
    if ev_row.event_id not in existing_ids:
        db.add(CaseEventLink(case_id=case_row.case_id, event_id=ev_row.event_id, linked_by_id=actor.id))
        AuditService(db).record(
            action="case.link_event",
            resource_type="case",
            resource_id=case_row.case_id,
            result="success",
            actor=actor,
            metadata={"site_id": case_row.site_id, "event_id": ev_row.event_id},
        )
        db.commit()
        db.refresh(case_row)
    return _to_case_read(case_row)
