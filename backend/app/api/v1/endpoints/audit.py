"""Append-only Audit Log query endpoint (Admin RBAC protected; no write/delete endpoints)."""
from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from ....core.permissions import Permissions, get_db_session, require_permissions
from ....models.auth import User
from ....models.reliability import AuditLog
from ....schemas.common import PaginatedResponse
from ....schemas.surveillance import AuditLogRead
from ....services.audit_service import AuditService

router = APIRouter(prefix="/audit-logs", tags=["Audit"])


def _to_audit_read(row: AuditLog) -> AuditLogRead:
    return AuditLogRead(
        id=row.id,
        actor_id=row.actor_id,
        actor_username=row.actor_username,
        action=row.action,
        resource_type=row.resource_type,
        resource_id=row.resource_id,
        result=row.result,
        correlation_id=row.correlation_id,
        metadata=dict(row.metadata_json or {}),
        created_at=row.created_at,
    )


@router.get("", response_model=PaginatedResponse[AuditLogRead])
def list_audit_logs(
    actor_id: Optional[int] = Query(default=None, ge=1),
    action: Optional[str] = Query(default=None),
    resource_type: Optional[str] = Query(default=None),
    result: Optional[str] = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    _actor: User = Depends(require_permissions(Permissions.AUDIT_READ)),
    db: Session = Depends(get_db_session),
) -> PaginatedResponse[AuditLogRead]:
    rows, total = AuditService(db).list_logs(
        actor_id=actor_id,
        action=action,
        resource_type=resource_type,
        result=result,
        limit=limit,
        offset=offset,
    )
    return PaginatedResponse(items=[_to_audit_read(r) for r in rows], total=total, limit=limit, offset=offset)
