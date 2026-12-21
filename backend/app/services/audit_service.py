"""Append-only security and administrative audit logging service."""
from __future__ import annotations

from typing import Any, Optional

from sqlalchemy.orm import Session

from ..core.logging import correlation_id_ctx, get_logger, sanitize_value
from ..models.auth import User
from ..models.reliability import AuditLog
from ..repositories.reliability import AuditLogRepository

logger = get_logger("audit")


class AuditService:
    """Writes sanitized, append-only AuditLog records."""

    def __init__(self, db: Session):
        self.db = db
        self.repo = AuditLogRepository(db)

    def record(
        self,
        *,
        action: str,
        resource_type: str,
        resource_id: Optional[str] = None,
        result: str = "success",
        actor: Optional[User] = None,
        actor_username: Optional[str] = None,
        metadata: Optional[dict[str, Any]] = None,
        commit: bool = False,
    ) -> AuditLog:
        safe_meta = sanitize_value(dict(metadata or {}))
        entry = AuditLog(
            actor_id=actor.id if actor is not None else None,
            actor_username=(actor.username if actor is not None else (actor_username or "anonymous")),
            action=action,
            resource_type=resource_type,
            resource_id=str(resource_id) if resource_id is not None else None,
            result=result,
            correlation_id=correlation_id_ctx.get(),
            metadata_json=safe_meta,
        )
        self.repo.append(entry)
        if commit:
            self.db.commit()
        logger.info(
            "audit %s %s:%s -> %s",
            action,
            resource_type,
            entry.resource_id or "-",
            result,
            extra={
                "extra_data": {
                    "actor": entry.actor_username,
                    "action": action,
                    "resource_type": resource_type,
                    "resource_id": entry.resource_id,
                    "result": result,
                }
            },
        )
        return entry

    def list_logs(
        self,
        *,
        actor_id: Optional[int] = None,
        action: Optional[str] = None,
        resource_type: Optional[str] = None,
        result: Optional[str] = None,
        limit: int = 50,
        offset: int = 0,
    ) -> tuple[list[AuditLog], int]:
        return self.repo.list_logs(
            actor_id=actor_id,
            action=action,
            resource_type=resource_type,
            result=result,
            limit=limit,
            offset=offset,
        )
