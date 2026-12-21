"""Repositories for append-only AuditLog and Transactional OutboxEvent records."""
from __future__ import annotations

from datetime import datetime
from typing import Optional

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from ..models.reliability import AuditLog, OutboxEvent


class AuditLogRepository:
    """Strictly append-only repository for AuditLog records (no update/delete methods)."""

    def __init__(self, db: Session):
        self.db = db

    def append(self, record: AuditLog) -> AuditLog:
        self.db.add(record)
        self.db.flush()
        return record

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
        base = select(AuditLog)
        count_q = select(func.count(AuditLog.id))
        if actor_id is not None:
            base = base.where(AuditLog.actor_id == actor_id)
            count_q = count_q.where(AuditLog.actor_id == actor_id)
        if action:
            base = base.where(AuditLog.action == action)
            count_q = count_q.where(AuditLog.action == action)
        if resource_type:
            base = base.where(AuditLog.resource_type == resource_type)
            count_q = count_q.where(AuditLog.resource_type == resource_type)
        if result:
            base = base.where(AuditLog.result == result)
            count_q = count_q.where(AuditLog.result == result)
        total = int(self.db.execute(count_q).scalar_one())
        items = list(
            self.db.execute(base.order_by(AuditLog.created_at.desc(), AuditLog.id.desc()).limit(limit).offset(offset))
            .scalars()
            .all()
        )
        return items, total


class OutboxRepository:
    def __init__(self, db: Session):
        self.db = db

    def get_by_idempotency_key(self, key: str) -> Optional[OutboxEvent]:
        return self.db.execute(select(OutboxEvent).where(OutboxEvent.idempotency_key == key)).scalar_one_or_none()

    def enqueue(self, record: OutboxEvent) -> tuple[OutboxEvent, bool]:
        existing = self.get_by_idempotency_key(record.idempotency_key)
        if existing is not None:
            return existing, False
        self.db.add(record)
        self.db.flush()
        return record, True

    def fetch_due_events(self, now: datetime, *, limit: int = 50) -> list[OutboxEvent]:
        stmt = (
            select(OutboxEvent)
            .where(
                OutboxEvent.status.in_(("pending", "failed")),
                OutboxEvent.next_attempt_at <= now,
            )
            .order_by(OutboxEvent.next_attempt_at.asc(), OutboxEvent.id.asc())
            .limit(limit)
        )
        return list(self.db.execute(stmt).scalars().all())

    def get_by_id(self, outbox_id: int) -> Optional[OutboxEvent]:
        return self.db.execute(select(OutboxEvent).where(OutboxEvent.id == outbox_id)).scalar_one_or_none()

    def list_events(self, *, status: Optional[str] = None, limit: int = 50, offset: int = 0) -> list[OutboxEvent]:
        stmt = select(OutboxEvent)
        if status:
            stmt = stmt.where(OutboxEvent.status == status)
        return list(self.db.execute(stmt.order_by(OutboxEvent.id.desc()).limit(limit).offset(offset)).scalars().all())

    def list_paginated(
        self,
        *,
        status: Optional[str] = None,
        limit: int = 50,
        offset: int = 0,
    ) -> tuple[list[OutboxEvent], int]:
        count_q = select(func.count(OutboxEvent.id))
        if status:
            count_q = count_q.where(OutboxEvent.status == status)
        total = int(self.db.execute(count_q).scalar_one())
        items = self.list_events(status=status, limit=limit, offset=offset)
        return items, total
