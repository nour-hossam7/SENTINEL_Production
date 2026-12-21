"""Audit logging (append-only) and Transactional Outbox ORM models."""
from __future__ import annotations

from datetime import datetime
from typing import Any, Optional

from sqlalchemy import CheckConstraint, DateTime, ForeignKey, Index, Integer, JSON, String, Text, event
from sqlalchemy.orm import Mapped, mapped_column

from ..db.base import Base, TimestampMixin, utc_now


class AuditLogImmutabilityError(RuntimeError):
    """Raised if application code attempts to mutate or delete an append-only AuditLog row."""


class AuditLog(Base):
    """Append-only security and administrative audit log."""

    __tablename__ = "audit_logs"
    __table_args__ = (
        Index("ix_audit_logs_action_created", "action", "created_at"),
        Index("ix_audit_logs_resource", "resource_type", "resource_id"),
        Index("ix_audit_logs_correlation", "correlation_id"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    actor_id: Mapped[Optional[int]] = mapped_column(
        ForeignKey("users.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    actor_username: Mapped[str] = mapped_column(String(64), nullable=False, default="anonymous")
    action: Mapped[str] = mapped_column(String(100), nullable=False, index=True)
    resource_type: Mapped[str] = mapped_column(String(64), nullable=False)
    resource_id: Mapped[Optional[str]] = mapped_column(String(160), nullable=True)
    result: Mapped[str] = mapped_column(String(32), nullable=False, default="success")
    correlation_id: Mapped[str] = mapped_column(String(64), nullable=False, default="-")
    metadata_json: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False, index=True)


@event.listens_for(AuditLog, "before_update")
def _prevent_audit_log_update(_mapper, _connection, _target) -> None:
    raise AuditLogImmutabilityError("AuditLog entries are append-only and cannot be modified")


@event.listens_for(AuditLog, "before_delete")
def _prevent_audit_log_delete(_mapper, _connection, _target) -> None:
    raise AuditLogImmutabilityError("AuditLog entries are append-only and cannot be deleted")


class OutboxEvent(TimestampMixin, Base):
    """Transactional outbox record persisted atomically with domain mutations."""

    __tablename__ = "outbox_events"
    __table_args__ = (
        CheckConstraint(
            "status IN ('pending', 'processing', 'delivered', 'failed', 'dead_letter')",
            name="valid_outbox_status",
        ),
        Index("ix_outbox_status_next_attempt", "status", "next_attempt_at"),
        Index("ix_outbox_aggregate", "aggregate_type", "aggregate_id"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    idempotency_key: Mapped[str] = mapped_column(String(192), unique=True, nullable=False, index=True)
    aggregate_type: Mapped[str] = mapped_column(String(64), nullable=False)
    aggregate_id: Mapped[str] = mapped_column(String(160), nullable=False)
    event_type: Mapped[str] = mapped_column(String(100), nullable=False)
    payload_json: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="pending")
    attempts: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    max_attempts: Mapped[int] = mapped_column(Integer, nullable=False, default=5)
    next_attempt_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)
    last_error: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    correlation_id: Mapped[str] = mapped_column(String(64), nullable=False, default="-")
    delivered_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
