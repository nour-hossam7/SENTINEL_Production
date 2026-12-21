"""Transactional Outbox processor with exponential backoff, retries, and idempotent delivery."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Optional

from sqlalchemy.orm import Session

from ..core.config import Settings
from ..core.logging import get_logger
from ..core.security import utcnow
from ..models.reliability import OutboxEvent
from ..repositories.reliability import OutboxRepository

logger = get_logger("outbox")


OutboxDeliveryHandler = Callable[[OutboxEvent], None]


@dataclass(frozen=True)
class OutboxBatchSummary:
    fetched: int
    delivered: int
    retried: int
    dead_lettered: int
    skipped_duplicates: int


def default_logging_delivery_handler(event: OutboxEvent) -> None:
    """Safe default downstream handler when no external message broker is connected."""
    logger.info(
        "Outbox delivered %s (%s)",
        event.event_type,
        event.idempotency_key,
        extra={
            "correlation_id": event.correlation_id,
            "extra_data": {
                "outbox_id": event.id,
                "aggregate_type": event.aggregate_type,
                "aggregate_id": event.aggregate_id,
                "event_type": event.event_type,
            },
        },
    )


class OutboxProcessor:
    """Processes due OutboxEvent rows reliably with exponential backoff and idempotency guards."""

    def __init__(
        self,
        db: Session,
        settings: Settings,
        handler: Optional[OutboxDeliveryHandler] = None,
        delivered_keys: Optional[set[str]] = None,
    ):
        self.db = db
        self.settings = settings
        self.repo = OutboxRepository(db)
        self.handler = handler or default_logging_delivery_handler
        # Optional consumer-side idempotency ledger to verify duplicate-delivery protection.
        self._delivered_keys = delivered_keys if delivered_keys is not None else set()

    def compute_backoff_seconds(self, attempts: int) -> float:
        exponent = max(0, int(attempts) - 1)
        return float(self.settings.outbox_base_backoff_seconds) * (2 ** exponent)

    def process_due_batch(self, *, now: Optional[datetime] = None, batch_size: Optional[int] = None) -> OutboxBatchSummary:
        current_time = now or utcnow()
        limit = batch_size or self.settings.outbox_batch_size
        due = self.repo.fetch_due_events(current_time, limit=limit)

        delivered = 0
        retried = 0
        dead_lettered = 0
        skipped_duplicates = 0

        for item in due:
            if item.status == "delivered":
                skipped_duplicates += 1
                continue

            # Idempotent downstream guard: if consumer ledger already processed key, mark delivered once.
            if item.idempotency_key in self._delivered_keys:
                item.status = "delivered"
                item.delivered_at = current_time
                item.last_error = None
                skipped_duplicates += 1
                self.db.commit()
                continue

            item.status = "processing"
            item.attempts += 1
            self.db.commit()

            try:
                self.handler(item)
            except Exception as exc:
                err_text = f"{type(exc).__name__}: {str(exc)[:300]}"
                item.last_error = err_text
                if item.attempts >= item.max_attempts:
                    item.status = "dead_letter"
                    dead_lettered += 1
                    logger.error(
                        "Outbox event dead-lettered after %d attempts: %s",
                        item.attempts,
                        item.idempotency_key,
                        extra={
                            "correlation_id": item.correlation_id,
                            "extra_data": {"outbox_id": item.id, "error": err_text},
                        },
                    )
                else:
                    delay_sec = self.compute_backoff_seconds(item.attempts)
                    item.status = "failed"
                    item.next_attempt_at = current_time + timedelta(seconds=delay_sec)
                    retried += 1
                    logger.warning(
                        "Outbox delivery failed (attempt %d/%d); retry in %.1fs: %s",
                        item.attempts,
                        item.max_attempts,
                        delay_sec,
                        item.idempotency_key,
                        extra={
                            "correlation_id": item.correlation_id,
                            "extra_data": {"outbox_id": item.id, "error": err_text, "delay_sec": delay_sec},
                        },
                    )
                self.db.commit()
                continue

            self._delivered_keys.add(item.idempotency_key)
            item.status = "delivered"
            item.delivered_at = current_time
            item.last_error = None
            delivered += 1
            self.db.commit()

        return OutboxBatchSummary(
            fetched=len(due),
            delivered=delivered,
            retried=retried,
            dead_lettered=dead_lettered,
            skipped_duplicates=skipped_duplicates,
        )
