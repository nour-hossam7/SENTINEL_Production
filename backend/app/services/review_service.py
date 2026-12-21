"""Human-in-the-loop Event Review Service using Person 2 review-state normalization."""
from __future__ import annotations

from typing import Optional

from sqlalchemy.orm import Session

from multi_camera_intelligence.metadata import normalize_review_state, update_review_state

from ..core.config import Settings
from ..core.exceptions import DomainValidationError, NotFoundError
from ..core.logging import correlation_id_ctx
from ..core.permissions import enforce_site_access
from ..core.security import utcnow
from ..models.auth import User
from ..models.reliability import OutboxEvent
from ..models.surveillance import EventRecord, ReviewRecord
from ..repositories.reliability import OutboxRepository
from ..repositories.surveillance import EventRepository, ReviewRepository
from .audit_service import AuditService


class ReviewService:
    """Handles human review decisions atomically with audit logging and outbox publication."""

    def __init__(self, db: Session, settings: Settings):
        self.db = db
        self.settings = settings
        self.events = EventRepository(db)
        self.reviews = ReviewRepository(db)
        self.outbox = OutboxRepository(db)
        self.audit = AuditService(db)

    def submit_review(
        self,
        *,
        event_identifier: str,
        review_state: str,
        note: Optional[str],
        identity_verified: Optional[bool],
        reviewer: User,
    ) -> tuple[ReviewRecord, EventRecord]:
        event_row = self.events.get_by_id_or_event_id(event_identifier)
        if event_row is None:
            raise NotFoundError(f"Event '{event_identifier}' not found")
        enforce_site_access(reviewer, event_row.site_id)

        try:
            canonical_state = normalize_review_state(review_state)
        except ValueError as exc:
            raise DomainValidationError(str(exc)) from exc

        now = utcnow()
        previous_state = event_row.review_state

        # Reuse Person 2 audited review-state transition helper for metadata consistency.
        updated_dict = update_review_state(
            {"review_state": previous_state, "metadata": dict(event_row.metadata_json or {})},
            canonical_state,
            reviewer=reviewer.username,
            note=note,
            reviewed_at_unix=now.timestamp(),
        )
        event_row.review_state = updated_dict["review_state"]
        event_row.metadata_json = updated_dict["metadata"]
        if identity_verified is not None:
            event_row.identity_verified = bool(identity_verified)

        review_row = ReviewRecord(
            event_id=event_row.event_id,
            reviewer_id=reviewer.id,
            reviewer_username=reviewer.username,
            previous_state=previous_state,
            new_state=canonical_state,
            note=note,
            identity_verified_set=identity_verified,
            reviewed_at=now,
        )
        self.db.add(review_row)
        self.db.flush()

        outbox_row = OutboxEvent(
            idempotency_key=f"event.reviewed:{event_row.event_id}:{review_row.id}",
            aggregate_type="event",
            aggregate_id=event_row.event_id,
            event_type="sentinel.event.reviewed",
            payload_json={
                "event_id": event_row.event_id,
                "review_id": review_row.id,
                "previous_state": previous_state,
                "new_state": canonical_state,
                "reviewer": reviewer.username,
                "identity_verified": event_row.identity_verified,
            },
            status="pending",
            max_attempts=self.settings.outbox_max_attempts,
            correlation_id=correlation_id_ctx.get(),
        )
        self.outbox.enqueue(outbox_row)

        self.audit.record(
            action="event.review",
            resource_type="event",
            resource_id=event_row.event_id,
            result="success",
            actor=reviewer,
            metadata={
                "review_id": review_row.id,
                "previous_state": previous_state,
                "new_state": canonical_state,
                "identity_verified": event_row.identity_verified,
            },
        )
        self.db.commit()
        return review_row, event_row
