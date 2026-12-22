"""Policy-driven Data Retention & Audited Purge Service (Technical Plan p. 8).

Invariants:
- Dry-run by default (`dry_run=True`); explicit execution required to delete rows.
- Never mutates or deletes append-only `audit_logs`.
- Respects `metadata_json["legal_hold"] == True` on cases and their linked events/evidence.
- Records an immutable `retention.purge` audit event for every dry-run or execution.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any, Optional

from sqlalchemy import delete, select
from sqlalchemy.orm import Session, selectinload

from ..core.security import utcnow
from ..models.auth import PasswordResetToken, RefreshTokenSession, User
from ..models.surveillance import (
    CaseEventLink,
    CaseRecord,
    EventRecord,
    EvidenceRecord,
    TrackingObservationRecord,
)
from .audit_service import AuditService


def _parse_iso_utc(raw: Optional[str]) -> Optional[datetime]:
    if not raw:
        return None
    try:
        dt = datetime.fromisoformat(str(raw).strip().replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt
    except ValueError:
        return None


class RetentionService:
    """Enforces configurable TTL / retention deletion across database tables."""

    def __init__(self, db: Session):
        self.db = db
        self.audit = AuditService(db)

    def _legal_hold_event_ids(self) -> set[str]:
        cases = list(
            self.db.execute(select(CaseRecord).options(selectinload(CaseRecord.event_links))).scalars().all()
        )
        held: set[str] = set()
        for case in cases:
            if isinstance(case.metadata_json, dict) and case.metadata_json.get("legal_hold") is True:
                for link in case.event_links:
                    held.add(link.event_id)
        return held

    def run_purge(
        self,
        *,
        event_retention_days: int = 30,
        observation_retention_days: int = 7,
        purge_expired_tokens: bool = True,
        purge_expired_evidence: bool = True,
        dry_run: bool = True,
        actor: Optional[User] = None,
    ) -> dict[str, Any]:
        now = utcnow()
        event_cutoff = now - timedelta(days=max(1, int(event_retention_days)))
        obs_cutoff = now - timedelta(days=max(1, int(observation_retention_days)))
        held_event_ids = self._legal_hold_event_ids()

        # 1. Expired refresh & password reset tokens
        expired_refresh_ids: list[int] = []
        expired_reset_ids: list[int] = []
        if purge_expired_tokens:
            for row in self.db.execute(select(RefreshTokenSession)).scalars().all():
                exp = row.expires_at
                if exp.tzinfo is None:
                    exp = exp.replace(tzinfo=timezone.utc)
                if exp <= now or row.revoked_at is not None:
                    expired_refresh_ids.append(row.id)
            for row in self.db.execute(select(PasswordResetToken)).scalars().all():
                exp = row.expires_at
                if exp.tzinfo is None:
                    exp = exp.replace(tzinfo=timezone.utc)
                if exp <= now or row.used_at is not None:
                    expired_reset_ids.append(row.id)

        # 2. Expired evidence records (skip legal-hold events)
        expired_evidence_ids: list[int] = []
        if purge_expired_evidence:
            for evd in self.db.execute(select(EvidenceRecord)).scalars().all():
                if evd.event_id and evd.event_id in held_event_ids:
                    continue
                exp = _parse_iso_utc(evd.expires_at)
                if evd.status == "expired" or (exp is not None and exp <= now):
                    expired_evidence_ids.append(evd.id)

        # 3. Aged events outside legal hold
        aged_event_ids: list[str] = []
        for ev in self.db.execute(select(EventRecord)).scalars().all():
            if ev.event_id in held_event_ids:
                continue
            created = ev.created_at
            if created.tzinfo is None:
                created = created.replace(tzinfo=timezone.utc)
            if created <= event_cutoff:
                aged_event_ids.append(ev.event_id)

        # 4. Aged raw observations
        aged_obs_ids: list[int] = []
        for obs in self.db.execute(select(TrackingObservationRecord)).scalars().all():
            created = obs.created_at
            if created.tzinfo is None:
                created = created.replace(tzinfo=timezone.utc)
            if created <= obs_cutoff:
                aged_obs_ids.append(obs.id)

        counts = {
            "refresh_token_sessions": len(expired_refresh_ids),
            "password_reset_tokens": len(expired_reset_ids),
            "evidence": len(expired_evidence_ids),
            "events": len(aged_event_ids),
            "tracking_observations": len(aged_obs_ids),
            "audit_logs_deleted": 0,  # invariant: append-only
            "legal_hold_events_protected": len(held_event_ids),
        }

        if not dry_run:
            if expired_refresh_ids:
                self.db.execute(delete(RefreshTokenSession).where(RefreshTokenSession.id.in_(expired_refresh_ids)))
            if expired_reset_ids:
                self.db.execute(delete(PasswordResetToken).where(PasswordResetToken.id.in_(expired_reset_ids)))
            if expired_evidence_ids:
                self.db.execute(delete(EvidenceRecord).where(EvidenceRecord.id.in_(expired_evidence_ids)))
            if aged_event_ids:
                self.db.execute(delete(CaseEventLink).where(CaseEventLink.event_id.in_(aged_event_ids)))
                self.db.execute(delete(EventRecord).where(EventRecord.event_id.in_(aged_event_ids)))
            if aged_obs_ids:
                self.db.execute(delete(TrackingObservationRecord).where(TrackingObservationRecord.id.in_(aged_obs_ids)))

        self.audit.record(
            action="retention.purge",
            resource_type="system",
            resource_id="retention_policy",
            result="success",
            actor=actor,
            metadata={
                "dry_run": bool(dry_run),
                "event_retention_days": int(event_retention_days),
                "observation_retention_days": int(observation_retention_days),
                "counts": counts,
            },
            commit=True,
        )

        return {
            "dry_run": bool(dry_run),
            "executed_at": now.isoformat(),
            "event_retention_days": int(event_retention_days),
            "observation_retention_days": int(observation_retention_days),
            "counts": counts,
        }
