"""System Governance endpoints: audited data retention purge and privacy-safe assistant telemetry."""
from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends, status
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from ....core.permissions import Permissions, enforce_site_access, get_db_session, require_permissions
from ....models.auth import User
from ....repositories.surveillance import CaseRepository
from ....services.audit_service import AuditService
from ....services.retention_service import RetentionService

router = APIRouter(prefix="/system", tags=["System Governance"])


class RetentionPurgeRequest(BaseModel):
    event_retention_days: int = Field(default=30, ge=1, le=3650)
    observation_retention_days: int = Field(default=7, ge=1, le=365)
    purge_expired_tokens: bool = True
    purge_expired_evidence: bool = True
    dry_run: bool = True


class AssistantAuditRequest(BaseModel):
    """Privacy-safe assistant telemetry (excludes raw prompts and full answers per Plan p. 11)."""

    case_id: Optional[str] = Field(default=None, max_length=128)
    status: str = Field(min_length=1, max_length=32)
    language: str = Field(default="en", max_length=16)
    retrieval_mode: str = Field(default="hybrid", max_length=32)
    source_ids: list[str] = Field(default_factory=list, max_length=50)
    model_version: str = Field(default="unknown", max_length=128)
    index_version: str = Field(default="unknown", max_length=128)
    latency_ms: float = Field(default=0.0, ge=0.0)
    abstention_reason: Optional[str] = Field(default=None, max_length=128)


@router.post("/retention/run")
def run_data_retention_purge(
    payload: RetentionPurgeRequest,
    actor: User = Depends(require_permissions(Permissions.SYSTEM_MANAGE)),
    db: Session = Depends(get_db_session),
) -> dict:
    return RetentionService(db).run_purge(
        event_retention_days=payload.event_retention_days,
        observation_retention_days=payload.observation_retention_days,
        purge_expired_tokens=payload.purge_expired_tokens,
        purge_expired_evidence=payload.purge_expired_evidence,
        dry_run=payload.dry_run,
        actor=actor,
    )


@router.post("/assistant-audit", status_code=status.HTTP_201_CREATED)
def record_assistant_query_audit(
    payload: AssistantAuditRequest,
    actor: User = Depends(require_permissions(Permissions.CASES_READ)),
    db: Session = Depends(get_db_session),
) -> dict:
    """Record read-only assistant access telemetry without persisting raw prompts or full answers."""
    if payload.case_id:
        case_row = CaseRepository(db).get_by_id_or_case_id(payload.case_id)
        if case_row is not None:
            enforce_site_access(actor, case_row.site_id)

    entry = AuditService(db).record(
        action="assistant.query",
        resource_type="case",
        resource_id=payload.case_id or "sop_only",
        result="success" if payload.status in ("answered", "partial", "abstained") else "failure",
        actor=actor,
        metadata={
            "status": payload.status,
            "language": payload.language,
            "retrieval_mode": payload.retrieval_mode,
            "source_ids": list(payload.source_ids)[:50],
            "model_version": payload.model_version,
            "index_version": payload.index_version,
            "latency_ms": round(float(payload.latency_ms), 2),
            "abstention_reason": payload.abstention_reason,
        },
        commit=True,
    )
    return {"audit_id": entry.id, "action": entry.action, "recorded": True}
