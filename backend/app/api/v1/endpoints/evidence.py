"""Secure evidence metadata endpoints (strict RBAC, path validation, zero fabricated URLs)."""
from __future__ import annotations

from fastapi import APIRouter, Depends, status
from sqlalchemy.orm import Session

from ....core.config import Settings
from ....core.permissions import Permissions, get_app_settings, get_db_session, require_permissions
from ....models.auth import User
from ....schemas.surveillance import EvidenceMetadataCreate, EvidenceRead
from ....services.evidence_service import EvidenceService

router = APIRouter(tags=["Evidence"])


@router.get("/events/{event_identifier}/evidence", response_model=list[EvidenceRead])
def list_event_evidence(
    event_identifier: str,
    actor: User = Depends(require_permissions(Permissions.EVIDENCE_READ)),
    db: Session = Depends(get_db_session),
    settings: Settings = Depends(get_app_settings),
) -> list[EvidenceRead]:
    items = EvidenceService(db, settings).list_event_evidence(event_identifier, actor=actor)
    return [EvidenceRead(**item) for item in items]


@router.get("/evidence/{evidence_identifier}", response_model=EvidenceRead)
def get_evidence(
    evidence_identifier: str,
    actor: User = Depends(require_permissions(Permissions.EVIDENCE_READ)),
    db: Session = Depends(get_db_session),
    settings: Settings = Depends(get_app_settings),
) -> EvidenceRead:
    data = EvidenceService(db, settings).get_evidence(evidence_identifier, actor=actor)
    return EvidenceRead(**data)


@router.post("/evidence/metadata", response_model=EvidenceRead, status_code=status.HTTP_201_CREATED)
def register_evidence_metadata(
    payload: EvidenceMetadataCreate,
    actor: User = Depends(require_permissions(Permissions.EVIDENCE_WRITE)),
    db: Session = Depends(get_db_session),
    settings: Settings = Depends(get_app_settings),
) -> EvidenceRead:
    svc = EvidenceService(db, settings)
    row = svc.create_evidence_record(
        camera_id=payload.camera_id,
        recording_locator=payload.recording_locator,
        clip_interval=payload.clip_interval,
        event_id=payload.event_id,
        evidence_id=payload.evidence_id,
        status=payload.status,
        content_type=payload.content_type,
        expires_at=payload.expires_at,
        metadata=payload.metadata,
        actor=actor,
        commit=True,
    )
    return EvidenceRead(**svc.to_safe_response(row))
