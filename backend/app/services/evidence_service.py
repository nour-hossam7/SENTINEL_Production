"""Secure Evidence Metadata Management and Storage Adapter Interface.

Invariants:
- Never fabricates playable URLs.
- Explicitly reports unavailable evidence when ``status == "unavailable"`` or storage lacks media.
- Strictly validates storage paths and rejects path traversal or root escapes.
- Never exposes internal host filesystem paths in API responses.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path, PurePosixPath
import re
from typing import Any, Optional

from sqlalchemy.orm import Session

from multi_camera_intelligence.metadata import VALID_EVIDENCE_STATUSES, make_evidence_id

from ..core.config import Settings
from ..core.exceptions import ConflictError, DomainValidationError, NotFoundError
from ..core.logging import sanitize_value
from ..models.auth import User
from ..models.surveillance import EvidenceRecord
from ..repositories.surveillance import EventRepository, EvidenceRepository
from .audit_service import AuditService


_WINDOWS_DRIVE_RE = re.compile(r"^[a-zA-Z]:")
_SCHEME_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*://")


def validate_safe_storage_key(raw_locator: Optional[str]) -> str:
    """Validate and normalize a relative evidence storage key; reject traversal or OS paths."""
    raw = str(raw_locator or "").strip()
    if not raw:
        return ""
    if "\x00" in raw:
        raise DomainValidationError("Evidence path contains invalid null byte")
    if _SCHEME_RE.match(raw):
        raise DomainValidationError("Raw URLs are not permitted as local evidence storage keys")
    if _WINDOWS_DRIVE_RE.match(raw) or raw.startswith("/") or raw.startswith("\\"):
        raise DomainValidationError("Absolute filesystem paths are not permitted for evidence locators")
    normalized = raw.replace("\\", "/")
    parts = PurePosixPath(normalized).parts
    if not parts or any(part in ("..", ".", "") for part in parts):
        raise DomainValidationError("Path traversal segments are not permitted in evidence locators")
    return "/".join(parts)


class EvidenceStorageAdapter(ABC):
    """Abstract storage adapter allowing local read-only or future object/VMS stores."""

    @abstractmethod
    def exists(self, storage_key: str) -> bool:
        """Return True only if the validated storage object actually exists."""


class LocalReadOnlyEvidenceStorage(EvidenceStorageAdapter):
    """Confines evidence lookups strictly inside a configured root directory."""

    def __init__(self, root_dir: str | Path):
        self.root = Path(root_dir).resolve()

    def resolve_safe_path(self, storage_key: str) -> Optional[Path]:
        clean_key = validate_safe_storage_key(storage_key)
        if not clean_key:
            return None
        candidate = (self.root / clean_key).resolve()
        try:
            candidate.relative_to(self.root)
        except ValueError as exc:
            raise DomainValidationError("Resolved evidence path escapes storage root") from exc
        return candidate

    def exists(self, storage_key: str) -> bool:
        resolved = self.resolve_safe_path(storage_key)
        return bool(resolved is not None and resolved.is_file())


class EvidenceService:
    """Manages evidence metadata lifecycle, availability reporting, and audited access."""

    def __init__(
        self,
        db: Session,
        settings: Settings,
        storage: Optional[EvidenceStorageAdapter] = None,
    ):
        self.db = db
        self.settings = settings
        self.repo = EvidenceRepository(db)
        self.events = EventRepository(db)
        self.audit = AuditService(db)
        self.storage = storage or LocalReadOnlyEvidenceStorage(settings.evidence_storage_root)

    def create_evidence_record(
        self,
        *,
        camera_id: str,
        recording_locator: Optional[str],
        clip_interval: dict[str, Any],
        event_id: Optional[str] = None,
        evidence_id: Optional[str] = None,
        status: Optional[str] = None,
        content_type: str = "video/mp4",
        expires_at: Optional[str] = None,
        metadata: Optional[dict[str, Any]] = None,
        actor: Optional[User] = None,
        commit: bool = True,
    ) -> EvidenceRecord:
        if event_id is not None and self.events.get_by_event_id(event_id) is None:
            raise NotFoundError(f"Event '{event_id}' not found")

        storage_key = validate_safe_storage_key(recording_locator)
        if status is not None and status not in VALID_EVIDENCE_STATUSES:
            raise DomainValidationError(
                f"Invalid evidence status '{status}'; expected one of {sorted(VALID_EVIDENCE_STATUSES)}"
            )

        # Never mark empty locators as available.
        if not storage_key:
            effective_status = "unavailable" if status in (None, "available") else status
        else:
            effective_status = status or ("available" if self.storage.exists(storage_key) else "unavailable")

        start_sec = float(clip_interval.get("start_sec", 0.0) or 0.0)
        end_sec = float(clip_interval.get("end_sec", start_sec) or start_sec)
        evd_id = (evidence_id or "").strip() or make_evidence_id(
            camera_id,
            storage_key or "unavailable",
            start_sec,
            end_sec,
        )

        existing = self.repo.get_by_evidence_id(evd_id)
        if existing is not None:
            if commit:
                raise ConflictError(f"Evidence '{evd_id}' already exists")
            return existing

        row = EvidenceRecord(
            evidence_id=evd_id,
            event_id=event_id,
            camera_id=camera_id,
            storage_key=storage_key,
            clip_interval=sanitize_value(dict(clip_interval or {})),
            status=effective_status,
            content_type=content_type or "video/mp4",
            expires_at=expires_at,
            metadata_json=sanitize_value(dict(metadata or {})),
        )
        self.db.add(row)
        self.db.flush()
        self.audit.record(
            action="evidence.register",
            resource_type="evidence",
            resource_id=row.evidence_id,
            result="success",
            actor=actor,
            metadata={"camera_id": camera_id, "event_id": event_id, "status": effective_status},
        )
        if commit:
            self.db.commit()
        return row

    @staticmethod
    def _is_expired(expires_at: Optional[str]) -> bool:
        if not expires_at:
            return False
        from datetime import datetime, timezone

        try:
            raw = str(expires_at).strip().replace("Z", "+00:00")
            dt = datetime.fromisoformat(raw)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt <= datetime.now(timezone.utc)
        except ValueError:
            return False

    def to_safe_response(self, row: EvidenceRecord) -> dict[str, Any]:
        """Serialize EvidenceRecord without leaking filesystem paths or fabricating URLs."""
        backing_exists = False
        if row.storage_key:
            try:
                backing_exists = self.storage.exists(row.storage_key)
            except DomainValidationError:
                backing_exists = False

        if row.status == "expired" or self._is_expired(row.expires_at):
            effective_status = "expired"
            available = False
            playback_ref = None
            reason = "evidence_expired"
        elif row.status == "unavailable" or not row.storage_key:
            effective_status = "unavailable"
            available = False
            playback_ref = None
            reason = "no_recording_available"
        elif row.status == "pending":
            effective_status = "pending"
            available = False
            playback_ref = None
            reason = "clip_export_pending"
        elif not backing_exists:
            # Never claim available or fabricate a playback URL if media is absent.
            effective_status = "unavailable"
            available = False
            playback_ref = None
            reason = "media_file_not_found_in_storage"
        else:
            effective_status = "available"
            available = True
            playback_ref = f"{self.settings.api_prefix}/evidence/{row.evidence_id}"
            reason = None

        return {
            "id": row.id,
            "evidence_id": row.evidence_id,
            "event_id": row.event_id,
            "camera_id": row.camera_id,
            "status": effective_status,
            "available": available,
            "clip_interval": dict(row.clip_interval or {}),
            "content_type": row.content_type,
            "expires_at": row.expires_at,
            "playback_reference": playback_ref,
            "unavailability_reason": reason,
            "metadata": dict(row.metadata_json or {}),
            "created_at": row.created_at,
        }

    def get_evidence(self, identifier: str, *, actor: User) -> dict[str, Any]:
        from ..core.permissions import enforce_site_access

        row = self.repo.get_by_id_or_evidence_id(identifier)
        if row is None:
            raise NotFoundError(f"Evidence '{identifier}' not found")
        if row.event_id:
            ev = self.events.get_by_event_id(row.event_id)
            if ev is not None:
                enforce_site_access(actor, ev.site_id)
        payload = self.to_safe_response(row)
        self.audit.record(
            action="evidence.access",
            resource_type="evidence",
            resource_id=row.evidence_id,
            result="success",
            actor=actor,
            metadata={"camera_id": row.camera_id, "available": payload["available"], "status": payload["status"]},
            commit=True,
        )
        return payload

    def list_event_evidence(self, event_identifier: str, *, actor: User) -> list[dict[str, Any]]:
        from ..core.permissions import enforce_site_access

        ev = self.events.get_by_id_or_event_id(event_identifier)
        if ev is None:
            raise NotFoundError(f"Event '{event_identifier}' not found")
        enforce_site_access(actor, ev.site_id)
        rows = self.repo.list_for_event(ev.event_id)
        results = [self.to_safe_response(r) for r in rows]
        self.audit.record(
            action="evidence.list_for_event",
            resource_type="event",
            resource_id=ev.event_id,
            result="success",
            actor=actor,
            metadata={"count": len(results)},
            commit=True,
        )
        return results
