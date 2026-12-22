"""Camera registry and non-blocking Person 1 CameraHealth / bridge_status.json service."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

from sqlalchemy.orm import Session

from video_processing.capture import assess_health_freshness

from ..core.config import Settings
from ..core.exceptions import ConflictError, NotFoundError
from ..core.logging import sanitize_value
from ..models.auth import User
from ..models.surveillance import Camera
from ..repositories.surveillance import CameraRepository
from .audit_service import AuditService


class CameraService:
    """Manages registered cameras and reads live Person 1 health snapshots without blocking capture."""

    def __init__(self, db: Session, settings: Settings):
        self.db = db
        self.settings = settings
        self.repo = CameraRepository(db)
        self.audit = AuditService(db)

    def create_camera(
        self,
        *,
        camera_id: str,
        site_id: str = "default",
        name: str,
        location: Optional[str],
        status: str,
        configuration: dict[str, Any],
        clock_sync_verified: bool,
        clock_uncertainty_ms: Optional[float],
        actor: User,
    ) -> Camera:
        if self.repo.get_by_camera_id(camera_id) is not None:
            raise ConflictError(f"Camera '{camera_id}' already exists")

        safe_cfg = sanitize_value(dict(configuration or {}))
        cam = Camera(
            camera_id=camera_id,
            site_id=(site_id or "default").strip() or "default",
            name=name,
            location=location,
            status=status,
            configuration=safe_cfg,
            clock_sync_verified=bool(clock_sync_verified),
            clock_uncertainty_ms=clock_uncertainty_ms,
        )
        self.repo.add(cam)
        self.audit.record(
            action="camera.create",
            resource_type="camera",
            resource_id=cam.camera_id,
            result="success",
            actor=actor,
            metadata={"name": cam.name, "site_id": cam.site_id, "location": cam.location},
        )
        self.db.commit()
        return cam

    def update_camera(
        self,
        identifier: str,
        *,
        site_id: Optional[str] = None,
        name: Optional[str] = None,
        location: Optional[str] = None,
        status: Optional[str] = None,
        configuration: Optional[dict[str, Any]] = None,
        clock_sync_verified: Optional[bool] = None,
        clock_uncertainty_ms: Optional[float] = None,
        actor: User,
    ) -> Camera:
        cam = self.repo.get_by_id_or_camera_id(identifier)
        if cam is None:
            raise NotFoundError(f"Camera '{identifier}' not found")

        changed_fields: list[str] = []
        if site_id is not None:
            cam.site_id = site_id.strip() or "default"
            changed_fields.append("site_id")
        if name is not None:
            cam.name = name
            changed_fields.append("name")
        if location is not None:
            cam.location = location
            changed_fields.append("location")
        if status is not None:
            cam.status = status
            changed_fields.append("status")
        if configuration is not None:
            cam.configuration = sanitize_value(dict(configuration))
            changed_fields.append("configuration")
        if clock_sync_verified is not None:
            cam.clock_sync_verified = bool(clock_sync_verified)
            changed_fields.append("clock_sync_verified")
        if clock_uncertainty_ms is not None:
            cam.clock_uncertainty_ms = clock_uncertainty_ms
            changed_fields.append("clock_uncertainty_ms")

        self.audit.record(
            action="camera.update",
            resource_type="camera",
            resource_id=cam.camera_id,
            result="success",
            actor=actor,
            metadata={"changed_fields": changed_fields},
        )
        self.db.commit()
        return cam

    def read_bridge_status(self) -> tuple[Optional[dict[str, Any]], Optional[dict[str, Any]]]:
        """Read live_bridge.py bridge_status.json safely (non-blocking) and assess freshness."""
        path = Path(self.settings.bridge_status_path)
        if not path.is_file():
            return None, None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return None, None
        if not isinstance(payload, dict):
            return None, None
        freshness = assess_health_freshness(payload)
        return payload, freshness

    def get_camera_health(self, identifier: str) -> dict[str, Any]:
        """Combine persisted camera metadata with live Person 1 bridge_status.json health."""
        cam = self.repo.get_by_id_or_camera_id(identifier)
        bridge_payload, freshness = self.read_bridge_status()

        bridge_cam: Optional[dict[str, Any]] = None
        if bridge_payload and isinstance(bridge_payload.get("cameras"), dict):
            lookup_key = cam.camera_id if cam is not None else identifier
            raw = bridge_payload["cameras"].get(lookup_key)
            if isinstance(raw, dict):
                bridge_cam = sanitize_value(raw)

        if cam is None and bridge_cam is None:
            raise NotFoundError(f"Camera '{identifier}' not found")

        camera_id = cam.camera_id if cam is not None else identifier
        if bridge_cam is not None:
            cam_status = str(bridge_cam.get("status") or (cam.status if cam else "unknown"))
            cam_state = str(bridge_cam.get("state") or cam_status)
            gap_intervals = list(bridge_cam.get("gap_intervals") or bridge_cam.get("coverage_gaps") or [])
            tracker_epoch = bridge_cam.get("tracker_epoch", bridge_cam.get("stream_epoch", bridge_cam.get("epoch")))
            return {
                "camera_id": camera_id,
                "status": cam_status,
                "state": cam_state,
                "source": "bridge_status.json",
                "last_frame_at": bridge_cam.get("last_frame_at"),
                "updated_at": bridge_cam.get("updated_at") or (freshness.get("updated_at") if freshness else None),
                "gap_intervals": gap_intervals,
                "tracker_epoch": int(tracker_epoch) if tracker_epoch is not None else None,
                "bridge_snapshot_fresh": (not freshness["stale"]) if freshness else None,
                "bridge_snapshot_age_seconds": freshness.get("age_seconds") if freshness else None,
                "clock_sync_verified": bool(bridge_cam.get("clock_sync_verified", False)),
                "clock_alignment_method": str(
                    bridge_cam.get("clock_alignment_method") or "host_wall_clock_unverified"
                ),
                "clock_uncertainty_ms": bridge_cam.get("clock_uncertainty_ms"),
                "health": bridge_cam,
            }

        assert cam is not None
        snap = dict(cam.health_snapshot or {})
        gap_intervals = list(snap.get("gap_intervals") or snap.get("coverage_gaps") or [])
        tracker_epoch = snap.get("tracker_epoch", snap.get("stream_epoch", snap.get("epoch")))
        return {
            "camera_id": cam.camera_id,
            "status": cam.status,
            "state": str(snap.get("state") or cam.status),
            "source": "database_registry",
            "last_frame_at": snap.get("last_frame_at"),
            "updated_at": snap.get("updated_at") or (cam.updated_at.isoformat() if cam.updated_at else None),
            "gap_intervals": gap_intervals,
            "tracker_epoch": int(tracker_epoch) if tracker_epoch is not None else None,
            "bridge_snapshot_fresh": (not freshness["stale"]) if freshness else None,
            "bridge_snapshot_age_seconds": freshness.get("age_seconds") if freshness else None,
            "clock_sync_verified": bool(cam.clock_sync_verified),
            "clock_alignment_method": str(snap.get("clock_alignment_method") or "host_wall_clock_unverified"),
            "clock_uncertainty_ms": cam.clock_uncertainty_ms,
            "health": snap,
        }
