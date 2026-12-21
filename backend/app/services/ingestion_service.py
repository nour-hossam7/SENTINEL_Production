"""Person 1 & Person 2 Integration Service: Observation, TrackSegment, and Idempotent Event Ingestion.

Reuses existing contracts from ``multi_camera_intelligence/metadata.py`` without duplicating
Person 1 detection/tracking or Person 2 rule evaluation.
"""
from __future__ import annotations

import json
from pathlib import Path
import re
import sqlite3
from typing import Any, Optional

from sqlalchemy.orm import Session

from multi_camera_intelligence.metadata import (
    VALID_EVENT_STATUSES,
    VALID_QUALITY_STATES,
    make_idempotent_event_id,
    normalize_review_state,
    validate_observation_contract,
)
from video_processing.capture import assess_health_freshness

from ..core.config import Settings
from ..core.exceptions import DomainValidationError
from ..core.logging import correlation_id_ctx, sanitize_value
from ..models.auth import User
from ..models.reliability import OutboxEvent
from ..models.surveillance import (
    Camera,
    EventRecord,
    TrackSegmentRecord,
    TrackingObservationRecord,
)
from ..repositories.reliability import OutboxRepository
from ..repositories.surveillance import CameraRepository, EventRepository, TrackingRepository
from .audit_service import AuditService
from .evidence_service import EvidenceService


_DETERMINISTIC_EVENT_ID_RE = re.compile(r"^evt-[a-zA-Z0-9_.-]+-[0-9a-f]{16}$")


class IngestionService:
    """Persists Person 1 observations/segments and Person 2 events idempotently with outbox atomicity."""

    def __init__(self, db: Session, settings: Settings):
        self.db = db
        self.settings = settings
        self.cameras = CameraRepository(db)
        self.tracking = TrackingRepository(db)
        self.events = EventRepository(db)
        self.outbox = OutboxRepository(db)
        self.evidence = EvidenceService(db, settings)
        self.audit = AuditService(db)

    def ingest_observation(
        self,
        raw_obs: dict[str, Any],
        *,
        actor: Optional[User] = None,
        commit: bool = True,
    ) -> tuple[TrackingObservationRecord, bool]:
        """Validate against Person 1->2 TrackingObservation contract, drop appearance_feature, and persist."""
        # Privacy invariant: immediately discard any appearance_feature / embedding before processing.
        cleaned = {k: v for k, v in raw_obs.items() if k not in ("appearance_feature", "feature", "embedding")}
        errors = validate_observation_contract(cleaned)
        if errors:
            raise DomainValidationError("Invalid TrackingObservation payload", details={"errors": errors})

        camera_id = str(cleaned.get("camera_id") or cleaned.get("camera")).strip()
        frame_id = int(cleaned["frame_id"] if "frame_id" in cleaned and cleaned["frame_id"] is not None else cleaned["frame"])
        frame_ts = float(
            cleaned["frame_timestamp"]
            if "frame_timestamp" in cleaned and cleaned["frame_timestamp"] is not None
            else cleaned["time"]
        )
        ts_source = str(cleaned.get("timestamp_source") or "host_wall_clock").strip()
        ts_unc = cleaned.get("timestamp_uncertainty_ms", cleaned.get("clock_uncertainty_ms"))
        ts_unc_val = float(ts_unc) if ts_unc is not None else None
        local_track_id = int(
            cleaned["local_track_id"]
            if "local_track_id" in cleaned and cleaned["local_track_id"] is not None
            else cleaned["local_id"]
        )
        tracker_epoch = int(cleaned.get("tracker_epoch") or 1)
        segment_id = str(cleaned.get("track_segment_id") or cleaned.get("key")).strip()
        box = cleaned["bbox"] if "bbox" in cleaned and cleaned["bbox"] is not None else cleaned["box"]
        x1, y1, x2, y2 = (float(v) for v in box)
        confidence = float(
            cleaned["confidence"]
            if "confidence" in cleaned and cleaned["confidence"] is not None
            else cleaned["conf"]
        )
        health_state = str(cleaned.get("camera_health_state") or "online")
        gap_active = bool(cleaned.get("coverage_gap_active", False))
        media_ts = float(cleaned["media_timestamp"]) if cleaned.get("media_timestamp") is not None else None
        frame_size = cleaned.get("frame_size")
        fw = int(frame_size[0]) if isinstance(frame_size, (list, tuple)) and len(frame_size) == 2 else None
        fh = int(frame_size[1]) if isinstance(frame_size, (list, tuple)) and len(frame_size) == 2 else None

        # Preserve (camera_id, tracker_epoch, local_track_id) scope on TrackSegmentRecord.
        segment = self.tracking.get_segment_by_segment_id(segment_id)
        if segment is None:
            segment = TrackSegmentRecord(
                segment_id=segment_id,
                camera_id=camera_id,
                tracker_epoch=tracker_epoch,
                local_track_id=local_track_id,
                start_sec=frame_ts,
                end_sec=frame_ts,
                coverage_state="partial" if gap_active else "complete",
                samples=1,
                mean_conf=confidence,
                clock_uncertainty_ms=ts_unc_val,
                identity_verified=False,
            )
            self.db.add(segment)
            self.db.flush()
        else:
            if (
                segment.camera_id != camera_id
                or segment.tracker_epoch != tracker_epoch
                or segment.local_track_id != local_track_id
            ):
                raise DomainValidationError(
                    "Track segment scope collision: segment_id belongs to a different "
                    "(camera_id, tracker_epoch, local_track_id) tuple"
                )
            segment.start_sec = min(segment.start_sec, frame_ts)
            segment.end_sec = max(segment.end_sec, frame_ts)
            if gap_active:
                segment.coverage_state = "partial"
            if ts_unc_val is not None:
                segment.clock_uncertainty_ms = ts_unc_val

        existing = self.tracking.find_observation(
            camera_id=camera_id,
            tracker_epoch=tracker_epoch,
            frame_id=frame_id,
            local_track_id=local_track_id,
            track_segment_id=segment_id,
        )
        if existing is not None:
            return existing, False

        obs = TrackingObservationRecord(
            camera_id=camera_id,
            frame_id=frame_id,
            frame_timestamp=frame_ts,
            timestamp_source=ts_source,
            timestamp_uncertainty_ms=ts_unc_val,
            local_track_id=local_track_id,
            tracker_epoch=tracker_epoch,
            track_segment_id=segment_id,
            bbox_x1=x1,
            bbox_y1=y1,
            bbox_x2=x2,
            bbox_y2=y2,
            confidence=confidence,
            camera_health_state=health_state,
            coverage_gap_active=gap_active,
            media_timestamp=media_ts,
            frame_width=fw,
            frame_height=fh,
        )
        self.db.add(obs)
        # Recompute segment sample stats incrementally.
        if segment.samples > 0 and existing is None:
            prev_n = segment.samples
            if not (prev_n == 1 and segment.start_sec == frame_ts and segment.end_sec == frame_ts and segment.mean_conf == confidence):
                segment.mean_conf = ((segment.mean_conf * prev_n) + confidence) / (prev_n + 1)
                segment.samples = prev_n + 1
        self.db.flush()
        if commit:
            self.db.commit()
        return obs, True

    def ingest_event(
        self,
        payload: dict[str, Any],
        *,
        actor: Optional[User] = None,
        commit: bool = True,
    ) -> tuple[EventRecord, bool, bool]:
        """Idempotently ingest a Person 2 RuleEvent + EvidenceRefs + OutboxEvent in one transaction.

        Returns ``(event_record, created, outbox_enqueued)``.
        """
        rule_id = str(payload.get("rule_id") or "").strip()
        rule_version = str(payload.get("rule_version") or "1.0.0").strip()
        event_type = str(payload.get("event_type") or "").strip()
        camera_id = str(payload.get("camera_id") or "").strip()
        site_id = str(payload.get("site_id") or "default").strip()
        zone_id = payload.get("zone_id")
        segment_id = payload.get("segment_id")

        if not rule_id or not event_type or not camera_id:
            raise DomainValidationError("rule_id, event_type, and camera_id are required")

        quality_state = str(payload.get("quality_state") or "valid")
        if quality_state not in VALID_QUALITY_STATES:
            raise DomainValidationError(f"Invalid quality_state '{quality_state}'")

        event_status = str(payload.get("event_status") or "active")
        if event_status not in VALID_EVENT_STATUSES:
            raise DomainValidationError(f"Invalid event_status '{event_status}'")

        try:
            review_state = normalize_review_state(str(payload.get("review_state") or "pending"))
        except ValueError as exc:
            raise DomainValidationError(str(exc)) from exc

        raw_event_id = str(payload.get("event_id") or "").strip()
        if raw_event_id:
            if not _DETERMINISTIC_EVENT_ID_RE.match(raw_event_id):
                raise DomainValidationError(
                    "event_id must match deterministic Person 2 format 'evt-<rule_id>-<16hex>'"
                )
            event_id = raw_event_id
        else:
            observed_interval = payload.get("observed_interval") or {}
            bucket = str(
                payload.get("occurrence_bucket")
                or observed_interval.get("start_sec")
                or observed_interval.get("start_at")
                or "0"
            )
            event_id = make_idempotent_event_id(
                site_id=site_id,
                rule_id=rule_id,
                rule_version=rule_version,
                camera_id=camera_id,
                zone_id=zone_id,
                segment_id=segment_id,
                occurrence_bucket=bucket,
            )

        existing = self.events.get_by_event_id(event_id)
        if existing is not None:
            return existing, False, False

        observed_interval = sanitize_value(dict(payload.get("observed_interval") or {}))
        duration_sec = payload.get("duration_sec")
        if duration_sec is None and "duration_sec" in observed_interval:
            try:
                duration_sec = float(observed_interval["duration_sec"])
            except (TypeError, ValueError):
                duration_sec = None

        # Human-in-the-loop invariant: automated ingestion must never set identity_verified=True.
        record = EventRecord(
            event_id=event_id,
            event_type=event_type,
            rule_id=rule_id,
            rule_version=rule_version,
            site_id=site_id,
            camera_id=camera_id,
            zone_id=zone_id,
            segment_id=segment_id,
            observed_interval=observed_interval,
            confirmed_intervals=sanitize_value(list(payload.get("confirmed_intervals") or [])),
            missing_intervals=sanitize_value(list(payload.get("missing_intervals") or [])),
            uncertain_boundaries=bool(payload.get("uncertain_boundaries", False)),
            duration_sec=duration_sec,
            event_confidence=payload.get("event_confidence"),
            quality_state=quality_state,
            clock_uncertainty_ms=payload.get("clock_uncertainty_ms"),
            coverage_gaps=sanitize_value(list(payload.get("coverage_gaps") or [])),
            related_candidate_links=sanitize_value(list(payload.get("related_candidate_links") or [])),
            detection_source=str(payload.get("detection_source") or "rule_engine"),
            event_status=event_status,
            severity=str(payload.get("severity") or "review"),
            description=str(payload.get("description") or ""),
            review_state=review_state,
            identity_verified=False,
            metadata_json=sanitize_value(dict(payload.get("metadata") or {})),
            source_created_at=payload.get("created_at"),
        )
        self.db.add(record)
        self.db.flush()

        for ref in list(payload.get("evidence_refs") or []):
            ref_dict = ref if isinstance(ref, dict) else ref.model_dump()
            self.evidence.create_evidence_record(
                camera_id=str(ref_dict.get("camera_id") or camera_id),
                recording_locator=ref_dict.get("recording_locator"),
                clip_interval=dict(ref_dict.get("clip_interval") or {}),
                event_id=record.event_id,
                evidence_id=ref_dict.get("evidence_id"),
                status=ref_dict.get("status"),
                content_type=str(ref_dict.get("content_type") or "video/mp4"),
                expires_at=ref_dict.get("expires_at"),
                metadata=dict(ref_dict.get("metadata") or {}),
                actor=actor,
                commit=False,
            )

        # Persist outbox event in the exact same database transaction.
        outbox_row = OutboxEvent(
            idempotency_key=f"event.ingested:{record.event_id}",
            aggregate_type="event",
            aggregate_id=record.event_id,
            event_type="sentinel.event.ingested",
            payload_json={
                "event_id": record.event_id,
                "event_type": record.event_type,
                "rule_id": record.rule_id,
                "rule_version": record.rule_version,
                "camera_id": record.camera_id,
                "zone_id": record.zone_id,
                "review_state": record.review_state,
                "quality_state": record.quality_state,
                "identity_verified": False,
            },
            status="pending",
            max_attempts=self.settings.outbox_max_attempts,
            correlation_id=correlation_id_ctx.get(),
        )
        _outbox_obj, enqueued = self.outbox.enqueue(outbox_row)

        self.audit.record(
            action="event.ingest",
            resource_type="event",
            resource_id=record.event_id,
            result="success",
            actor=actor,
            metadata={"camera_id": record.camera_id, "event_type": record.event_type, "rule_id": record.rule_id},
        )
        if commit:
            self.db.commit()
        return record, True, enqueued

    def sync_from_bridge_artifacts(
        self,
        *,
        bridge_status_path: Optional[str | Path] = None,
        events_db_path: Optional[str | Path] = None,
        actor: Optional[User] = None,
    ) -> dict[str, Any]:
        """Non-blocking adapter importing bridge_status.json and legacy events.sqlite3 into backend DB."""
        status_file = Path(bridge_status_path or self.settings.bridge_status_path)
        sqlite_file = Path(events_db_path or self.settings.bridge_events_db_path)

        cameras_synced = 0
        segments_synced = 0
        events_created = 0
        events_replayed = 0
        snapshot_fresh: Optional[bool] = None

        if status_file.is_file():
            payload = json.loads(status_file.read_text(encoding="utf-8"))
            freshness = assess_health_freshness(payload)
            snapshot_fresh = not bool(freshness["stale"])

            for cam_id, cam_health in (payload.get("cameras") or {}).items():
                if not isinstance(cam_health, dict):
                    continue
                safe_health = sanitize_value(cam_health)
                cam = self.cameras.get_by_camera_id(cam_id)
                if cam is None:
                    cam = Camera(
                        camera_id=cam_id,
                        name=cam_id,
                        status=str(safe_health.get("status") or "offline"),
                        configuration={"source": "live_bridge"},
                        health_snapshot=safe_health,
                        clock_sync_verified=bool(safe_health.get("clock_sync_verified", False)),
                        clock_uncertainty_ms=safe_health.get("clock_uncertainty_ms"),
                    )
                    self.cameras.add(cam)
                else:
                    cam.status = str(safe_health.get("status") or cam.status)
                    cam.health_snapshot = safe_health
                    cam.clock_sync_verified = bool(safe_health.get("clock_sync_verified", False))
                    cam.clock_uncertainty_ms = safe_health.get("clock_uncertainty_ms")
                cameras_synced += 1

            for seg in payload.get("observation_segments") or []:
                if not isinstance(seg, dict) or not seg.get("segment_id"):
                    continue
                seg_id = str(seg["segment_id"])
                existing_seg = self.tracking.get_segment_by_segment_id(seg_id)
                if existing_seg is None:
                    local_id = int(seg.get("local_track_id") or 0)
                    row = TrackSegmentRecord(
                        segment_id=seg_id,
                        camera_id=str(seg.get("camera_id") or "unknown"),
                        tracker_epoch=int(seg.get("tracker_epoch") or 1),
                        local_track_id=local_id,
                        start_sec=float(seg.get("start_sec") or 0.0),
                        end_sec=float(seg.get("end_sec") or 0.0),
                        start_at=seg.get("start_at"),
                        end_at=seg.get("end_at"),
                        coverage_state=str(seg.get("coverage_state") or "complete"),
                        model_version=str(seg.get("model_version") or "yolo11n.pt"),
                        samples=int(seg.get("samples") or 0),
                        mean_conf=float(seg.get("mean_conf") or 0.0),
                        clock_uncertainty_ms=seg.get("clock_uncertainty_ms"),
                        identity_verified=False,
                    )
                    self.db.add(row)
                    segments_synced += 1

            for ev in payload.get("rule_events") or []:
                if not isinstance(ev, dict):
                    continue
                _rec, created, _enq = self.ingest_event(ev, actor=actor, commit=False)
                if created:
                    events_created += 1
                else:
                    events_replayed += 1

        if sqlite_file.is_file():
            conn = sqlite3.connect(f"file:{sqlite_file}?mode=ro", uri=True)
            try:
                rows = conn.execute(
                    "SELECT key, event_type, timestamp, camera, details_json FROM event_log"
                ).fetchall()
            except sqlite3.Error:
                rows = []
            finally:
                conn.close()

            for key, ev_type, ts, camera, details_raw in rows:
                try:
                    details = json.loads(details_raw) if details_raw else {}
                except Exception:
                    details = {}
                legacy_payload = {
                    "event_type": str(ev_type or "legacy_bridge_event"),
                    "rule_id": "legacy_bridge_v1",
                    "rule_version": "1.0.0",
                    "site_id": "default",
                    "camera_id": str(camera or "unknown"),
                    "occurrence_bucket": str(key),
                    "observed_interval": {"start_sec": float(ts or 0.0), "end_sec": float(ts or 0.0)},
                    "detection_source": "live_bridge_sqlite",
                    "metadata": {"legacy_key": str(key), "details": sanitize_value(details)},
                }
                _rec, created, _enq = self.ingest_event(legacy_payload, actor=actor, commit=False)
                if created:
                    events_created += 1
                else:
                    events_replayed += 1

        self.db.commit()
        return {
            "cameras_synced": cameras_synced,
            "segments_synced": segments_synced,
            "events_created": events_created,
            "events_replayed": events_replayed,
            "bridge_status_fresh": snapshot_fresh,
        }
