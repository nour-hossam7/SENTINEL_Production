"""Surveillance domain ORM models aligned with Person 1 and Person 2 contracts.

Privacy invariant: ``appearance_feature`` is ephemeral and MUST NOT have a database column.
Identity invariant: ``identity_verified`` defaults to ``False``; local track IDs remain scoped
to ``(camera_id, tracker_epoch, local_track_id)``.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any, Optional

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    JSON,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from ..db.base import Base, TimestampMixin, utc_now


class Camera(TimestampMixin, Base):
    __tablename__ = "cameras"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    camera_id: Mapped[str] = mapped_column(String(128), unique=True, nullable=False, index=True)
    site_id: Mapped[str] = mapped_column(String(128), nullable=False, default="default", index=True)
    name: Mapped[str] = mapped_column(String(200), nullable=False)
    location: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="offline", index=True)
    # Non-sensitive configuration only; RTSP credentials must never be persisted here.
    configuration: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    health_snapshot: Mapped[Optional[dict[str, Any]]] = mapped_column(JSON, nullable=True)
    clock_sync_verified: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    clock_uncertainty_ms: Mapped[Optional[float]] = mapped_column(Float, nullable=True)


class TrackSegmentRecord(TimestampMixin, Base):
    """Persisted Person 2 ObservationSegment preserving (camera_id, tracker_epoch, local_track_id)."""

    __tablename__ = "track_segments"
    __table_args__ = (
        Index("ix_track_segments_scope", "camera_id", "tracker_epoch", "local_track_id"),
        Index("ix_track_segments_camera_time", "camera_id", "start_sec", "end_sec"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    segment_id: Mapped[str] = mapped_column(String(160), unique=True, nullable=False, index=True)
    camera_id: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    tracker_epoch: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    local_track_id: Mapped[int] = mapped_column(Integer, nullable=False)
    start_sec: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    end_sec: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    start_at: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    end_at: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    coverage_state: Mapped[str] = mapped_column(String(32), nullable=False, default="complete")
    model_version: Mapped[str] = mapped_column(String(128), nullable=False, default="yolo11n.pt")
    samples: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    mean_conf: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    clock_uncertainty_ms: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    provisional_global_id: Mapped[Optional[str]] = mapped_column(String(64), nullable=True, index=True)
    identity_verified: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    metadata_json: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)


class TrackingObservationRecord(Base):
    """Persisted Person 1 -> Person 2 TrackingObservation contract (without appearance_feature)."""

    __tablename__ = "tracking_observations"
    __table_args__ = (
        UniqueConstraint(
            "camera_id",
            "tracker_epoch",
            "frame_id",
            "local_track_id",
            "track_segment_id",
            name="uq_obs_camera_epoch_frame_track_segment",
        ),
        Index("ix_obs_camera_epoch_track", "camera_id", "tracker_epoch", "local_track_id"),
        Index("ix_obs_segment_time", "track_segment_id", "frame_timestamp"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    camera_id: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    frame_id: Mapped[int] = mapped_column(Integer, nullable=False)
    frame_timestamp: Mapped[float] = mapped_column(Float, nullable=False, index=True)
    timestamp_source: Mapped[str] = mapped_column(String(64), nullable=False, default="host_wall_clock")
    timestamp_uncertainty_ms: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    local_track_id: Mapped[int] = mapped_column(Integer, nullable=False)
    tracker_epoch: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    track_segment_id: Mapped[str] = mapped_column(
        String(160),
        ForeignKey("track_segments.segment_id", ondelete="RESTRICT"),
        nullable=False,
        index=True,
    )
    bbox_x1: Mapped[float] = mapped_column(Float, nullable=False)
    bbox_y1: Mapped[float] = mapped_column(Float, nullable=False)
    bbox_x2: Mapped[float] = mapped_column(Float, nullable=False)
    bbox_y2: Mapped[float] = mapped_column(Float, nullable=False)
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    camera_health_state: Mapped[str] = mapped_column(String(32), nullable=False, default="online")
    coverage_gap_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    media_timestamp: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    frame_width: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    frame_height: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)


class EventRecord(TimestampMixin, Base):
    """Persisted Person 2 RuleEvent with deterministic idempotent event_id (evt-<rule_id>-<16hex>)."""

    __tablename__ = "events"
    __table_args__ = (
        CheckConstraint(
            "review_state IN ('pending', 'confirmed', 'rejected', 'uncertain')",
            name="valid_review_state",
        ),
        CheckConstraint(
            "quality_state IN ('valid', 'degraded', 'partial', 'unavailable')",
            name="valid_quality_state",
        ),
        CheckConstraint(
            "event_status IN ('active', 'closed', 'incomplete')",
            name="valid_event_status",
        ),
        Index("ix_events_camera_type_created", "camera_id", "event_type", "created_at"),
        Index("ix_events_review_state", "review_state"),
        Index("ix_events_zone_id", "zone_id"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    event_id: Mapped[str] = mapped_column(String(160), unique=True, nullable=False, index=True)
    event_type: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    rule_id: Mapped[str] = mapped_column(String(128), nullable=False)
    rule_version: Mapped[str] = mapped_column(String(64), nullable=False)
    site_id: Mapped[str] = mapped_column(String(128), nullable=False, default="default")
    camera_id: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    zone_id: Mapped[Optional[str]] = mapped_column(String(128), nullable=True)
    segment_id: Mapped[Optional[str]] = mapped_column(String(160), nullable=True, index=True)
    observed_interval: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    confirmed_intervals: Mapped[list[dict[str, Any]]] = mapped_column(JSON, nullable=False, default=list)
    missing_intervals: Mapped[list[dict[str, Any]]] = mapped_column(JSON, nullable=False, default=list)
    uncertain_boundaries: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    duration_sec: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    event_confidence: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    quality_state: Mapped[str] = mapped_column(String(32), nullable=False, default="valid")
    clock_uncertainty_ms: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    coverage_gaps: Mapped[list[dict[str, Any]]] = mapped_column(JSON, nullable=False, default=list)
    related_candidate_links: Mapped[list[dict[str, Any]]] = mapped_column(JSON, nullable=False, default=list)
    detection_source: Mapped[str] = mapped_column(String(64), nullable=False, default="rule_engine")
    event_status: Mapped[str] = mapped_column(String(32), nullable=False, default="active")
    severity: Mapped[str] = mapped_column(String(32), nullable=False, default="review")
    description: Mapped[str] = mapped_column(Text, nullable=False, default="")
    review_state: Mapped[str] = mapped_column(String(32), nullable=False, default="pending")
    identity_verified: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    metadata_json: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    source_created_at: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)

    evidence_items: Mapped[list["EvidenceRecord"]] = relationship(
        "EvidenceRecord",
        back_populates="event",
        cascade="all, delete-orphan",
    )
    reviews: Mapped[list["ReviewRecord"]] = relationship(
        "ReviewRecord",
        back_populates="event",
        cascade="all, delete-orphan",
        order_by="ReviewRecord.reviewed_at",
    )


class EvidenceRecord(TimestampMixin, Base):
    """Persisted Person 2 EvidenceRef metadata. Never stores/exposes fabricated playback URLs."""

    __tablename__ = "evidence"
    __table_args__ = (
        CheckConstraint(
            "status IN ('available', 'pending', 'unavailable', 'expired')",
            name="valid_evidence_status",
        ),
        Index("ix_evidence_event_id", "event_id"),
        Index("ix_evidence_camera_status", "camera_id", "status"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    evidence_id: Mapped[str] = mapped_column(String(128), unique=True, nullable=False, index=True)
    event_id: Mapped[Optional[str]] = mapped_column(
        String(160),
        ForeignKey("events.event_id", ondelete="CASCADE"),
        nullable=True,
    )
    camera_id: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    # Validated relative storage key within configured storage root; never leaked as raw OS path.
    storage_key: Mapped[str] = mapped_column(String(512), nullable=False, default="")
    clip_interval: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="unavailable")
    content_type: Mapped[str] = mapped_column(String(64), nullable=False, default="video/mp4")
    expires_at: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    metadata_json: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)

    event: Mapped[Optional[EventRecord]] = relationship("EventRecord", back_populates="evidence_items")


class ReviewRecord(Base):
    """Immutable human-in-the-loop review decision record for an event."""

    __tablename__ = "review_records"
    __table_args__ = (
        CheckConstraint(
            "new_state IN ('pending', 'confirmed', 'rejected', 'uncertain')",
            name="valid_review_record_state",
        ),
        Index("ix_review_records_event_time", "event_id", "reviewed_at"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    event_id: Mapped[str] = mapped_column(
        String(160),
        ForeignKey("events.event_id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    reviewer_id: Mapped[Optional[int]] = mapped_column(
        ForeignKey("users.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    reviewer_username: Mapped[str] = mapped_column(String(64), nullable=False)
    previous_state: Mapped[str] = mapped_column(String(32), nullable=False)
    new_state: Mapped[str] = mapped_column(String(32), nullable=False)
    note: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    identity_verified_set: Mapped[Optional[bool]] = mapped_column(Boolean, nullable=True)
    reviewed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)

    event: Mapped[EventRecord] = relationship("EventRecord", back_populates="reviews")


class CaseEventLink(Base):
    """Many-to-many link associating reviewed or active RuleEvents with a Case."""

    __tablename__ = "case_events"
    __table_args__ = (
        UniqueConstraint("case_id", "event_id", name="uq_case_events_case_event"),
        Index("ix_case_events_event_id", "event_id"),
    )

    case_id: Mapped[str] = mapped_column(
        String(128),
        ForeignKey("cases.case_id", ondelete="CASCADE"),
        primary_key=True,
    )
    event_id: Mapped[str] = mapped_column(
        String(160),
        ForeignKey("events.event_id", ondelete="CASCADE"),
        primary_key=True,
    )
    linked_by_id: Mapped[Optional[int]] = mapped_column(
        ForeignKey("users.id", ondelete="SET NULL"),
        nullable=True,
    )
    linked_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)


class CaseRecord(TimestampMixin, Base):
    """Site-scoped investigation / review case grouping related events."""

    __tablename__ = "cases"
    __table_args__ = (
        CheckConstraint(
            "status IN ('open', 'in_review', 'closed', 'archived')",
            name="valid_case_status",
        ),
        CheckConstraint(
            "priority IN ('low', 'medium', 'high', 'critical')",
            name="valid_case_priority",
        ),
        Index("ix_cases_site_status", "site_id", "status"),
        Index("ix_cases_assigned_to", "assigned_to_id"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    case_id: Mapped[str] = mapped_column(String(128), unique=True, nullable=False, index=True)
    title: Mapped[str] = mapped_column(String(200), nullable=False)
    description: Mapped[str] = mapped_column(Text, nullable=False, default="")
    site_id: Mapped[str] = mapped_column(String(128), nullable=False, default="default", index=True)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="open")
    priority: Mapped[str] = mapped_column(String(32), nullable=False, default="medium")
    assigned_to_id: Mapped[Optional[int]] = mapped_column(
        ForeignKey("users.id", ondelete="SET NULL"),
        nullable=True,
    )
    created_by_id: Mapped[Optional[int]] = mapped_column(
        ForeignKey("users.id", ondelete="SET NULL"),
        nullable=True,
    )
    metadata_json: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)

    event_links: Mapped[list[CaseEventLink]] = relationship(
        "CaseEventLink",
        cascade="all, delete-orphan",
        lazy="selectin",
    )
