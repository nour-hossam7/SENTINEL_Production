"""Schemas for TrackingObservation, TrackSegment, RuleEvent, Review, Evidence, and AuditLog.

Aligned strictly with Person 1 and Person 2 contracts in ``multi_camera_intelligence/metadata.py``.
Never returns or stores ``appearance_feature`` embeddings or fabricated evidence URLs.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field


class ObservationIngestRequest(BaseModel):
    """Accepts Person 1 -> Person 2 TrackingObservation fields (or v1 aliases).

    Any supplied ``appearance_feature`` is explicitly discarded and never persisted.
    """

    model_config = ConfigDict(extra="ignore")

    camera_id: Optional[str] = None
    camera: Optional[str] = None
    frame_id: Optional[int] = None
    frame: Optional[int] = None
    frame_timestamp: Optional[float] = None
    time: Optional[float] = None
    timestamp_source: str = Field(default="host_wall_clock", max_length=64)
    timestamp_uncertainty_ms: Optional[float] = Field(default=None, ge=0.0)
    clock_uncertainty_ms: Optional[float] = Field(default=None, ge=0.0)
    local_track_id: Optional[int] = None
    local_id: Optional[int] = None
    tracker_epoch: int = Field(default=1, ge=1)
    track_segment_id: Optional[str] = None
    key: Optional[str] = None
    bbox: Optional[list[float]] = None
    box: Optional[list[float]] = None
    confidence: Optional[float] = None
    conf: Optional[float] = None
    camera_health_state: str = Field(default="online", max_length=32)
    coverage_gap_active: bool = False
    media_timestamp: Optional[float] = None
    frame_size: Optional[list[int]] = None


class ObservationRead(BaseModel):
    id: int
    camera_id: str
    frame_id: int
    frame_timestamp: float
    timestamp_source: str
    timestamp_uncertainty_ms: Optional[float] = None
    local_track_id: int
    tracker_epoch: int
    track_segment_id: str
    bbox: list[float]
    confidence: float
    camera_health_state: str
    coverage_gap_active: bool
    media_timestamp: Optional[float] = None
    frame_size: Optional[list[int]] = None
    created_at: datetime


class TrackSegmentRead(BaseModel):
    id: int
    segment_id: str
    camera_id: str
    tracker_epoch: int
    local_track_id: int
    start_sec: float
    end_sec: float
    start_at: Optional[str] = None
    end_at: Optional[str] = None
    coverage_state: str
    model_version: str
    samples: int
    mean_conf: float
    clock_uncertainty_ms: Optional[float] = None
    provisional_global_id: Optional[str] = None
    identity_verified: bool
    created_at: datetime
    updated_at: datetime


class EvidenceRefInput(BaseModel):
    evidence_id: Optional[str] = None
    camera_id: str = Field(min_length=1, max_length=128)
    recording_locator: Optional[str] = ""
    clip_interval: dict[str, Any] = Field(default_factory=dict)
    status: Optional[str] = None
    content_type: str = Field(default="video/mp4", max_length=64)
    expires_at: Optional[str] = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class EvidenceMetadataCreate(EvidenceRefInput):
    event_id: Optional[str] = None


class EvidenceRead(BaseModel):
    """Secure evidence metadata response. Never exposes internal filesystem paths or fake URLs."""

    id: int
    evidence_id: str
    event_id: Optional[str] = None
    camera_id: str
    status: str
    available: bool
    clip_interval: dict[str, Any]
    content_type: str
    expires_at: Optional[str] = None
    playback_reference: Optional[str] = None
    unavailability_reason: Optional[str] = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime


class EventIngestRequest(BaseModel):
    """Person 2 RuleEvent ingestion contract with deterministic idempotent event_id."""

    event_id: Optional[str] = Field(default=None, max_length=160)
    event_type: str = Field(min_length=1, max_length=64)
    rule_id: str = Field(min_length=1, max_length=128)
    rule_version: str = Field(default="1.0.0", min_length=1, max_length=64)
    site_id: str = Field(default="default", min_length=1, max_length=128)
    camera_id: str = Field(min_length=1, max_length=128)
    zone_id: Optional[str] = Field(default=None, max_length=128)
    segment_id: Optional[str] = Field(default=None, max_length=160)
    occurrence_bucket: Optional[str] = Field(default=None, max_length=128)
    observed_interval: dict[str, Any] = Field(default_factory=dict)
    confirmed_intervals: list[dict[str, Any]] = Field(default_factory=list)
    missing_intervals: list[dict[str, Any]] = Field(default_factory=list)
    uncertain_boundaries: bool = False
    duration_sec: Optional[float] = Field(default=None, ge=0.0)
    event_confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    quality_state: str = Field(default="valid")
    clock_uncertainty_ms: Optional[float] = Field(default=None, ge=0.0)
    coverage_gaps: list[dict[str, Any]] = Field(default_factory=list)
    related_candidate_links: list[dict[str, Any]] = Field(default_factory=list)
    evidence_refs: list[EvidenceRefInput] = Field(default_factory=list)
    detection_source: str = Field(default="rule_engine", max_length=64)
    event_status: str = Field(default="active")
    severity: str = Field(default="review", max_length=32)
    description: str = Field(default="")
    review_state: str = Field(default="pending")
    identity_verified: bool = Field(default=False)
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: Optional[str] = None


class EventRead(BaseModel):
    schema_version: str = "1.0"
    id: int
    event_id: str
    event_type: str
    rule_id: str
    rule_version: str
    site_id: str
    camera_id: str
    zone_id: Optional[str] = None
    segment_id: Optional[str] = None
    observed_interval: dict[str, Any]
    confirmed_intervals: list[dict[str, Any]]
    missing_intervals: list[dict[str, Any]]
    uncertain_boundaries: bool
    duration_sec: Optional[float] = None
    event_confidence: Optional[float] = None
    quality_state: str
    clock_uncertainty_ms: Optional[float] = None
    coverage_gaps: list[dict[str, Any]]
    related_candidate_links: list[dict[str, Any]]
    detection_source: str
    event_status: str
    severity: str
    description: str
    review_state: str
    identity_verified: bool
    metadata: dict[str, Any]
    source_created_at: Optional[str] = None
    created_at: datetime
    updated_at: datetime


class EventIngestResponse(BaseModel):
    event: EventRead
    created: bool
    idempotent_replay: bool
    outbox_enqueued: bool


class ReviewCreateRequest(BaseModel):
    review_state: str = Field(min_length=1, max_length=32)
    note: Optional[str] = Field(default=None, max_length=2000)
    # Human identity verification can only be explicitly asserted by an authorized reviewer.
    identity_verified: Optional[bool] = None


class ReviewRead(BaseModel):
    id: int
    event_id: str
    reviewer_id: Optional[int] = None
    reviewer_username: str
    previous_state: str
    new_state: str
    note: Optional[str] = None
    identity_verified_set: Optional[bool] = None
    reviewed_at: datetime


class EventTimelineRead(BaseModel):
    event: EventRead
    segment: Optional[TrackSegmentRead] = None
    evidence: list[EvidenceRead]
    reviews: list[ReviewRead]


class AuditLogRead(BaseModel):
    id: int
    actor_id: Optional[int] = None
    actor_username: str
    action: str
    resource_type: str
    resource_id: Optional[str] = None
    result: str
    correlation_id: str
    metadata: dict[str, Any]
    created_at: datetime


class BridgeSyncResponse(BaseModel):
    cameras_synced: int
    segments_synced: int
    events_created: int
    events_replayed: int
    bridge_status_fresh: Optional[bool] = None


class EventExportResponse(BaseModel):
    schema_version: str = "1.0"
    exported_at: datetime
    exported_by: str
    count: int
    filters: dict[str, Any]
    events: list[EventRead]


class OutboxEventRead(BaseModel):
    id: int
    idempotency_key: str
    aggregate_type: str
    aggregate_id: str
    event_type: str
    status: str
    attempts: int
    max_attempts: int
    next_attempt_at: datetime
    last_error: Optional[str] = None
    correlation_id: str
    delivered_at: Optional[datetime] = None
    created_at: datetime
    updated_at: datetime


class CaseCreateRequest(BaseModel):
    title: str = Field(min_length=3, max_length=200)
    description: str = Field(default="", max_length=4000)
    site_id: str = Field(default="default", min_length=1, max_length=128)
    priority: str = Field(default="medium", pattern=r"^(low|medium|high|critical)$")
    assigned_to_id: Optional[int] = Field(default=None, ge=1)
    event_ids: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class CaseUpdateRequest(BaseModel):
    title: Optional[str] = Field(default=None, min_length=3, max_length=200)
    description: Optional[str] = Field(default=None, max_length=4000)
    status: Optional[str] = Field(default=None, pattern=r"^(open|in_review|closed|archived)$")
    priority: Optional[str] = Field(default=None, pattern=r"^(low|medium|high|critical)$")
    assigned_to_id: Optional[int] = Field(default=None, ge=1)
    metadata: Optional[dict[str, Any]] = None


class CaseRead(BaseModel):
    id: int
    case_id: str
    title: str
    description: str
    site_id: str
    status: str
    priority: str
    assigned_to_id: Optional[int] = None
    created_by_id: Optional[int] = None
    event_ids: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime
    updated_at: datetime
