"""Person 2 Event Timeline Data & Metadata Contracts.

Implements the SENTINEL Production Engineering Plan (pp. 6-7) data contracts:
- ObservationSegment: camera/epoch-scoped track segment metadata.
- EvidenceRef: short-lived or local clip evidence reference with status/expiry.
- RuleEvent: versioned, idempotent event timeline record with observed interval,
  evidence references, quality/coverage state, clock uncertainty, and review state.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import hashlib
import math
from typing import Any, Optional

VALID_REVIEW_STATES = frozenset({"pending", "confirmed", "rejected", "uncertain"})
VALID_QUALITY_STATES = frozenset({"valid", "degraded", "partial", "unavailable"})
VALID_EVIDENCE_STATUSES = frozenset({"available", "pending", "unavailable", "expired"})
VALID_ASSOCIATION_OUTCOMES = frozenset({"confirmed", "rejected", "uncertain"})
VALID_EVENT_STATUSES = frozenset({"active", "closed", "incomplete"})

_REVIEW_STATE_ALIASES = {
    "pending": "pending",
    "pending_review": "pending",
    "pending review": "pending",
    "confirmed": "confirmed",
    "rejected": "rejected",
    "uncertain": "uncertain",
}


def normalize_review_state(state: str) -> str:
    """Normalize human-readable review labels to canonical states."""
    key = str(state or "").strip().lower()
    if key not in _REVIEW_STATE_ALIASES:
        raise ValueError(f"Invalid review_state: {state!r}; expected one of {sorted(VALID_REVIEW_STATES)}")
    return _REVIEW_STATE_ALIASES[key]


def update_review_state(
    event: dict[str, Any],
    new_state: str,
    *,
    reviewer: Optional[str] = None,
    note: Optional[str] = None,
    reviewed_at_unix: Optional[float] = None,
) -> dict[str, Any]:
    """Return a copy of an event dict with an audited review-state transition."""
    canonical = normalize_review_state(new_state)
    updated = dict(event)
    updated["review_state"] = canonical
    updated["review_status"] = canonical
    meta = dict(updated.get("metadata") or {})
    meta["review_audit"] = {
        "state": canonical,
        "reviewer": reviewer,
        "note": note,
        "reviewed_at": utc_iso(reviewed_at_unix),
    }
    updated["metadata"] = meta
    return updated


def utc_iso(timestamp: Optional[float]) -> Optional[str]:
    """Convert a Unix epoch timestamp to ISO-8601 UTC string, or None."""
    if timestamp is None:
        return None
    try:
        value = float(timestamp)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(value):
        return None
    return datetime.fromtimestamp(value, tz=timezone.utc).isoformat()


def make_idempotent_event_id(
    site_id: str,
    rule_id: str,
    rule_version: str,
    camera_id: str,
    zone_id: Optional[str],
    segment_id: Optional[str],
    occurrence_bucket: str,
) -> str:
    """Derive a deterministic idempotent event key per Technical Plan p. 6.

    Replaying the same observations under the same rule version yields the exact
    same event_id, preventing duplicate event generation on retries or replays.
    """
    raw = "|".join([
        str(site_id or "default"),
        str(rule_id),
        str(rule_version),
        str(camera_id),
        str(zone_id or ""),
        str(segment_id or ""),
        str(occurrence_bucket),
    ])
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]
    return f"evt-{rule_id}-{digest}"


def make_evidence_id(camera_id: str, recording_locator: str, start_sec: float, end_sec: float) -> str:
    """Create a deterministic opaque evidence identifier."""
    raw = f"{camera_id}|{recording_locator}|{round(float(start_sec), 3)}|{round(float(end_sec), 3)}"
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]
    return f"evd-{digest}"


@dataclass(frozen=True)
class TrackingObservation:
    """Person 1 -> Person 2 shared tracking observation contract.

    Every observation flowing from the video-processing pipeline into
    multi-camera intelligence preserves camera/epoch/segment scope,
    timestamp provenance and uncertainty, camera health, and coverage-gap state.
    """

    camera_id: str
    frame_id: int
    frame_timestamp: float
    timestamp_source: str
    timestamp_uncertainty_ms: Optional[float]
    local_track_id: int
    tracker_epoch: int
    track_segment_id: str
    bbox: list[float]
    confidence: float
    appearance_feature: Optional[list[float]] = None
    camera_health_state: str = "online"
    coverage_gap_active: bool = False
    media_timestamp: Optional[float] = None
    frame_size: Optional[tuple[int, int]] = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def validate_observation_contract(obs: dict[str, Any]) -> list[str]:
    """Validate an observation dict against the Person 1 -> Person 2 contract.

    Accepts both canonical ``TrackingObservation`` keys and v1 compatibility
    aliases (``camera``, ``frame``, ``time``, ``key``, ``local_id``, ``box``, ``conf``).
    Returns a list of validation error strings (empty list means valid).
    """
    errors: list[str] = []
    cam = obs.get("camera_id") or obs.get("camera")
    if not isinstance(cam, str) or not cam.strip():
        errors.append("missing or invalid camera_id")

    frame_id = obs.get("frame_id") if "frame_id" in obs else obs.get("frame")
    if isinstance(frame_id, bool) or not isinstance(frame_id, int) or frame_id < 1:
        errors.append("frame_id must be a positive integer")

    ts = obs.get("frame_timestamp") if "frame_timestamp" in obs else obs.get("time")
    try:
        ts_val = float(ts)
        if not math.isfinite(ts_val):
            errors.append("frame_timestamp must be finite")
    except (TypeError, ValueError):
        errors.append("frame_timestamp must be numeric")

    ts_src = obs.get("timestamp_source")
    if ts_src is not None and (not isinstance(ts_src, str) or not ts_src.strip()):
        errors.append("timestamp_source must be a non-empty string when provided")

    unc = obs.get("timestamp_uncertainty_ms", obs.get("clock_uncertainty_ms"))
    if unc is not None:
        try:
            unc_val = float(unc)
            if not math.isfinite(unc_val) or unc_val < 0:
                errors.append("timestamp_uncertainty_ms must be nonnegative and finite")
        except (TypeError, ValueError):
            errors.append("timestamp_uncertainty_ms must be numeric or None")

    local_id = obs.get("local_track_id") if "local_track_id" in obs else obs.get("local_id")
    if isinstance(local_id, bool) or not isinstance(local_id, int) or local_id < 0:
        errors.append("local_track_id must be a nonnegative integer")

    epoch = obs.get("tracker_epoch", 1)
    if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 1:
        errors.append("tracker_epoch must be a positive integer")

    seg_id = obs.get("track_segment_id") or obs.get("key")
    if not isinstance(seg_id, str) or not seg_id.strip():
        errors.append("missing or invalid track_segment_id")

    box = obs.get("bbox") if "bbox" in obs else obs.get("box")
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        errors.append("bbox must be a 4-element [x1, y1, x2, y2] sequence")
    else:
        try:
            x1, y1, x2, y2 = (float(v) for v in box)
            if not all(math.isfinite(v) for v in (x1, y1, x2, y2)) or x2 <= x1 or y2 <= y1:
                errors.append("bbox coordinates must be finite with x2 > x1 and y2 > y1")
        except (TypeError, ValueError):
            errors.append("bbox elements must be numeric")

    conf = obs.get("confidence") if "confidence" in obs else obs.get("conf")
    try:
        conf_val = float(conf)
        if not math.isfinite(conf_val) or not (0.0 <= conf_val <= 1.0):
            errors.append("confidence must be finite in [0, 1]")
    except (TypeError, ValueError):
        errors.append("confidence must be numeric")

    return errors


@dataclass(frozen=True)
class ObservationSegment:
    """Camera- and epoch-scoped local track segment (Technical Plan p. 7)."""

    segment_id: str
    camera_id: str
    tracker_epoch: int
    start_sec: float
    end_sec: float
    start_at: Optional[str] = None
    end_at: Optional[str] = None
    coverage_state: str = "complete"
    model_version: str = "yolo11n.pt"
    samples: int = 0
    mean_conf: float = 0.0
    clock_uncertainty_ms: Optional[float] = None
    thumbnail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class EvidenceRef:
    """Reference to a video clip supporting an event or candidate link (Technical Plan p. 7)."""

    evidence_id: str
    camera_id: str
    recording_locator: str
    clip_interval: dict[str, Any]
    status: str = "available"
    expires_at: Optional[str] = None

    def __post_init__(self) -> None:
        if self.status not in VALID_EVIDENCE_STATUSES:
            raise ValueError(f"Invalid evidence status: {self.status}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RuleEvent:
    """Versioned event timeline record (Technical Plan pp. 6-7 & Section 3.4)."""

    event_id: str
    event_type: str
    rule_id: str
    rule_version: str
    camera_id: str
    zone_id: Optional[str]
    segment_id: Optional[str]
    observed_interval: dict[str, Any]
    evidence_refs: list[dict[str, Any]] = field(default_factory=list)
    quality_state: str = "valid"
    review_state: str = "pending"
    severity: str = "review"
    description: str = ""
    clock_uncertainty_ms: Optional[float] = None
    coverage_gaps: list[dict[str, Any]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    related_candidate_links: list[dict[str, Any]] = field(default_factory=list)
    event_confidence: Optional[float] = None
    confirmed_intervals: list[dict[str, Any]] = field(default_factory=list)
    missing_intervals: list[dict[str, Any]] = field(default_factory=list)
    uncertain_boundaries: bool = False
    detection_source: str = "rule_engine"
    event_status: str = "active"
    created_at: Optional[str] = None

    def __post_init__(self) -> None:
        if self.review_state not in VALID_REVIEW_STATES:
            raise ValueError(f"Invalid review_state: {self.review_state}")
        if self.quality_state not in VALID_QUALITY_STATES:
            raise ValueError(f"Invalid quality_state: {self.quality_state}")
        if self.event_status not in VALID_EVENT_STATUSES:
            raise ValueError(f"Invalid event_status: {self.event_status}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def build_evidence_ref(
    camera_id: str,
    recording_locator: Optional[str],
    start_sec: float,
    end_sec: float,
    *,
    pad_before_sec: float = 2.0,
    pad_after_sec: float = 2.0,
    base_unix: Optional[float] = None,
    status: Optional[str] = None,
    ttl_seconds: Optional[float] = 900.0,
    now_unix: Optional[float] = None,
    start_frame: Optional[int] = None,
    end_frame: Optional[int] = None,
) -> EvidenceRef:
    """Build an EvidenceRef with padded clip interval, optional frames, and honest availability.

    When ``recording_locator`` is empty or ``None``, ``status`` defaults to ``"unavailable"``
    so the system never fabricates fake playable media references.
    """
    locator = str(recording_locator or "").strip()
    effective_status = status if status is not None else ("available" if locator else "unavailable")
    clip_start = max(0.0, round(float(start_sec) - float(pad_before_sec), 3))
    clip_end = max(clip_start, round(float(end_sec) + float(pad_after_sec), 3))
    interval: dict[str, Any] = {
        "start_sec": clip_start,
        "end_sec": clip_end,
        "duration_sec": round(clip_end - clip_start, 3),
    }
    if start_frame is not None:
        interval["start_frame"] = int(start_frame)
    if end_frame is not None:
        interval["end_frame"] = int(end_frame)
    if base_unix is not None and math.isfinite(float(base_unix)):
        interval["start_at"] = utc_iso(float(base_unix) + clip_start)
        interval["end_at"] = utc_iso(float(base_unix) + clip_end)
    expires_at = None
    if ttl_seconds is not None and now_unix is not None:
        expires_at = utc_iso(float(now_unix) + float(ttl_seconds))
    return EvidenceRef(
        evidence_id=make_evidence_id(camera_id, locator or "unavailable", clip_start, clip_end),
        camera_id=camera_id,
        recording_locator=locator,
        clip_interval=interval,
        status=effective_status,
        expires_at=expires_at,
    )
