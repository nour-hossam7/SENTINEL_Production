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
    """Versioned event timeline record (Technical Plan pp. 6-7)."""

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

    def __post_init__(self) -> None:
        if self.review_state not in VALID_REVIEW_STATES:
            raise ValueError(f"Invalid review_state: {self.review_state}")
        if self.quality_state not in VALID_QUALITY_STATES:
            raise ValueError(f"Invalid quality_state: {self.quality_state}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def build_evidence_ref(
    camera_id: str,
    recording_locator: str,
    start_sec: float,
    end_sec: float,
    *,
    pad_before_sec: float = 2.0,
    pad_after_sec: float = 2.0,
    base_unix: Optional[float] = None,
    status: str = "available",
    ttl_seconds: Optional[float] = 900.0,
    now_unix: Optional[float] = None,
) -> EvidenceRef:
    """Build an EvidenceRef with padded clip interval and optional expiry."""
    clip_start = max(0.0, round(float(start_sec) - float(pad_before_sec), 3))
    clip_end = max(clip_start, round(float(end_sec) + float(pad_after_sec), 3))
    interval: dict[str, Any] = {
        "start_sec": clip_start,
        "end_sec": clip_end,
        "duration_sec": round(clip_end - clip_start, 3),
    }
    if base_unix is not None and math.isfinite(float(base_unix)):
        interval["start_at"] = utc_iso(float(base_unix) + clip_start)
        interval["end_at"] = utc_iso(float(base_unix) + clip_end)
    expires_at = None
    if ttl_seconds is not None and now_unix is not None:
        expires_at = utc_iso(float(now_unix) + float(ttl_seconds))
    return EvidenceRef(
        evidence_id=make_evidence_id(camera_id, recording_locator, clip_start, clip_end),
        camera_id=camera_id,
        recording_locator=recording_locator,
        clip_interval=interval,
        status=status,
        expires_at=expires_at,
    )
