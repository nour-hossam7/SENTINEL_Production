"""Person 2 Versioned Rule Engine & Event Detection Module.

Implements reproducible, event-time detection rules per SENTINEL Technical Plan (pp. 6-7):
  - Zone Dwell Detection (dwell duration, debounce, cooldown, coverage-gap interruption)
  - Aggregate Occupancy Counting (active counts, explicit `unavailable` marking during gaps)
  - Deterministic idempotent event keys to prevent duplicate event generation on replay
  - Structured RuleEvent + EvidenceRef timeline output
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass
import math
from typing import Any, Optional

from .metadata import (
    RuleEvent,
    build_evidence_ref,
    make_idempotent_event_id,
    utc_iso,
)


@dataclass(frozen=True)
class ZoneDwellRule:
    """Versioned rectangular zone-dwell rule (normalized [0, 1] image coordinates)."""

    rule_id: str
    zone_id: str
    camera_id: str
    xyxy: tuple[float, float, float, float]
    dwell_seconds: float = 2.0
    debounce_seconds: float = 0.0
    cooldown_seconds: float = 10.0
    min_confidence: float = 0.25
    rule_version: str = "1.0.0"

    def __post_init__(self) -> None:
        x1, y1, x2, y2 = (float(v) for v in self.xyxy)
        if not (0.0 <= x1 < x2 <= 1.0 and 0.0 <= y1 < y2 <= 1.0):
            raise ValueError(f"Zone xyxy must satisfy 0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1: {self.xyxy}")
        if self.dwell_seconds <= 0 or not math.isfinite(self.dwell_seconds):
            raise ValueError("dwell_seconds must be positive")
        if self.debounce_seconds < 0 or self.cooldown_seconds < 0:
            raise ValueError("debounce_seconds and cooldown_seconds must be nonnegative")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class AggregateOccupancyRule:
    """Versioned aggregate occupancy counting and threshold alert rule."""

    rule_id: str
    camera_id: str
    threshold: int = 5
    cooldown_seconds: float = 10.0
    min_confidence: float = 0.25
    zone_id: Optional[str] = None
    zone_xyxy: Optional[tuple[float, float, float, float]] = None
    rule_version: str = "1.0.0"

    def __post_init__(self) -> None:
        if self.threshold < 1:
            raise ValueError("threshold must be at least 1")
        if self.cooldown_seconds < 0:
            raise ValueError("cooldown_seconds must be nonnegative")
        if self.zone_xyxy is not None:
            x1, y1, x2, y2 = (float(v) for v in self.zone_xyxy)
            if not (0.0 <= x1 < x2 <= 1.0 and 0.0 <= y1 < y2 <= 1.0):
                raise ValueError(f"zone_xyxy invalid: {self.zone_xyxy}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _gap_bounds(gap: dict[str, Any]) -> tuple[Optional[float], Optional[float]]:
    start = gap.get("start_sec")
    end = gap.get("end_sec")
    if start is None:
        start = gap.get("start_timestamp")
    if end is None:
        end = gap.get("end_timestamp")
    start_f = float(start) if start is not None else None
    end_f = float(end) if end is not None else float("inf")
    return start_f, end_f


def _gaps_for_camera(coverage_gaps: list[dict[str, Any]], camera_id: str) -> list[dict[str, Any]]:
    return [
        gap for gap in coverage_gaps
        if (gap.get("camera_id") or gap.get("camera")) == camera_id
    ]


def _overlapping_gaps(
    cam_gaps: list[dict[str, Any]],
    start_sec: float,
    end_sec: float,
) -> list[dict[str, Any]]:
    lo = min(start_sec, end_sec)
    hi = max(start_sec, end_sec)
    hits = []
    for gap in cam_gaps:
        gs, ge = _gap_bounds(gap)
        if gs is None:
            continue
        if gs <= hi and ge >= lo:
            hits.append(gap)
    return hits


def _timestamp_in_gap(cam_gaps: list[dict[str, Any]], ts: float) -> list[dict[str, Any]]:
    return _overlapping_gaps(cam_gaps, ts, ts)


def _normalized_foot_point(
    obs: dict[str, Any],
    camera_resolutions: dict[str, tuple[int, int]],
) -> Optional[tuple[float, float]]:
    """Return normalized (foot_x, foot_y) in [0, 1] from pixel or normalized box."""
    box = obs.get("box")
    if not box or len(box) != 4:
        return None
    x1, y1, x2, y2 = (float(v) for v in box)
    if x2 <= x1 or y2 <= y1:
        return None
    # Allow already-normalized boxes if all values <= 1.0 and explicitly marked or no resolution given.
    cam = obs.get("camera") or obs.get("camera_id")
    res = obs.get("frame_size") or camera_resolutions.get(cam)
    if res is not None:
        width, height = float(res[0]), float(res[1])
        if width <= 0 or height <= 0:
            return None
        return (x1 + x2) / (2.0 * width), y2 / height
    if 0.0 <= x1 and x2 <= 1.0 and 0.0 <= y1 and y2 <= 1.0:
        return (x1 + x2) / 2.0, y2
    return None


def _point_in_rect(point: Optional[tuple[float, float]], xyxy: tuple[float, float, float, float]) -> bool:
    if point is None:
        return False
    px, py = point
    zx1, zy1, zx2, zy2 = xyxy
    return zx1 <= px <= zx2 and zy1 <= py <= zy2


def deduplicate_events(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Preserve order while removing duplicate events sharing the same event_id."""
    seen: set[str] = set()
    unique: list[dict[str, Any]] = []
    for ev in events:
        key = str(ev.get("event_id") or "")
        if key and key in seen:
            continue
        if key:
            seen.add(key)
        unique.append(ev)
    return unique


class RuleEngine:
    """Deterministic, versioned, coverage-gap-aware event rule engine."""

    def __init__(
        self,
        *,
        site_id: str = "default_site",
        zone_rules: Optional[list[ZoneDwellRule]] = None,
        occupancy_rules: Optional[list[AggregateOccupancyRule]] = None,
        camera_resolutions: Optional[dict[str, tuple[int, int]]] = None,
        recording_locators: Optional[dict[str, str]] = None,
        camera_clock_uncertainty_ms: Optional[dict[str, float]] = None,
        base_unix: Optional[float] = None,
    ):
        self.site_id = site_id
        self.zone_rules = list(zone_rules or [])
        self.occupancy_rules = list(occupancy_rules or [])
        self.camera_resolutions = dict(camera_resolutions or {})
        self.recording_locators = dict(recording_locators or {})
        self.camera_clock_uncertainty_ms = dict(camera_clock_uncertainty_ms or {})
        self.base_unix = base_unix

    def evaluate(
        self,
        observations: list[dict[str, Any]],
        *,
        coverage_gaps: Optional[list[dict[str, Any]]] = None,
        now_unix: Optional[float] = None,
    ) -> dict[str, Any]:
        """Evaluate all configured rules in event time and return events + occupancy timeline."""
        gaps = list(coverage_gaps or [])
        dwell_events = self._evaluate_zone_dwell(observations, gaps, now_unix=now_unix)
        occ_events, occupancy_timeline = self._evaluate_aggregate_occupancy(
            observations, gaps, now_unix=now_unix
        )
        all_events = deduplicate_events(
            sorted(
                [ev.to_dict() for ev in (dwell_events + occ_events)],
                key=lambda e: (
                    float(e["observed_interval"]["start_sec"]),
                    str(e["camera_id"]),
                    str(e["event_id"]),
                ),
            )
        )
        return {
            "events": all_events,
            "occupancy_timeline": occupancy_timeline,
            "summary": {
                "site_id": self.site_id,
                "total_events": len(all_events),
                "zone_dwell_events": sum(1 for e in all_events if e["event_type"] == "zone_dwell"),
                "aggregate_occupancy_events": sum(
                    1 for e in all_events if e["event_type"] == "aggregate_occupancy"
                ),
                "occupancy_samples": len(occupancy_timeline),
                "occupancy_unavailable_samples": sum(
                    1 for row in occupancy_timeline if row["coverage_state"] == "unavailable"
                ),
            },
        }

    def _evaluate_zone_dwell(
        self,
        observations: list[dict[str, Any]],
        coverage_gaps: list[dict[str, Any]],
        *,
        now_unix: Optional[float],
    ) -> list[RuleEvent]:
        events: list[RuleEvent] = []
        if not self.zone_rules:
            return events

        by_cam_seg: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        for obs in observations:
            cam = str(obs.get("camera") or obs.get("camera_id") or "")
            seg = str(obs.get("key") or obs.get("segment_id") or "")
            if not cam or not seg:
                continue
            by_cam_seg[(cam, seg)].append(obs)

        for rule in self.zone_rules:
            cam_gaps = _gaps_for_camera(coverage_gaps, rule.camera_id)
            locator = self.recording_locators.get(rule.camera_id, f"{rule.camera_id}.mp4")
            cam_unc_ms = self.camera_clock_uncertainty_ms.get(rule.camera_id)

            for (cam, seg_id), seg_obs in sorted(by_cam_seg.items()):
                if cam != rule.camera_id:
                    continue
                ordered = sorted(seg_obs, key=lambda o: (float(o["time"]), int(o.get("frame", 0))))
                inside_since: Optional[float] = None
                last_inside_time: Optional[float] = None
                last_obs_time: Optional[float] = None
                last_fired_end: float = -float("inf")
                fired_for_current_visit = False
                visit_index = 0
                visit_unc_ms = cam_unc_ms

                for obs in ordered:
                    ts = float(obs["time"])
                    if obs.get("clock_uncertainty_ms") is not None:
                        visit_unc_ms = float(obs["clock_uncertainty_ms"])

                    # Coverage gap between prior observation and current observation interrupts dwell!
                    if last_obs_time is not None and _overlapping_gaps(cam_gaps, last_obs_time, ts):
                        inside_since = None
                        last_inside_time = None
                        fired_for_current_visit = False

                    # Observation inside an active gap is invalid for dwell accumulation.
                    if _timestamp_in_gap(cam_gaps, ts):
                        inside_since = None
                        last_inside_time = None
                        fired_for_current_visit = False
                        last_obs_time = ts
                        continue

                    conf = float(obs.get("conf", 1.0))
                    if conf < rule.min_confidence:
                        last_obs_time = ts
                        continue

                    foot = _normalized_foot_point(obs, self.camera_resolutions)
                    is_inside = _point_in_rect(foot, rule.xyxy)

                    if is_inside:
                        if inside_since is None:
                            inside_since = ts
                            fired_for_current_visit = False
                            visit_index += 1
                        last_inside_time = ts
                        dwell_elapsed = ts - inside_since
                        if (
                            not fired_for_current_visit
                            and dwell_elapsed >= rule.dwell_seconds
                            and (ts - last_fired_end) >= rule.cooldown_seconds
                        ):
                            ev_id = make_idempotent_event_id(
                                self.site_id,
                                rule.rule_id,
                                rule.rule_version,
                                rule.camera_id,
                                rule.zone_id,
                                seg_id,
                                f"visit-{visit_index}-start-{round(inside_since, 2)}",
                            )
                            evidence = build_evidence_ref(
                                rule.camera_id,
                                locator,
                                inside_since,
                                ts,
                                base_unix=self.base_unix,
                                now_unix=now_unix,
                            )
                            interval = {
                                "start_sec": round(inside_since, 3),
                                "end_sec": round(ts, 3),
                                "duration_sec": round(dwell_elapsed, 3),
                                "start_at": utc_iso(self.base_unix + inside_since) if self.base_unix is not None else None,
                                "end_at": utc_iso(self.base_unix + ts) if self.base_unix is not None else None,
                            }
                            nearby_gaps = _overlapping_gaps(cam_gaps, inside_since - 1.0, ts + 1.0)
                            quality = "partial" if nearby_gaps else "valid"
                            events.append(
                                RuleEvent(
                                    event_id=ev_id,
                                    event_type="zone_dwell",
                                    rule_id=rule.rule_id,
                                    rule_version=rule.rule_version,
                                    camera_id=rule.camera_id,
                                    zone_id=rule.zone_id,
                                    segment_id=seg_id,
                                    observed_interval=interval,
                                    evidence_refs=[evidence.to_dict()],
                                    quality_state=quality,
                                    review_state="pending",
                                    severity="review",
                                    description=(
                                        f"Zone '{rule.zone_id}': segment {seg_id} dwelled for "
                                        f"{dwell_elapsed:.1f}s (threshold {rule.dwell_seconds:.1f}s); "
                                        "operator review required."
                                    ),
                                    clock_uncertainty_ms=visit_unc_ms,
                                    coverage_gaps=nearby_gaps,
                                    metadata={
                                        "dwell_seconds": round(dwell_elapsed, 3),
                                        "threshold_seconds": rule.dwell_seconds,
                                        "debounce_seconds": rule.debounce_seconds,
                                        "cooldown_seconds": rule.cooldown_seconds,
                                    },
                                )
                            )
                            fired_for_current_visit = True
                            last_fired_end = ts
                    else:
                        if inside_since is not None and last_inside_time is not None:
                            if (ts - last_inside_time) > rule.debounce_seconds:
                                inside_since = None
                                last_inside_time = None
                                fired_for_current_visit = False

                    last_obs_time = ts

        return events

    def _evaluate_aggregate_occupancy(
        self,
        observations: list[dict[str, Any]],
        coverage_gaps: list[dict[str, Any]],
        *,
        now_unix: Optional[float],
    ) -> tuple[list[RuleEvent], list[dict[str, Any]]]:
        events: list[RuleEvent] = []
        timeline: list[dict[str, Any]] = []
        if not self.occupancy_rules:
            return events, timeline

        for rule in self.occupancy_rules:
            cam_gaps = _gaps_for_camera(coverage_gaps, rule.camera_id)
            locator = self.recording_locators.get(rule.camera_id, f"{rule.camera_id}.mp4")
            cam_unc_ms = self.camera_clock_uncertainty_ms.get(rule.camera_id)

            by_time: dict[float, set[str]] = defaultdict(set)
            for obs in observations:
                cam = str(obs.get("camera") or obs.get("camera_id") or "")
                if cam != rule.camera_id:
                    continue
                if float(obs.get("conf", 1.0)) < rule.min_confidence:
                    continue
                if rule.zone_xyxy is not None:
                    foot = _normalized_foot_point(obs, self.camera_resolutions)
                    if not _point_in_rect(foot, rule.zone_xyxy):
                        continue
                ts = round(float(obs["time"]), 3)
                seg = str(obs.get("key") or obs.get("segment_id") or "")
                if seg:
                    by_time[ts].add(seg)

            # Ensure coverage gaps themselves appear as explicit unavailable intervals even with 0 observations.
            gap_markers_added: set[float] = set()
            for gap in cam_gaps:
                gs, ge = _gap_bounds(gap)
                if gs is not None and round(gs, 3) not in by_time:
                    gap_markers_added.add(round(gs, 3))

            all_timestamps = sorted(set(by_time.keys()) | gap_markers_added)
            last_fired: float = -float("inf")
            occurrence_num = 0

            for ts in all_timestamps:
                active_gaps = _timestamp_in_gap(cam_gaps, ts)
                if active_gaps:
                    timeline.append({
                        "camera_id": rule.camera_id,
                        "zone_id": rule.zone_id,
                        "rule_id": rule.rule_id,
                        "rule_version": rule.rule_version,
                        "time_sec": ts,
                        "time_at": utc_iso(self.base_unix + ts) if self.base_unix is not None else None,
                        "count": None,
                        "coverage_state": "unavailable",
                        "coverage_gaps": active_gaps,
                    })
                    continue

                segments = sorted(by_time.get(ts, set()))
                count = len(segments)
                timeline.append({
                    "camera_id": rule.camera_id,
                    "zone_id": rule.zone_id,
                    "rule_id": rule.rule_id,
                    "rule_version": rule.rule_version,
                    "time_sec": ts,
                    "time_at": utc_iso(self.base_unix + ts) if self.base_unix is not None else None,
                    "count": count,
                    "coverage_state": "available",
                    "coverage_gaps": [],
                })

                if count >= rule.threshold and (ts - last_fired) >= rule.cooldown_seconds:
                    occurrence_num += 1
                    bucket = f"occ-{int(ts // max(1.0, rule.cooldown_seconds)) if rule.cooldown_seconds > 0 else occurrence_num}"
                    ev_id = make_idempotent_event_id(
                        self.site_id,
                        rule.rule_id,
                        rule.rule_version,
                        rule.camera_id,
                        rule.zone_id,
                        None,
                        bucket,
                    )
                    evidence = build_evidence_ref(
                        rule.camera_id,
                        locator,
                        ts,
                        ts,
                        base_unix=self.base_unix,
                        now_unix=now_unix,
                    )
                    interval = {
                        "start_sec": ts,
                        "end_sec": ts,
                        "duration_sec": 0.0,
                        "start_at": utc_iso(self.base_unix + ts) if self.base_unix is not None else None,
                        "end_at": utc_iso(self.base_unix + ts) if self.base_unix is not None else None,
                    }
                    events.append(
                        RuleEvent(
                            event_id=ev_id,
                            event_type="aggregate_occupancy",
                            rule_id=rule.rule_id,
                            rule_version=rule.rule_version,
                            camera_id=rule.camera_id,
                            zone_id=rule.zone_id,
                            segment_id=None,
                            observed_interval=interval,
                            evidence_refs=[evidence.to_dict()],
                            quality_state="valid",
                            review_state="pending",
                            severity="review",
                            description=(
                                f"Aggregate occupancy on {rule.camera_id}"
                                f"{f' ({rule.zone_id})' if rule.zone_id else ''}: "
                                f"{count} active track segments (threshold {rule.threshold})."
                            ),
                            clock_uncertainty_ms=cam_unc_ms,
                            coverage_gaps=[],
                            metadata={
                                "observed_count": count,
                                "threshold": rule.threshold,
                                "active_segments": segments,
                            },
                        )
                    )
                    last_fired = ts

        return events, timeline
