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
    max_observation_gap_sec: Optional[float] = None

    def __post_init__(self) -> None:
        x1, y1, x2, y2 = (float(v) for v in self.xyxy)
        if not (0.0 <= x1 < x2 <= 1.0 and 0.0 <= y1 < y2 <= 1.0):
            raise ValueError(f"Zone xyxy must satisfy 0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1: {self.xyxy}")
        if self.dwell_seconds <= 0 or not math.isfinite(self.dwell_seconds):
            raise ValueError("dwell_seconds must be positive")
        if self.debounce_seconds < 0 or self.cooldown_seconds < 0:
            raise ValueError("debounce_seconds and cooldown_seconds must be nonnegative")
        if self.max_observation_gap_sec is not None and (
            not math.isfinite(float(self.max_observation_gap_sec)) or float(self.max_observation_gap_sec) <= 0
        ):
            raise ValueError("max_observation_gap_sec must be positive or None")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class AggregateOccupancyRule:
    """Versioned aggregate occupancy counting and threshold alert rule.

    Supports single-camera counting (default via ``camera_id``) as well as
    multi-camera / overlapping-camera zone occupancy via ``camera_ids`` and
    ``overlapping_cameras=True``.
    """

    rule_id: str
    camera_id: str
    threshold: int = 5
    cooldown_seconds: float = 10.0
    min_confidence: float = 0.25
    zone_id: Optional[str] = None
    zone_xyxy: Optional[tuple[float, float, float, float]] = None
    rule_version: str = "1.0.0"
    camera_ids: Optional[tuple[str, ...]] = None
    overlapping_cameras: bool = False

    def __post_init__(self) -> None:
        if self.threshold < 1:
            raise ValueError("threshold must be at least 1")
        if self.cooldown_seconds < 0:
            raise ValueError("cooldown_seconds must be nonnegative")
        if self.zone_xyxy is not None:
            x1, y1, x2, y2 = (float(v) for v in self.zone_xyxy)
            if not (0.0 <= x1 < x2 <= 1.0 and 0.0 <= y1 < y2 <= 1.0):
                raise ValueError(f"zone_xyxy invalid: {self.zone_xyxy}")
        if self.camera_ids is not None and len(self.camera_ids) == 0:
            raise ValueError("camera_ids must be non-empty when provided")

    @property
    def effective_cameras(self) -> tuple[str, ...]:
        if self.camera_ids:
            return tuple(self.camera_ids)
        return (self.camera_id,)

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
    box = obs.get("box") or obs.get("bbox")
    if not box or len(box) != 4:
        return None
    x1, y1, x2, y2 = (float(v) for v in box)
    if not all(math.isfinite(v) for v in (x1, y1, x2, y2)):
        return None
    if x2 <= x1 or y2 <= y1:
        return None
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


def merge_or_update_events(
    existing_events: list[dict[str, Any]],
    incoming_events: list[dict[str, Any]],
) -> dict[str, Any]:
    """Idempotently merge incoming events into existing timeline with update semantics.

    Events with an existing ``event_id`` are updated only if fields such as
    ``event_status``, ``metadata``, or ``review_state`` changed; identical replays
    are counted as suppressed duplicates.
    """
    by_id: dict[str, dict[str, Any]] = {}
    order: list[str] = []
    for ev in existing_events:
        key = str(ev.get("event_id") or "")
        if not key:
            continue
        if key not in by_id:
            order.append(key)
        by_id[key] = dict(ev)

    added = 0
    updated = 0
    duplicates_suppressed = 0
    for ev in incoming_events:
        key = str(ev.get("event_id") or "")
        if not key:
            continue
        if key not in by_id:
            by_id[key] = dict(ev)
            order.append(key)
            added += 1
        else:
            current = by_id[key]
            # Preserve an explicit operator review decision if already made.
            merged = dict(ev)
            if current.get("review_state") in {"confirmed", "rejected", "uncertain"} and merged.get("review_state") == "pending":
                merged["review_state"] = current["review_state"]
            if merged == current:
                duplicates_suppressed += 1
            else:
                by_id[key] = merged
                updated += 1

    return {
        "events": [by_id[k] for k in order],
        "added": added,
        "updated": updated,
        "duplicates_suppressed": duplicates_suppressed,
    }


def _related_links_for_segments(
    segment_ids: set[str],
    association_result: Optional[dict[str, Any]],
) -> list[dict[str, Any]]:
    if not association_result or not segment_ids:
        return []
    links = []
    for cand in association_result.get("candidates", []):
        if cand.get("source") in segment_ids or cand.get("target") in segment_ids:
            if cand.get("outcome") in {"confirmed", "uncertain"}:
                links.append({
                    "source": cand.get("source"),
                    "target": cand.get("target"),
                    "camera_from": cand.get("camera_from"),
                    "camera_to": cand.get("camera_to"),
                    "outcome": cand.get("outcome"),
                    "score": cand.get("score"),
                })
    return links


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
        detection_source: str = "yolo11n+bytetrack",
    ):
        self.site_id = site_id
        self.zone_rules = list(zone_rules or [])
        self.occupancy_rules = list(occupancy_rules or [])
        self.camera_resolutions = dict(camera_resolutions or {})
        self.recording_locators = dict(recording_locators or {})
        self.camera_clock_uncertainty_ms = dict(camera_clock_uncertainty_ms or {})
        self.base_unix = base_unix
        self.detection_source = detection_source

    def evaluate(
        self,
        observations: list[dict[str, Any]],
        *,
        coverage_gaps: Optional[list[dict[str, Any]]] = None,
        now_unix: Optional[float] = None,
        association_result: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        """Evaluate all configured rules in event time and return events + occupancy timeline."""
        gaps = list(coverage_gaps or [])
        dwell_events = self._evaluate_zone_dwell(
            observations, gaps, now_unix=now_unix, association_result=association_result
        )
        occ_events, occupancy_timeline = self._evaluate_aggregate_occupancy(
            observations, gaps, now_unix=now_unix, association_result=association_result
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
                "occupancy_partial_samples": sum(
                    1 for row in occupancy_timeline if row["coverage_state"] == "partial"
                ),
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
        association_result: Optional[dict[str, Any]],
    ) -> list[RuleEvent]:
        events: list[RuleEvent] = []
        if not self.zone_rules:
            return events

        created_iso = utc_iso(now_unix)
        by_cam_seg: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        for obs in observations:
            cam = str(obs.get("camera") or obs.get("camera_id") or "")
            seg = str(obs.get("key") or obs.get("track_segment_id") or obs.get("segment_id") or "")
            if not cam or not seg:
                continue
            ts_raw = obs.get("time", obs.get("frame_timestamp"))
            try:
                ts_val = float(ts_raw)
                if not math.isfinite(ts_val):
                    continue
            except (TypeError, ValueError):
                continue
            by_cam_seg[(cam, seg)].append(obs)

        for rule in self.zone_rules:
            cam_gaps = _gaps_for_camera(coverage_gaps, rule.camera_id)
            locator = self.recording_locators.get(rule.camera_id)
            cam_unc_ms = self.camera_clock_uncertainty_ms.get(rule.camera_id)

            for (cam, seg_id), seg_obs in sorted(by_cam_seg.items()):
                if cam != rule.camera_id:
                    continue
                ordered = sorted(
                    seg_obs,
                    key=lambda o: (
                        float(o.get("time", o.get("frame_timestamp", 0.0))),
                        int(o.get("frame", o.get("frame_id", 0))),
                    ),
                )
                inside_since: Optional[float] = None
                inside_start_frame: Optional[int] = None
                last_inside_time: Optional[float] = None
                last_inside_frame: Optional[int] = None
                last_obs_time: Optional[float] = None
                last_fired_end: float = -float("inf")
                fired_event_idx: Optional[int] = None
                visit_index = 0
                visit_unc_ms = cam_unc_ms
                visit_confs: list[float] = []
                visit_missing_intervals: list[dict[str, Any]] = []

                def _finalize_visit_event(
                    *,
                    exit_detected: bool,
                    exit_time: Optional[float],
                    interrupted_by_gap: bool,
                    extra_missing: Optional[dict[str, Any]] = None,
                ) -> None:
                    nonlocal fired_event_idx
                    if fired_event_idx is None:
                        return
                    ev = events[fired_event_idx]
                    visit_end = last_inside_time if last_inside_time is not None else ev.observed_interval["end_sec"]
                    visit_dur = round(max(0.0, visit_end - ev.observed_interval["start_sec"]), 3)
                    missing_list = list(ev.missing_intervals)
                    if extra_missing is not None:
                        missing_list.append(extra_missing)
                    uncertain_bound = ev.uncertain_boundaries or interrupted_by_gap or (not exit_detected)
                    new_status = "incomplete" if interrupted_by_gap else ("closed" if exit_detected else "active")
                    new_quality = "partial" if (interrupted_by_gap or ev.coverage_gaps or missing_list) else ev.quality_state
                    meta = dict(ev.metadata)
                    meta.update({
                        "visit_end_sec": round(visit_end, 3),
                        "visit_duration_sec": visit_dur,
                        "exit_detected": exit_detected,
                        "exit_time_sec": round(exit_time, 3) if exit_time is not None else None,
                    })
                    events[fired_event_idx] = RuleEvent(
                        event_id=ev.event_id,
                        event_type=ev.event_type,
                        rule_id=ev.rule_id,
                        rule_version=ev.rule_version,
                        camera_id=ev.camera_id,
                        zone_id=ev.zone_id,
                        segment_id=ev.segment_id,
                        observed_interval=ev.observed_interval,
                        evidence_refs=ev.evidence_refs,
                        quality_state=new_quality,
                        review_state=ev.review_state,
                        severity=ev.severity,
                        description=ev.description,
                        clock_uncertainty_ms=ev.clock_uncertainty_ms,
                        coverage_gaps=ev.coverage_gaps,
                        metadata=meta,
                        related_candidate_links=ev.related_candidate_links,
                        event_confidence=ev.event_confidence,
                        confirmed_intervals=[{
                            "start_sec": ev.observed_interval["start_sec"],
                            "end_sec": round(visit_end, 3),
                            "duration_sec": visit_dur,
                        }],
                        missing_intervals=missing_list,
                        uncertain_boundaries=uncertain_bound,
                        detection_source=ev.detection_source,
                        event_status=new_status,
                        created_at=ev.created_at,
                    )
                    fired_event_idx = None

                for obs in ordered:
                    ts = float(obs.get("time", obs.get("frame_timestamp")))
                    frame_no = obs.get("frame", obs.get("frame_id"))
                    if obs.get("clock_uncertainty_ms") is not None:
                        visit_unc_ms = float(obs["clock_uncertainty_ms"])
                    elif obs.get("timestamp_uncertainty_ms") is not None:
                        visit_unc_ms = float(obs["timestamp_uncertainty_ms"])

                    # 1. Explicit camera coverage gap interrupts dwell (never invent presence).
                    bridged_gaps = (
                        _overlapping_gaps(cam_gaps, last_obs_time, ts)
                        if last_obs_time is not None
                        else []
                    )
                    if bridged_gaps:
                        _finalize_visit_event(
                            exit_detected=False,
                            exit_time=None,
                            interrupted_by_gap=True,
                            extra_missing={
                                "start_sec": round(last_obs_time, 3),
                                "end_sec": round(ts, 3),
                                "reason": "camera_coverage_gap",
                            },
                        )
                        inside_since = None
                        inside_start_frame = None
                        last_inside_time = None
                        last_inside_frame = None
                        visit_confs.clear()
                        visit_missing_intervals.clear()

                    # 2. Unobserved missing-observation interval exceeding max_observation_gap_sec interrupts dwell.
                    elif (
                        last_obs_time is not None
                        and rule.max_observation_gap_sec is not None
                        and (ts - last_obs_time) > rule.max_observation_gap_sec
                    ):
                        missing_rec = {
                            "start_sec": round(last_obs_time, 3),
                            "end_sec": round(ts, 3),
                            "duration_sec": round(ts - last_obs_time, 3),
                            "reason": "missing_observations",
                        }
                        _finalize_visit_event(
                            exit_detected=False,
                            exit_time=None,
                            interrupted_by_gap=True,
                            extra_missing=missing_rec,
                        )
                        inside_since = None
                        inside_start_frame = None
                        last_inside_time = None
                        last_inside_frame = None
                        visit_confs.clear()
                        visit_missing_intervals.clear()

                    # Observation inside an active gap is invalid for dwell accumulation.
                    if _timestamp_in_gap(cam_gaps, ts):
                        _finalize_visit_event(
                            exit_detected=False,
                            exit_time=None,
                            interrupted_by_gap=True,
                        )
                        inside_since = None
                        inside_start_frame = None
                        last_inside_time = None
                        last_inside_frame = None
                        visit_confs.clear()
                        last_obs_time = ts
                        continue

                    conf = float(obs.get("conf", obs.get("confidence", 1.0)))
                    if conf < rule.min_confidence:
                        last_obs_time = ts
                        continue

                    foot = _normalized_foot_point(obs, self.camera_resolutions)
                    is_inside = _point_in_rect(foot, rule.xyxy)

                    if is_inside:
                        if inside_since is None:
                            inside_since = ts
                            inside_start_frame = int(frame_no) if frame_no is not None else None
                            fired_event_idx = None
                            visit_confs = []
                            visit_missing_intervals = []
                            visit_index += 1
                        last_inside_time = ts
                        last_inside_frame = int(frame_no) if frame_no is not None else None
                        visit_confs.append(conf)
                        dwell_elapsed = ts - inside_since
                        if (
                            fired_event_idx is None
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
                                start_frame=inside_start_frame,
                                end_frame=last_inside_frame,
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
                            mean_conf = round(sum(visit_confs) / len(visit_confs), 4) if visit_confs else None
                            related = _related_links_for_segments({seg_id}, association_result)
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
                                        "visit_end_sec": round(ts, 3),
                                        "visit_duration_sec": round(dwell_elapsed, 3),
                                        "exit_detected": False,
                                        "exit_time_sec": None,
                                    },
                                    related_candidate_links=related,
                                    event_confidence=mean_conf,
                                    confirmed_intervals=[{
                                        "start_sec": round(inside_since, 3),
                                        "end_sec": round(ts, 3),
                                        "duration_sec": round(dwell_elapsed, 3),
                                    }],
                                    missing_intervals=list(visit_missing_intervals),
                                    uncertain_boundaries=bool(nearby_gaps),
                                    detection_source=self.detection_source,
                                    event_status="active",
                                    created_at=created_iso,
                                )
                            )
                            fired_event_idx = len(events) - 1
                            last_fired_end = ts
                    else:
                        if inside_since is not None and last_inside_time is not None:
                            if (ts - last_inside_time) > rule.debounce_seconds:
                                _finalize_visit_event(
                                    exit_detected=True,
                                    exit_time=ts,
                                    interrupted_by_gap=False,
                                )
                                inside_since = None
                                inside_start_frame = None
                                last_inside_time = None
                                last_inside_frame = None
                                visit_confs.clear()

                    last_obs_time = ts

                # Track ended while still inside zone: finalize with latest confirmed observation.
                if fired_event_idx is not None:
                    _finalize_visit_event(
                        exit_detected=False,
                        exit_time=None,
                        interrupted_by_gap=False,
                    )

        return events

    def _evaluate_aggregate_occupancy(
        self,
        observations: list[dict[str, Any]],
        coverage_gaps: list[dict[str, Any]],
        *,
        now_unix: Optional[float],
        association_result: Optional[dict[str, Any]],
    ) -> tuple[list[RuleEvent], list[dict[str, Any]]]:
        events: list[RuleEvent] = []
        timeline: list[dict[str, Any]] = []
        if not self.occupancy_rules:
            return events, timeline

        created_iso = utc_iso(now_unix)
        mapping = (association_result or {}).get("mapping") or {}
        uncertain_pairs: set[tuple[str, str]] = set()
        for cand in (association_result or {}).get("candidates", []):
            if cand.get("outcome") == "uncertain":
                a_key, b_key = str(cand.get("source")), str(cand.get("target"))
                uncertain_pairs.add((a_key, b_key))
                uncertain_pairs.add((b_key, a_key))

        for rule in self.occupancy_rules:
            target_cameras = rule.effective_cameras
            target_cam_set = set(target_cameras)
            gaps_by_cam = {cam: _gaps_for_camera(coverage_gaps, cam) for cam in target_cameras}
            cam_unc_values = [
                self.camera_clock_uncertainty_ms[c]
                for c in target_cameras
                if c in self.camera_clock_uncertainty_ms and self.camera_clock_uncertainty_ms[c] is not None
            ]
            combined_unc_ms = max(cam_unc_values) if cam_unc_values else None

            by_time_cam: dict[float, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
            by_time_frames: dict[float, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
            by_time_confs: dict[float, list[float]] = defaultdict(list)

            for obs in observations:
                cam = str(obs.get("camera") or obs.get("camera_id") or "")
                if cam not in target_cam_set:
                    continue
                conf = float(obs.get("conf", obs.get("confidence", 1.0)))
                if conf < rule.min_confidence:
                    continue
                if rule.zone_xyxy is not None:
                    foot = _normalized_foot_point(obs, self.camera_resolutions)
                    if not _point_in_rect(foot, rule.zone_xyxy):
                        continue
                ts_raw = obs.get("time", obs.get("frame_timestamp"))
                try:
                    ts_f = float(ts_raw)
                    if not math.isfinite(ts_f):
                        continue
                except (TypeError, ValueError):
                    continue
                ts = round(ts_f, 3)
                seg = str(obs.get("key") or obs.get("track_segment_id") or obs.get("segment_id") or "")
                if seg:
                    by_time_cam[ts][cam].add(seg)
                    by_time_confs[ts].append(conf)
                    f_no = obs.get("frame", obs.get("frame_id"))
                    if f_no is not None:
                        by_time_frames[ts][cam].append(int(f_no))

            gap_markers_added: set[float] = set()
            for cam in target_cameras:
                for gap in gaps_by_cam[cam]:
                    gs, _ge = _gap_bounds(gap)
                    if gs is not None and round(gs, 3) not in by_time_cam:
                        gap_markers_added.add(round(gs, 3))

            all_timestamps = sorted(set(by_time_cam.keys()) | gap_markers_added)
            last_fired: float = -float("inf")
            occurrence_num = 0

            for ts in all_timestamps:
                unavailable_cams: list[str] = []
                active_gaps_at_ts: list[dict[str, Any]] = []
                for cam in target_cameras:
                    c_gaps = _timestamp_in_gap(gaps_by_cam[cam], ts)
                    if c_gaps:
                        unavailable_cams.append(cam)
                        active_gaps_at_ts.extend(c_gaps)
                available_cams = [c for c in target_cameras if c not in unavailable_cams]

                if not available_cams:
                    timeline.append({
                        "camera_id": rule.camera_id,
                        "camera_ids": list(target_cameras),
                        "zone_id": rule.zone_id,
                        "rule_id": rule.rule_id,
                        "rule_version": rule.rule_version,
                        "time_sec": ts,
                        "time_at": utc_iso(self.base_unix + ts) if self.base_unix is not None else None,
                        "count": None,
                        "observed_count": None,
                        "inferred_count": None,
                        "inferred_count_range": None,
                        "association_uncertainty": 0,
                        "active_cameras": [],
                        "unavailable_cameras": unavailable_cams,
                        "coverage_state": "unavailable",
                        "coverage_gaps": active_gaps_at_ts,
                    })
                    continue

                # Gather unique local track segments from available cameras only.
                per_cam_segs = {
                    cam: sorted(by_time_cam.get(ts, {}).get(cam, set()))
                    for cam in available_cams
                }
                segments = sorted({seg for segs in per_cam_segs.values() for seg in segs})
                observed_count = len(segments)
                max_single_cam = max((len(segs) for segs in per_cam_segs.values()), default=0)

                # Deduplicate overlapping cameras via confirmed cross-camera associations
                # and quantify uncertainty from active uncertain links.
                if rule.overlapping_cameras and len(target_cameras) > 1 and association_result:
                    confirmed_groups = {mapping.get(seg, seg) for seg in segments}
                    inferred_count = len(confirmed_groups)
                    # Count distinct uncertain cross-camera links connecting different confirmed groups.
                    uncertain_merges = 0
                    seen_unc_groups: set[tuple[str, str]] = set()
                    for i, sa in enumerate(segments):
                        for sb in segments[i + 1:]:
                            if (sa, sb) in uncertain_pairs:
                                ga, gb = mapping.get(sa, sa), mapping.get(sb, sb)
                                if ga != gb:
                                    edge = (min(ga, gb), max(ga, gb))
                                    if edge not in seen_unc_groups:
                                        seen_unc_groups.add(edge)
                                        uncertain_merges += 1
                    min_inferred = max(max_single_cam, inferred_count - uncertain_merges)
                    max_inferred: Optional[int] = None if unavailable_cams else observed_count
                    inferred_range: list[Optional[int]] = [min_inferred, max_inferred]
                else:
                    inferred_count = observed_count
                    uncertain_merges = 0
                    inferred_range = [observed_count, None if unavailable_cams else observed_count]

                cov_state = "partial" if unavailable_cams else "available"
                timeline.append({
                    "camera_id": rule.camera_id,
                    "camera_ids": list(target_cameras),
                    "zone_id": rule.zone_id,
                    "rule_id": rule.rule_id,
                    "rule_version": rule.rule_version,
                    "time_sec": ts,
                    "time_at": utc_iso(self.base_unix + ts) if self.base_unix is not None else None,
                    "count": observed_count,
                    "observed_count": observed_count,
                    "inferred_count": inferred_count,
                    "inferred_count_range": inferred_range,
                    "association_uncertainty": uncertain_merges,
                    "active_cameras": available_cams,
                    "unavailable_cameras": unavailable_cams,
                    "coverage_state": cov_state,
                    "coverage_gaps": active_gaps_at_ts,
                })

                effective_count = inferred_count if (rule.overlapping_cameras and len(target_cameras) > 1) else observed_count
                if effective_count >= rule.threshold and (ts - last_fired) >= rule.cooldown_seconds:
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
                    ev_refs = []
                    for cam in available_cams:
                        cam_frames = by_time_frames.get(ts, {}).get(cam, [])
                        ev_refs.append(
                            build_evidence_ref(
                                cam,
                                self.recording_locators.get(cam),
                                ts,
                                ts,
                                base_unix=self.base_unix,
                                now_unix=now_unix,
                                start_frame=min(cam_frames) if cam_frames else None,
                                end_frame=max(cam_frames) if cam_frames else None,
                            ).to_dict()
                        )
                    interval = {
                        "start_sec": ts,
                        "end_sec": ts,
                        "duration_sec": 0.0,
                        "start_at": utc_iso(self.base_unix + ts) if self.base_unix is not None else None,
                        "end_at": utc_iso(self.base_unix + ts) if self.base_unix is not None else None,
                    }
                    confs_at_ts = by_time_confs.get(ts, [])
                    mean_conf = round(sum(confs_at_ts) / len(confs_at_ts), 4) if confs_at_ts else None
                    related = _related_links_for_segments(set(segments), association_result)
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
                            evidence_refs=ev_refs,
                            quality_state="partial" if unavailable_cams else ("degraded" if uncertain_merges > 0 else "valid"),
                            review_state="pending",
                            severity="review",
                            description=(
                                f"Aggregate occupancy on {rule.camera_id}"
                                f"{f' ({rule.zone_id})' if rule.zone_id else ''}: "
                                f"observed={observed_count}, inferred={inferred_count} "
                                f"(threshold {rule.threshold})."
                            ),
                            clock_uncertainty_ms=combined_unc_ms,
                            coverage_gaps=active_gaps_at_ts,
                            metadata={
                                "observed_count": observed_count,
                                "inferred_count": inferred_count,
                                "inferred_count_range": inferred_range,
                                "association_uncertainty": uncertain_merges,
                                "threshold": rule.threshold,
                                "active_segments": segments,
                                "active_cameras": available_cams,
                                "unavailable_cameras": unavailable_cams,
                                "coverage_state": cov_state,
                            },
                            related_candidate_links=related,
                            event_confidence=mean_conf,
                            confirmed_intervals=[{"start_sec": ts, "end_sec": ts, "duration_sec": 0.0}],
                            missing_intervals=[
                                {
                                    "camera_id": c,
                                    "start_sec": ts,
                                    "end_sec": ts,
                                    "reason": "camera_coverage_gap",
                                }
                                for c in unavailable_cams
                            ],
                            uncertain_boundaries=bool(unavailable_cams or uncertain_merges > 0),
                            detection_source=self.detection_source,
                            event_status="incomplete" if unavailable_cams else "closed",
                            created_at=created_iso,
                        )
                    )
                    last_fired = ts

        return events, timeline
