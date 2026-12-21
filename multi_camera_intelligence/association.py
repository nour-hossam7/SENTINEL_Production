"""Person 2 Multi-Camera Association & Track Continuity Engine.

Links local camera track segments across cameras using appearance features,
timestamps, camera topology, coverage gaps, and explicit clock uncertainty.
Supports three explicit association outcomes:
  - confirmed: strong, unambiguous, physically plausible evidence
  - uncertain: insufficient, ambiguous, or timing/coverage-degraded evidence
  - rejected:  unrelated or physically inconsistent evidence

Unlinked and uncertain segments are NEVER forcibly merged.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import math
from typing import Any, Optional

import cv2
import numpy as np

from .metadata import build_evidence_ref


def compute_appearance_similarity(
    feat_a: Any,
    feat_b: Any,
    *,
    mode: str = "hsv",
) -> Optional[float]:
    """Compute bounded appearance similarity in [0, 1] (or cosine for embeddings)."""
    if feat_a is None or feat_b is None:
        return None
    a = np.asarray(feat_a, dtype=np.float32).reshape(-1)
    b = np.asarray(feat_b, dtype=np.float32).reshape(-1)
    if a.shape != b.shape or a.size == 0 or not np.any(a) or not np.any(b):
        return None
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        return None
    if mode in {"onnx", "resnet18", "cosine"}:
        denom = float(np.linalg.norm(a) * np.linalg.norm(b))
        if denom <= 0.0:
            return None
        cos_sim = float(np.clip(np.dot(a, b) / denom, -1.0, 1.0))
        # Monotonic mapping into [0, 1]: anti-correlated embeddings score 0.0.
        return round(max(0.0, cos_sim), 6)
    return float(np.clip(1.0 - cv2.compareHist(a, b, cv2.HISTCMP_BHATTACHARYYA), 0.0, 1.0))


@dataclass(frozen=True)
class AssociationConfig:
    """Calibratable configuration for cross-camera association and track continuity."""

    mode: str = "full"  # "full", "appearance_only", "no_link"
    appearance_mode: str = "hsv"  # "hsv", "onnx", "resnet18"
    confirm_appearance_min: float = 0.68
    confirm_score_min: float = 0.67
    uncertain_score_min: float = 0.50
    reject_appearance_min: float = 0.40
    appearance_weight: float = 0.82
    temporal_weight: float = 0.18
    ambiguity_margin: float = 0.06
    max_gap_sec: float = 25.0
    max_clock_uncertainty_ms: float = 2000.0
    default_clock_uncertainty_ms: float = 0.0
    max_world_speed: Optional[float] = None
    allowed_edges: Optional[list[list[str]]] = None
    allow_cross_camera_overlap: Optional[list[list[str]]] = None
    transition_rules: Optional[dict[tuple[str, str], dict[str, Any]]] = None
    require_no_coverage_gap_for_confirm: bool = False
    coverage_gap_confirm_penalty: float = 0.05
    min_segment_samples_for_confirm: int = 1
    zone_mismatch_penalty: float = 0.10
    require_zone_match_for_confirm: bool = False

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        if payload.get("transition_rules"):
            payload["transition_rules"] = {
                f"{src}->{dst}": rule for (src, dst), rule in self.transition_rules.items()
            }
        return payload


def _point_in_zone(point: Any, zone_xyxy: Any) -> Optional[bool]:
    if point is None or zone_xyxy is None or len(point) != 2 or len(zone_xyxy) != 4:
        return None
    px, py = float(point[0]), float(point[1])
    x1, y1, x2, y2 = (float(v) for v in zone_xyxy)
    return x1 <= px <= x2 and y1 <= py <= y2


def _extract_clock_uncertainty_ms(
    segment: dict[str, Any],
    camera_uncertainties_ms: Optional[dict[str, float]],
    default_ms: float,
) -> tuple[float, bool]:
    """Return (uncertainty_ms, explicitly_known)."""
    seg_val = segment.get("clock_uncertainty_ms")
    if seg_val is not None:
        return max(0.0, float(seg_val)), True
    cam = segment.get("camera")
    if camera_uncertainties_ms and cam in camera_uncertainties_ms and camera_uncertainties_ms[cam] is not None:
        return max(0.0, float(camera_uncertainties_ms[cam])), True
    return max(0.0, float(default_ms)), False


def _overlapping_coverage_gaps(
    coverage_gaps: list[dict[str, Any]],
    cameras: set[str],
    window_start: float,
    window_end: float,
) -> list[dict[str, Any]]:
    """Return any coverage gaps overlapping [window_start, window_end] for the given cameras."""
    if not coverage_gaps:
        return []
    hits = []
    lo = min(window_start, window_end)
    hi = max(window_start, window_end)
    for gap in coverage_gaps:
        cam = gap.get("camera_id") or gap.get("camera")
        if cam not in cameras:
            continue
        g_start = gap.get("start_sec")
        g_end = gap.get("end_sec")
        if g_start is None:
            g_start = gap.get("start_timestamp")
        if g_end is None:
            g_end = gap.get("end_timestamp")
        if g_start is None:
            continue
        g_start_f = float(g_start)
        g_end_f = float(g_end) if g_end is not None else float("inf")
        if g_start_f <= hi and g_end_f >= lo:
            hits.append(gap)
    return hits


def _edge_allowed(src: str, dst: str, allowed_edges: Optional[list[list[str]]]) -> bool:
    if allowed_edges is None:
        return True
    return [src, dst] in allowed_edges or (src, dst) in allowed_edges


def associate_track_segments(
    tracklets: list[dict[str, Any]],
    config: Optional[AssociationConfig] = None,
    *,
    coverage_gaps: Optional[list[dict[str, Any]]] = None,
    camera_clock_uncertainty_ms: Optional[dict[str, float]] = None,
    recording_locators: Optional[dict[str, str]] = None,
) -> dict[str, Any]:
    """Run cross-camera association and return groups, candidates, and summary counts.

    Returns a dictionary containing:
      - mapping: dict[segment_key, global_id] (only confirmed links share a global_id)
      - candidates: list of candidate link records with explicit `outcome` in
        {"confirmed", "rejected", "uncertain"}, scores, uncertainty, decision thresholds,
        decision reasons, and evidence_refs
      - unlinked_segments: list of segment keys that were not merged with another segment
      - summary: counts by outcome (confirmed, uncertain, rejected, total_candidates, groups)
    """
    cfg = config or AssociationConfig()
    gaps_list = list(coverage_gaps or [])
    locators = dict(recording_locators or {})

    if cfg.mode not in {"full", "appearance_only", "no_link"}:
        raise ValueError(f"Unsupported association mode: {cfg.mode}")

    # No-link baseline: preserve every segment independently without generating links.
    if cfg.mode == "no_link":
        ordered = sorted(tracklets, key=lambda t: (float(t["start"]), str(t["camera"]), str(t["key"])))
        mapping = {t["key"]: f"G-{idx:04d}" for idx, t in enumerate(ordered, start=1)}
        return {
            "mapping": mapping,
            "candidates": [],
            "unlinked_segments": [t["key"] for t in ordered],
            "summary": {
                "mode": cfg.mode,
                "total_segments": len(ordered),
                "total_candidates": 0,
                "confirmed": 0,
                "uncertain": 0,
                "rejected": 0,
                "global_groups": len(mapping),
                "unlinked_segments": len(ordered),
            },
        }

    rules = dict(cfg.transition_rules or {})
    explicit_edges = (
        [list(pair) for pair in rules]
        if rules
        else cfg.allowed_edges
    )
    allowed_overlap = {tuple(p) for p in (cfg.allow_cross_camera_overlap or [])}
    for pair, rule in rules.items():
        if rule.get("overlapping_views"):
            allowed_overlap.add(tuple(pair))

    threshold_snapshot = {
        "confirm_score_min": cfg.confirm_score_min,
        "confirm_appearance_min": cfg.confirm_appearance_min,
        "uncertain_score_min": cfg.uncertain_score_min,
        "reject_appearance_min": cfg.reject_appearance_min,
        "ambiguity_margin": cfg.ambiguity_margin,
        "max_clock_uncertainty_ms": cfg.max_clock_uncertainty_ms,
    }

    candidates: list[dict[str, Any]] = []
    for a in tracklets:
        for b in tracklets:
            if a["key"] == b["key"] or a["camera"] == b["camera"]:
                continue
            a_start, a_end = float(a["start"]), float(a["end"])
            b_start, b_end = float(b["start"]), float(b["end"])
            if b_start < a_start:
                continue

            pair = (a["camera"], b["camera"])
            if cfg.mode == "full" and not _edge_allowed(a["camera"], b["camera"], explicit_edges):
                continue

            unc_a_ms, unc_a_known = _extract_clock_uncertainty_ms(
                a, camera_clock_uncertainty_ms, cfg.default_clock_uncertainty_ms
            )
            unc_b_ms, unc_b_known = _extract_clock_uncertainty_ms(
                b, camera_clock_uncertainty_ms, cfg.default_clock_uncertainty_ms
            )
            combined_unc_ms = round(unc_a_ms + unc_b_ms, 3)
            combined_unc_sec = combined_unc_ms / 1000.0
            uncertainty_exceeds_tol = (
                cfg.mode == "full"
                and combined_unc_ms > cfg.max_clock_uncertainty_ms
            )

            overlap = max(0.0, min(a_end, b_end) - max(a_start, b_start))
            gap = max(0.0, b_start - a_end)
            rule = rules.get(pair)

            # Physical / timing feasibility checks in full mode.
            reasons: list[str] = []
            hard_rejected = False
            if cfg.mode == "full":
                if overlap > combined_unc_sec and pair not in allowed_overlap:
                    # Simultaneous appearance on non-overlapping cameras beyond clock error.
                    continue
                if rule:
                    min_s = max(0.0, float(rule.get("min_seconds", 0.0)) - combined_unc_sec)
                    max_s = float(rule.get("max_seconds", cfg.max_gap_sec)) + combined_unc_sec
                    if overlap == 0.0 and not (min_s <= gap <= max_s):
                        continue
                elif gap > (cfg.max_gap_sec + combined_unc_sec):
                    continue
            else:
                # Appearance-only mode still caps evaluation to reasonable chronological span.
                if gap > max(cfg.max_gap_sec * 2.0, 60.0):
                    continue

            # Optional entry/exit zone compatibility when rule defines exit_zone / entry_zone.
            zone_compatible: Optional[bool] = None
            if cfg.mode == "full" and rule:
                exit_check = _point_in_zone(a.get("end_foot"), rule.get("exit_zone"))
                entry_check = _point_in_zone(b.get("start_foot"), rule.get("entry_zone"))
                checks = [c for c in (exit_check, entry_check) if c is not None]
                if checks:
                    zone_compatible = all(checks)
                    if not zone_compatible:
                        reasons.append("entry_exit_zone_mismatch")

            # Short or incomplete segment quality check.
            short_or_incomplete = False
            if cfg.mode == "full":
                a_samples = int(a.get("samples", cfg.min_segment_samples_for_confirm))
                b_samples = int(b.get("samples", cfg.min_segment_samples_for_confirm))
                if (
                    a_samples < cfg.min_segment_samples_for_confirm
                    or b_samples < cfg.min_segment_samples_for_confirm
                    or a.get("coverage_state") == "partial"
                    or b.get("coverage_state") == "partial"
                ):
                    short_or_incomplete = True
                    reasons.append("short_or_incomplete_segment")

            appearance = compute_appearance_similarity(
                a.get("end_feature") if a.get("end_feature") is not None else a.get("feature"),
                b.get("start_feature") if b.get("start_feature") is not None else b.get("feature"),
                mode=cfg.appearance_mode,
            )

            world_distance = None
            if a.get("end_world") is not None and b.get("start_world") is not None:
                world_distance = math.dist(a["end_world"], b["start_world"])
                effective_gap = gap + combined_unc_sec
                if (
                    cfg.mode == "full"
                    and cfg.max_world_speed is not None
                    and effective_gap > 0
                    and world_distance > cfg.max_world_speed * effective_gap
                ):
                    hard_rejected = True
                    reasons.append("exceeds_max_world_speed")

            temporal = math.exp(-gap / max(cfg.max_gap_sec, 0.001))

            overlapping_gaps = (
                _overlapping_coverage_gaps(gaps_list, {a["camera"], b["camera"]}, a_end, b_start)
                if cfg.mode == "full"
                else []
            )
            has_coverage_gap = bool(overlapping_gaps)

            # Build clip evidence references for both source and target segments.
            # When no real recording locator was supplied, mark status as unavailable rather than fabricating.
            src_locator = locators.get(a["camera"])
            dst_locator = locators.get(b["camera"])
            evidence_refs = [
                build_evidence_ref(
                    a["camera"],
                    src_locator,
                    a_start,
                    a_end,
                    start_frame=a.get("start_frame"),
                    end_frame=a.get("end_frame"),
                ).to_dict(),
                build_evidence_ref(
                    b["camera"],
                    dst_locator,
                    b_start,
                    b_end,
                    start_frame=b.get("start_frame"),
                    end_frame=b.get("end_frame"),
                ).to_dict(),
            ]

            transition_compatible = (not hard_rejected) and (zone_compatible is not False)

            if appearance is None:
                # Insufficient visual evidence -> explicit uncertain outcome, never confirmed.
                cand_reasons = reasons + ["missing_appearance_feature"]
                candidates.append({
                    "source": a["key"],
                    "target": b["key"],
                    "camera_from": a["camera"],
                    "camera_to": b["camera"],
                    "appearance": None,
                    "time_score": round(temporal, 4),
                    "gap_seconds": round(gap, 3),
                    "overlap_seconds": round(overlap, 3),
                    "clock_uncertainty_ms": combined_unc_ms,
                    "clock_uncertainty_known": unc_a_known and unc_b_known,
                    "coverage_gap_overlapping": has_coverage_gap,
                    "overlapping_gaps": overlapping_gaps,
                    "world_distance": None if world_distance is None else round(world_distance, 2),
                    "zone_compatible": zone_compatible,
                    "transition_compatible": transition_compatible,
                    "score": None,
                    "decision_threshold": dict(threshold_snapshot),
                    "eligible": False,
                    "outcome": "rejected" if hard_rejected else "uncertain",
                    "status": "rejected_world_speed" if hard_rejected else "insufficient_evidence",
                    "reasons": cand_reasons,
                    "decision_reason": "; ".join(cand_reasons),
                    "topology_verified": bool(rule),
                    "identity_verified": False,
                    "evidence_refs": evidence_refs,
                })
                continue

            if cfg.mode == "appearance_only":
                score = float(appearance)
            else:
                score = cfg.appearance_weight * float(appearance) + cfg.temporal_weight * float(temporal)
                if has_coverage_gap and cfg.coverage_gap_confirm_penalty > 0:
                    score = max(0.0, score - cfg.coverage_gap_confirm_penalty)
                    reasons.append("coverage_gap_in_handoff")
                if zone_compatible is False and cfg.zone_mismatch_penalty > 0:
                    score = max(0.0, score - cfg.zone_mismatch_penalty)

            if uncertainty_exceeds_tol:
                reasons.append("clock_uncertainty_exceeds_tolerance")

            zone_blocks_confirm = cfg.require_zone_match_for_confirm and (zone_compatible is False)

            if hard_rejected:
                eligible = False
                outcome = "rejected"
                status = "rejected_world_speed"
            elif (
                not uncertainty_exceeds_tol
                and not (cfg.require_no_coverage_gap_for_confirm and has_coverage_gap)
                and not zone_blocks_confirm
                and not short_or_incomplete
                and appearance >= cfg.confirm_appearance_min
                and score >= cfg.confirm_score_min
            ):
                eligible = True
                outcome = "confirmed"
                status = "candidate"
            elif (
                score >= cfg.uncertain_score_min
                and appearance >= cfg.reject_appearance_min
            ):
                eligible = False
                outcome = "uncertain"
                if uncertainty_exceeds_tol:
                    status = "uncertain_clock_tolerance"
                elif cfg.require_no_coverage_gap_for_confirm and has_coverage_gap:
                    status = "uncertain_coverage_gap"
                elif zone_blocks_confirm:
                    status = "uncertain_zone_mismatch"
                elif short_or_incomplete:
                    status = "uncertain_short_segment"
                else:
                    status = "uncertain_score_band"
                    reasons.append("score_in_uncertain_band")
            else:
                eligible = False
                outcome = "rejected"
                status = "low_score"
                reasons.append("below_rejection_threshold")

            decision_reason = (
                "; ".join(reasons)
                if reasons
                else f"meets confirmation thresholds (score={score:.3f} >= {cfg.confirm_score_min:.3f})"
            )

            candidates.append({
                "source": a["key"],
                "target": b["key"],
                "camera_from": a["camera"],
                "camera_to": b["camera"],
                "appearance": round(float(appearance), 4),
                "time_score": round(float(temporal), 4),
                "gap_seconds": round(gap, 3),
                "overlap_seconds": round(overlap, 3),
                "clock_uncertainty_ms": combined_unc_ms,
                "clock_uncertainty_known": unc_a_known and unc_b_known,
                "coverage_gap_overlapping": has_coverage_gap,
                "overlapping_gaps": overlapping_gaps,
                "world_distance": None if world_distance is None else round(world_distance, 2),
                "zone_compatible": zone_compatible,
                "transition_compatible": transition_compatible,
                "score": round(float(score), 4),
                "decision_threshold": dict(threshold_snapshot),
                "eligible": eligible,
                "outcome": outcome,
                "status": status,
                "reasons": reasons,
                "decision_reason": decision_reason,
                "topology_verified": bool(rule),
                "identity_verified": False,
                "evidence_refs": evidence_refs,
            })

    # Frozen-snapshot ambiguity detection: rivals within ambiguity_margin become uncertain.
    eligible_snapshot = [row for row in candidates if row["eligible"]]
    ambiguous_ids: set[int] = set()
    for row in eligible_snapshot:
        for other in eligible_snapshot:
            if other is row:
                continue
            is_rival = (row["source"] == other["source"]) or (row["target"] == other["target"])
            if is_rival and abs(row["score"] - other["score"]) <= cfg.ambiguity_margin:
                ambiguous_ids.add(id(row))
                break

    for row in candidates:
        if id(row) in ambiguous_ids:
            row["eligible"] = False
            row["outcome"] = "uncertain"
            row["status"] = "ambiguous"
            if "rival_within_ambiguity_margin" not in row["reasons"]:
                row["reasons"].append("rival_within_ambiguity_margin")
            row["decision_reason"] = "; ".join(row["reasons"])

    # Greedy one-to-one, acyclic, temporally consistent linking on confirmed candidates only.
    parent = {t["key"]: t["key"] for t in tracklets}
    groups = {t["key"]: [t] for t in tracklets}
    outgoing: set[str] = set()
    incoming: set[str] = set()

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def has_temporal_conflict(ga: list[dict], gb: list[dict]) -> bool:
        if cfg.mode == "appearance_only":
            return False
        for seg_a in ga:
            for seg_b in gb:
                ov = max(0.0, min(float(seg_a["end"]), float(seg_b["end"])) - max(float(seg_a["start"]), float(seg_b["start"])))
                if ov <= 0.0:
                    continue
                unc_a, _ = _extract_clock_uncertainty_ms(seg_a, camera_clock_uncertainty_ms, cfg.default_clock_uncertainty_ms)
                unc_b, _ = _extract_clock_uncertainty_ms(seg_b, camera_clock_uncertainty_ms, cfg.default_clock_uncertainty_ms)
                tol_sec = (unc_a + unc_b) / 1000.0
                if ov <= tol_sec:
                    continue
                same_cam = seg_a["camera"] == seg_b["camera"]
                pair_ab = (seg_a["camera"], seg_b["camera"])
                pair_ba = (seg_b["camera"], seg_a["camera"])
                if same_cam or (pair_ab not in allowed_overlap and pair_ba not in allowed_overlap):
                    return True
        return False

    ranked = sorted(
        candidates,
        key=lambda r: (-(r["score"] if r["score"] is not None else -1.0), r["source"], r["target"]),
    )
    for row in ranked:
        if not row["eligible"]:
            continue
        if row["source"] in outgoing or row["target"] in incoming:
            row["outcome"] = "rejected"
            row["status"] = "rejected_one_to_one"
            row["reasons"].append("one_to_one_constraint")
            row["decision_reason"] = "; ".join(row["reasons"])
            continue
        ra, rb = find(row["source"]), find(row["target"])
        if ra == rb:
            row["outcome"] = "rejected"
            row["status"] = "rejected_cycle"
            row["reasons"].append("cycle_prevention")
            row["decision_reason"] = "; ".join(row["reasons"])
            continue
        if has_temporal_conflict(groups[ra], groups[rb]):
            row["outcome"] = "rejected"
            row["status"] = "rejected_temporal_conflict"
            row["reasons"].append("temporal_conflict_in_group")
            row["decision_reason"] = "; ".join(row["reasons"])
            continue
        parent[rb] = ra
        groups[ra].extend(groups.pop(rb))
        outgoing.add(row["source"])
        incoming.add(row["target"])
        row["outcome"] = "confirmed"
        row["status"] = "linked"

    roots = sorted(
        {find(key) for key in parent},
        key=lambda root: (min(float(t["start"]) for t in groups[root]), root),
    )
    mapping: dict[str, str] = {}
    unlinked_segments: list[str] = []
    for idx, root in enumerate(roots, start=1):
        gid = f"G-{idx:04d}"
        if len(groups[root]) == 1:
            unlinked_segments.append(groups[root][0]["key"])
        for seg in groups[root]:
            mapping[seg["key"]] = gid

    confirmed_cnt = sum(1 for c in ranked if c["outcome"] == "confirmed")
    uncertain_cnt = sum(1 for c in ranked if c["outcome"] == "uncertain")
    rejected_cnt = sum(1 for c in ranked if c["outcome"] == "rejected")
    return {
        "mapping": mapping,
        "candidates": ranked,
        "unlinked_segments": sorted(unlinked_segments),
        "summary": {
            "mode": cfg.mode,
            "total_segments": len(tracklets),
            "total_candidates": len(ranked),
            "confirmed": confirmed_cnt,
            "uncertain": uncertain_cnt,
            "rejected": rejected_cnt,
            "global_groups": len(roots),
            "unlinked_segments": len(unlinked_segments),
        },
    }


def calibrate_association_thresholds(
    calibration_segments: list[dict[str, Any]],
    ground_truth_ids: dict[str, Any],
    base_config: Optional[AssociationConfig] = None,
    *,
    coverage_gaps: Optional[list[dict[str, Any]]] = None,
    camera_clock_uncertainty_ms: Optional[dict[str, float]] = None,
    max_false_merge_rate: float = 0.02,
    score_grid: tuple[float, ...] = (0.55, 0.60, 0.65, 0.67, 0.70, 0.72, 0.75, 0.78, 0.82, 0.86, 0.90),
    appearance_grid: tuple[float, ...] = (0.55, 0.60, 0.65, 0.68, 0.72, 0.76, 0.80, 0.85),
) -> dict[str, Any]:
    """Select and freeze matching thresholds on labeled calibration data.

    Maximizes confirmed true-link recall / IDF1 while enforcing
    `false_merge_rate <= max_false_merge_rate` (default 2%, Technical Plan p. 12).
    """
    from .evaluation import evaluate_tracking_continuity

    base = base_config or AssociationConfig()
    trials: list[dict[str, Any]] = []
    best_feasible: Optional[tuple[tuple[float, float, float], AssociationConfig, dict[str, Any]]] = None
    best_fallback: Optional[tuple[tuple[float, float, float], AssociationConfig, dict[str, Any]]] = None

    for score_thr in score_grid:
        for app_thr in appearance_grid:
            uncertain_thr = round(max(0.35, score_thr - 0.15), 3)
            trial_cfg = replace(
                base,
                confirm_score_min=float(score_thr),
                confirm_appearance_min=float(app_thr),
                uncertain_score_min=uncertain_thr,
            )
            result = associate_track_segments(
                calibration_segments,
                trial_cfg,
                coverage_gaps=coverage_gaps,
                camera_clock_uncertainty_ms=camera_clock_uncertainty_ms,
            )
            metrics = evaluate_tracking_continuity(
                calibration_segments,
                result["mapping"],
                result["candidates"],
                ground_truth_ids,
            )
            fmr = metrics["false_merge_rate"]
            idf1 = metrics["idf1"]
            continuity = metrics["complete_journey_continuity_rate"]
            record = {
                "confirm_score_min": score_thr,
                "confirm_appearance_min": app_thr,
                "uncertain_score_min": uncertain_thr,
                "idf1": idf1,
                "complete_journey_continuity_rate": continuity,
                "false_merge_rate": fmr,
                "confirmed_links": result["summary"]["confirmed"],
                "uncertain_links": result["summary"]["uncertain"],
                "feasible": fmr <= max_false_merge_rate,
            }
            trials.append(record)
            rank_key = (idf1, continuity, -fmr)
            if fmr <= max_false_merge_rate:
                if best_feasible is None or rank_key > best_feasible[0]:
                    best_feasible = (rank_key, trial_cfg, metrics)
            fallback_key = (-fmr, idf1, continuity)
            if best_fallback is None or fallback_key > best_fallback[0]:
                best_fallback = (fallback_key, trial_cfg, metrics)

    chosen = best_feasible if best_feasible is not None else best_fallback
    assert chosen is not None
    _, frozen_cfg, best_metrics = chosen
    return {
        "frozen_config": frozen_cfg,
        "feasible_found": best_feasible is not None,
        "max_false_merge_rate_target": max_false_merge_rate,
        "calibration_metrics": best_metrics,
        "trials_evaluated": len(trials),
        "top_trials": sorted(trials, key=lambda r: (r["feasible"], r["idf1"], -r["false_merge_rate"]), reverse=True)[:10],
    }
