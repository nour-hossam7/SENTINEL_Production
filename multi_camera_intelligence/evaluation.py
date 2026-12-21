"""Person 2 Evaluation Framework: IDF1, Track Continuity, False Merge Rate,
Missed Segments, Event Precision/Recall, and Calibration/Holdout Evaluation.

Implements the SENTINEL Production Engineering Plan (pp. 6, 12) protocol:
  - Optimal bipartite matching for IDF1 (backed by `lap.lapjv`).
  - Complete-journey Track Continuity, journey splits, False Merge Rate,
    Missed Segments, and accepted-link coverage with raw denominators.
  - Event detection Precision, Recall, F1, and false alerts per camera-hour.
  - Calibration-frozen threshold selection scored once on a held-out split
    with journey-grouped 95% bootstrap confidence intervals.
"""
from __future__ import annotations

from collections import defaultdict
import math
import random
from typing import Any, Optional

import numpy as np

from .association import (
    AssociationConfig,
    associate_track_segments,
    calibrate_association_thresholds,
)


def _solve_max_weight_bipartite(weights: np.ndarray) -> int:
    """Solve maximum-weight one-to-one matching on a nonnegative integer matrix."""
    if weights.size == 0:
        return 0
    max_val = float(weights.max())
    if max_val <= 0:
        return 0
    cost = (max_val - weights).astype(np.float64)
    try:
        import lap

        _, x, _ = lap.lapjv(cost, extend_cost=True)
        total = 0
        for row_idx, col_idx in enumerate(x):
            if col_idx >= 0:
                total += int(weights[row_idx, col_idx])
        return total
    except ImportError:
        # Pure-NumPy greedy fallback if lap is ever absent.
        total = 0
        used_rows: set[int] = set()
        used_cols: set[int] = set()
        flat_indices = np.argsort(-weights, axis=None)
        cols = weights.shape[1]
        for idx in flat_indices:
            r, c = divmod(int(idx), cols)
            if r in used_rows or c in used_cols or weights[r, c] <= 0:
                continue
            used_rows.add(r)
            used_cols.add(c)
            total += int(weights[r, c])
        return total


def evaluate_tracking_continuity(
    segments: list[dict[str, Any]],
    predicted_mapping: dict[str, str],
    candidates: list[dict[str, Any]],
    ground_truth_ids: dict[str, Any],
    *,
    expected_segment_keys: Optional[set[str]] = None,
) -> dict[str, Any]:
    """Compute IDF1, Track Continuity, False Merge Rate, and Missed Segments.

    Args:
        segments: Track segment dicts with `key`, `camera`, `start`, `end`, optional `samples`.
        predicted_mapping: Mapping `segment_key -> predicted_global_id`.
        candidates: Candidate link dicts produced by `associate_track_segments`.
        ground_truth_ids: Mapping `segment_key -> true_person_id`.
        expected_segment_keys: Optional full set of ground-truth segment keys to
            measure upstream detector/tracker missed segments as well as unlinked segments.
    """
    present_keys = {str(s["key"]) for s in segments}
    if expected_segment_keys is not None:
        upstream_missed = sorted(set(expected_segment_keys) - present_keys)
    else:
        upstream_missed = sorted(set(ground_truth_ids.keys()) - present_keys)

    labeled_segments = [s for s in segments if str(s["key"]) in ground_truth_ids]
    gt_labels = sorted({str(ground_truth_ids[str(s["key"])]) for s in labeled_segments})
    pred_labels = sorted({str(predicted_mapping.get(str(s["key"]), f"UNLINKED:{s['key']}")) for s in labeled_segments})

    gt_to_idx = {g: i for i, g in enumerate(gt_labels)}
    pred_to_idx = {p: i for i, p in enumerate(pred_labels)}

    # Weight each segment by its sample count (default 1) for standard IDF1 computation.
    weight_matrix = np.zeros((len(gt_labels), len(pred_labels)), dtype=np.int64)
    total_gt_weight = 0
    total_pred_weight = 0
    gt_segments: dict[str, list[dict[str, Any]]] = defaultdict(list)
    pred_gt_sets: dict[str, set[str]] = defaultdict(set)

    for seg in labeled_segments:
        key = str(seg["key"])
        w = max(1, int(seg.get("samples", 1)))
        gt_id = str(ground_truth_ids[key])
        pred_id = str(predicted_mapping.get(key, f"UNLINKED:{key}"))
        weight_matrix[gt_to_idx[gt_id], pred_to_idx[pred_id]] += w
        total_gt_weight += w
        total_pred_weight += w
        gt_segments[gt_id].append(seg)
        pred_gt_sets[pred_id].add(gt_id)

    # Account for upstream missed segments in IDFN if expected_segment_keys provided.
    missed_weight = len(upstream_missed)
    total_gt_weight += missed_weight

    idtp = _solve_max_weight_bipartite(weight_matrix)
    idfp = max(0, total_pred_weight - idtp)
    idfn = max(0, total_gt_weight - idtp)
    idp = (idtp / (idtp + idfp)) if (idtp + idfp) > 0 else 0.0
    idr = (idtp / (idtp + idfn)) if (idtp + idfn) > 0 else 0.0
    idf1 = (2.0 * idtp / (2.0 * idtp + idfp + idfn)) if (2 * idtp + idfp + idfn) > 0 else 0.0

    # False merge analysis over confirmed links and predicted global groups.
    confirmed_links = [c for c in candidates if c.get("outcome") == "confirmed" or c.get("status") == "linked"]
    uncertain_links = [c for c in candidates if c.get("outcome") == "uncertain"]
    rejected_links = [c for c in candidates if c.get("outcome") == "rejected"]

    true_confirmed = 0
    false_confirmed = 0
    for link in confirmed_links:
        src, dst = str(link["source"]), str(link["target"])
        if src in ground_truth_ids and dst in ground_truth_ids:
            if str(ground_truth_ids[src]) == str(ground_truth_ids[dst]):
                true_confirmed += 1
            else:
                false_confirmed += 1

    total_confirmed = true_confirmed + false_confirmed
    false_merge_rate = (false_confirmed / total_confirmed) if total_confirmed > 0 else 0.0
    association_precision = (true_confirmed / total_confirmed) if total_confirmed > 0 else None
    impure_groups = sum(1 for gts in pred_gt_sets.values() if len(gts) > 1)

    # Journey-level Track Continuity & Splits.
    multi_segment_journeys = 0
    complete_journeys_linked = 0
    total_splits = 0
    total_true_handoffs = 0
    confirmed_true_handoffs = 0
    unlinked_journey_segments = 0

    confirmed_pairs = {
        (str(c["source"]), str(c["target"])) for c in confirmed_links
    } | {
        (str(c["target"]), str(c["source"])) for c in confirmed_links
    }

    # Count all segments left in singleton predicted groups.
    pred_group_counts: dict[str, int] = defaultdict(int)
    for seg in labeled_segments:
        pid = str(predicted_mapping.get(str(seg["key"]), f"UNLINKED:{seg['key']}"))
        pred_group_counts[pid] += 1
    total_unlinked_segments = sum(
        1
        for seg in labeled_segments
        if pred_group_counts[str(predicted_mapping.get(str(seg["key"]), f"UNLINKED:{seg['key']}"))] == 1
    )

    for gt_id, segs in gt_segments.items():
        ordered = sorted(segs, key=lambda s: (float(s["start"]), str(s["key"])))
        pred_ids = [str(predicted_mapping.get(str(s["key"]), f"UNLINKED:{s['key']}")) for s in ordered]
        distinct_preds = set(pred_ids)
        total_splits += max(0, len(distinct_preds) - 1)

        if len(ordered) >= 2:
            multi_segment_journeys += 1
            # Complete journey correctly linked: single pure predicted group for all segments of this GT person.
            if len(distinct_preds) == 1:
                only_pred = next(iter(distinct_preds))
                if len(pred_gt_sets[only_pred]) == 1:
                    complete_journeys_linked += 1
            for a, b in zip(ordered, ordered[1:]):
                if a["camera"] != b["camera"]:
                    total_true_handoffs += 1
                    pa = str(predicted_mapping.get(str(a["key"]), ""))
                    pb = str(predicted_mapping.get(str(b["key"]), ""))
                    if (str(a["key"]), str(b["key"])) in confirmed_pairs or (pa and pa == pb):
                        confirmed_true_handoffs += 1
            # Count segments of multi-segment journeys left completely isolated.
            group_sizes = defaultdict(int)
            for pid in pred_ids:
                group_sizes[pid] += 1
            for pid in pred_ids:
                if group_sizes[pid] == 1:
                    unlinked_journey_segments += 1

    continuity_rate = (
        complete_journeys_linked / multi_segment_journeys
        if multi_segment_journeys > 0
        else (0.0 if not labeled_segments else 1.0)
    )
    handoff_recall = (
        confirmed_true_handoffs / total_true_handoffs
        if total_true_handoffs > 0
        else (0.0 if not labeled_segments else 1.0)
    )
    association_recall = (
        true_confirmed / total_true_handoffs
        if total_true_handoffs > 0
        else None
    )
    if association_precision is not None and association_recall is not None and (association_precision + association_recall) > 0:
        association_f1: Optional[float] = 2.0 * association_precision * association_recall / (association_precision + association_recall)
    elif association_precision is not None and association_recall is not None:
        association_f1 = 0.0
    else:
        association_f1 = None

    accepted_link_coverage = (
        total_confirmed / total_true_handoffs
        if total_true_handoffs > 0
        else 0.0
    )
    total_missed_segments = len(upstream_missed) + unlinked_journey_segments
    denom_segments = len(labeled_segments) + len(upstream_missed)
    missed_segment_rate = (total_missed_segments / denom_segments) if denom_segments > 0 else 0.0

    return {
        "idf1": round(idf1, 4),
        "idp": round(idp, 4),
        "idr": round(idr, 4),
        "idtp": int(idtp),
        "idfp": int(idfp),
        "idfn": int(idfn),
        "complete_journey_continuity_rate": round(continuity_rate, 4),
        "complete_journeys_linked": complete_journeys_linked,
        "multi_segment_journeys": multi_segment_journeys,
        "handoff_continuity_recall": round(handoff_recall, 4),
        "confirmed_true_handoffs": confirmed_true_handoffs,
        "total_true_handoffs": total_true_handoffs,
        "journey_splits": total_splits,
        "false_merge_rate": round(false_merge_rate, 4),
        "false_confirmed_links": false_confirmed,
        "true_confirmed_links": true_confirmed,
        "total_confirmed_links": total_confirmed,
        "association_precision": round(association_precision, 4) if association_precision is not None else None,
        "association_recall": round(association_recall, 4) if association_recall is not None else None,
        "association_f1": round(association_f1, 4) if association_f1 is not None else None,
        "impure_global_groups": impure_groups,
        "uncertain_candidates": len(uncertain_links),
        "rejected_candidates": len(rejected_links),
        "unlinked_segments": total_unlinked_segments,
        "accepted_link_coverage": round(accepted_link_coverage, 4),
        "missed_segments": total_missed_segments,
        "upstream_missed_segments": len(upstream_missed),
        "unlinked_journey_segments": unlinked_journey_segments,
        "missed_segment_rate": round(missed_segment_rate, 4),
        "evaluated_segments": len(labeled_segments),
    }


def evaluate_event_detection(
    predicted_events: list[dict[str, Any]],
    ground_truth_events: list[dict[str, Any]],
    *,
    match_window_sec: float = 2.0,
    total_camera_hours: Optional[float] = None,
    coverage_gaps: Optional[list[dict[str, Any]]] = None,
) -> dict[str, Any]:
    """Evaluate event detection Precision, Recall, F1, boundary accuracy, duplicates, and gap violations.

    Matches predicted events one-to-one against ground-truth events sharing the
    same `(event_type, camera_id, zone_id)` whose observed start times are within
    `match_window_sec` (or whose intervals overlap).
    """
    used_gt: set[int] = set()
    matched_pairs: list[dict[str, Any]] = []
    false_positives: list[dict[str, Any]] = []
    duplicate_events = 0
    seen_event_ids: set[str] = set()

    def _bounds(ev: dict[str, Any]) -> tuple[float, float]:
        interval = ev.get("observed_interval") or {}
        start = interval.get("start_sec", ev.get("start_sec", ev.get("time", 0.0)))
        end = interval.get("end_sec", ev.get("end_sec", start))
        return float(start), float(end)

    def _temporal_iou(a_start: float, a_end: float, b_start: float, b_end: float) -> float:
        inter = max(0.0, min(a_end, b_end) - max(a_start, b_start))
        union = max(a_end, b_end) - min(a_start, b_start)
        if union <= 0.0:
            return 1.0 if abs(a_start - b_start) <= 1e-6 else 0.0
        return inter / union

    def _matches_gt(pred: dict[str, Any], gt: dict[str, Any]) -> tuple[bool, float, float, float]:
        p_type = str(pred.get("event_type") or pred.get("type") or "")
        p_cam = str(pred.get("camera_id") or pred.get("camera") or "")
        p_zone = pred.get("zone_id")
        g_type = str(gt.get("event_type") or gt.get("type") or "")
        g_cam = str(gt.get("camera_id") or gt.get("camera") or "")
        g_zone = gt.get("zone_id")
        if p_type != g_type or p_cam != g_cam or p_zone != g_zone:
            return False, float("inf"), float("inf"), 0.0
        p_start, p_end = _bounds(pred)
        g_start, g_end = _bounds(gt)
        intervals_overlap = p_start <= (g_end + match_window_sec) and p_end >= (g_start - match_window_sec)
        start_dist = abs(p_start - g_start)
        end_dist = abs(p_end - g_end)
        tiou = _temporal_iou(p_start, p_end, g_start, g_end)
        return (intervals_overlap or start_dist <= match_window_sec), start_dist, end_dist, tiou

    for pred in predicted_events:
        ev_id = str(pred.get("event_id") or "")
        is_duplicate_id = bool(ev_id and ev_id in seen_event_ids)
        if ev_id:
            seen_event_ids.add(ev_id)

        best_idx = None
        best_dist = float("inf")
        best_end_dist = float("inf")
        best_tiou = 0.0
        matched_already_used_gt = False

        for idx, gt in enumerate(ground_truth_events):
            ok, start_dist, end_dist, tiou = _matches_gt(pred, gt)
            if not ok:
                continue
            if idx in used_gt:
                matched_already_used_gt = True
                continue
            if start_dist < best_dist:
                best_dist = start_dist
                best_end_dist = end_dist
                best_tiou = tiou
                best_idx = idx

        if best_idx is not None and not is_duplicate_id:
            used_gt.add(best_idx)
            matched_pairs.append({
                "predicted_event_id": pred.get("event_id"),
                "gt_index": best_idx,
                "start_error_sec": round(best_dist, 3),
                "end_error_sec": round(best_end_dist, 3),
                "temporal_iou": round(best_tiou, 4),
            })
        else:
            if is_duplicate_id or matched_already_used_gt:
                duplicate_events += 1
            false_positives.append(pred)

    # Check if any predicted event erroneously overlaps a declared coverage gap.
    gap_violations = 0
    if coverage_gaps:
        for pred in predicted_events:
            p_cam = str(pred.get("camera_id") or pred.get("camera") or "")
            p_start, p_end = _bounds(pred)
            for gap in coverage_gaps:
                g_cam = str(gap.get("camera_id") or gap.get("camera") or "")
                if g_cam != p_cam:
                    continue
                gs = gap.get("start_sec", gap.get("start_timestamp"))
                ge = gap.get("end_sec", gap.get("end_timestamp"))
                if gs is None:
                    continue
                gs_f = float(gs)
                ge_f = float(ge) if ge is not None else float("inf")
                if gs_f <= p_end and ge_f >= p_start:
                    gap_violations += 1
                    break

    tp = len(matched_pairs)
    fp = len(false_positives)
    fn = len(ground_truth_events) - tp
    precision = (tp / (tp + fp)) if (tp + fp) > 0 else (1.0 if fn == 0 else 0.0)
    recall = (tp / (tp + fn)) if (tp + fn) > 0 else 1.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    false_alerts_per_cam_hr = (
        round(fp / total_camera_hours, 4)
        if total_camera_hours is not None and total_camera_hours > 0
        else None
    )
    duplicate_rate = (duplicate_events / len(predicted_events)) if predicted_events else 0.0
    mean_start_err = (
        round(float(np.mean([p["start_error_sec"] for p in matched_pairs])), 3)
        if matched_pairs
        else None
    )
    mean_end_err = (
        round(float(np.mean([p["end_error_sec"] for p in matched_pairs])), 3)
        if matched_pairs
        else None
    )
    mean_tiou = (
        round(float(np.mean([p["temporal_iou"] for p in matched_pairs])), 4)
        if matched_pairs
        else None
    )

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "match_window_sec": match_window_sec,
        "false_alerts_per_camera_hour": false_alerts_per_cam_hr,
        "duplicate_events": duplicate_events,
        "duplicate_event_rate": round(duplicate_rate, 4),
        "boundary_accuracy": {
            "mean_start_error_sec": mean_start_err,
            "mean_end_error_sec": mean_end_err,
            "mean_temporal_iou": mean_tiou,
        },
        "gap_violation_count": gap_violations,
        "matched_pairs": matched_pairs,
        "predicted_total": len(predicted_events),
        "ground_truth_total": len(ground_truth_events),
    }


def verify_no_split_leakage(
    calibration_gt: dict[str, Any],
    holdout_gt: dict[str, Any],
) -> None:
    """Raise ValueError if calibration and holdout share any segment keys or person IDs."""
    shared_keys = set(calibration_gt.keys()) & set(holdout_gt.keys())
    if shared_keys:
        raise ValueError(
            f"Data leakage detected: {len(shared_keys)} segment keys appear in both calibration and holdout."
        )
    shared_people = {str(v) for v in calibration_gt.values()} & {str(v) for v in holdout_gt.values()}
    if shared_people:
        raise ValueError(
            f"Data leakage detected: {len(shared_people)} ground-truth person IDs appear in both calibration and holdout."
        )


def extract_failure_examples(
    segments: list[dict[str, Any]],
    predicted_mapping: dict[str, str],
    candidates: list[dict[str, Any]],
    ground_truth_ids: dict[str, Any],
    *,
    max_examples: int = 5,
) -> dict[str, list[dict[str, Any]]]:
    """Return representative false merges, uncertain pairs, and missed true handoffs for failure analysis."""
    false_merges: list[dict[str, Any]] = []
    uncertain_examples: list[dict[str, Any]] = []
    for c in candidates:
        src, dst = str(c["source"]), str(c["target"])
        gt_src = ground_truth_ids.get(src)
        gt_dst = ground_truth_ids.get(dst)
        same_person = (gt_src is not None and gt_dst is not None and str(gt_src) == str(gt_dst))
        if c.get("outcome") == "confirmed" and not same_person and len(false_merges) < max_examples:
            false_merges.append({
                "source": src,
                "target": dst,
                "gt_source": gt_src,
                "gt_target": gt_dst,
                "score": c.get("score"),
                "appearance": c.get("appearance"),
                "gap_seconds": c.get("gap_seconds"),
                "decision_reason": c.get("decision_reason"),
            })
        elif c.get("outcome") == "uncertain" and len(uncertain_examples) < max_examples:
            uncertain_examples.append({
                "source": src,
                "target": dst,
                "same_ground_truth_person": same_person,
                "score": c.get("score"),
                "appearance": c.get("appearance"),
                "status": c.get("status"),
                "reasons": c.get("reasons"),
            })

    by_gt: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for seg in segments:
        key = str(seg["key"])
        if key in ground_truth_ids:
            by_gt[str(ground_truth_ids[key])].append(seg)

    missed_handoffs: list[dict[str, Any]] = []
    for gt_id, segs in sorted(by_gt.items()):
        ordered = sorted(segs, key=lambda s: (float(s["start"]), str(s["key"])))
        for a, b in zip(ordered, ordered[1:]):
            if a["camera"] == b["camera"]:
                continue
            if predicted_mapping.get(str(a["key"])) != predicted_mapping.get(str(b["key"])):
                if len(missed_handoffs) < max_examples:
                    missed_handoffs.append({
                        "gt_person_id": gt_id,
                        "source": a["key"],
                        "target": b["key"],
                        "camera_from": a["camera"],
                        "camera_to": b["camera"],
                        "gap_seconds": round(max(0.0, float(b["start"]) - float(a["end"])), 3),
                    })

    return {
        "false_merges": false_merges,
        "uncertain_candidates": uncertain_examples,
        "missed_handoffs": missed_handoffs,
    }


def _bootstrap_journey_ci(
    segments: list[dict[str, Any]],
    ground_truth_ids: dict[str, Any],
    predicted_mapping: dict[str, str],
    candidates: list[dict[str, Any]],
    *,
    n_bootstrap: int = 200,
    seed: int = 42,
) -> dict[str, list[float]]:
    """Compute journey-clustered 95% bootstrap CIs from holdout predictions.

    Resamples ground-truth journeys (and their associated predictions/links)
    with replacement without altering timestamps or fabricating duplicate twins.
    """
    by_person: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for seg in segments:
        key = str(seg["key"])
        if key in ground_truth_ids:
            by_person[str(ground_truth_ids[key])].append(seg)
    person_ids = sorted(by_person.keys())
    if len(person_ids) < 2 or n_bootstrap < 10:
        return {}

    links_by_src_person: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for cand in candidates:
        src = str(cand["source"])
        if src in ground_truth_ids:
            links_by_src_person[str(ground_truth_ids[src])].append(cand)

    rng = random.Random(seed)
    idf1_samples: list[float] = []
    cont_samples: list[float] = []
    fmr_samples: list[float] = []

    for _ in range(n_bootstrap):
        sampled_people = [rng.choice(person_ids) for _ in range(len(person_ids))]
        boot_segs: list[dict[str, Any]] = []
        boot_gt: dict[str, str] = {}
        boot_map: dict[str, str] = {}
        boot_cands: list[dict[str, Any]] = []
        for draw_idx, pid in enumerate(sampled_people):
            tag = f"__b{draw_idx}"
            new_pid = f"{pid}{tag}"
            person_keys = set()
            for seg in by_person[pid]:
                orig_key = str(seg["key"])
                new_key = f"{orig_key}{tag}"
                person_keys.add(orig_key)
                cloned = dict(seg)
                cloned["key"] = new_key
                boot_segs.append(cloned)
                boot_gt[new_key] = new_pid
                boot_map[new_key] = f"{predicted_mapping.get(orig_key, orig_key)}{tag}"
            for cand in links_by_src_person.get(pid, ()):
                src = str(cand["source"])
                dst = str(cand["target"])
                cloned_c = dict(cand)
                cloned_c["source"] = f"{src}{tag}"
                cloned_c["target"] = f"{dst}{tag}" if dst in person_keys else f"{dst}__ext{tag}"
                if cloned_c["target"] not in boot_gt and dst in ground_truth_ids:
                    boot_gt[cloned_c["target"]] = f"{ground_truth_ids[dst]}__ext{tag}"
                boot_cands.append(cloned_c)

        m = evaluate_tracking_continuity(boot_segs, boot_map, boot_cands, boot_gt)
        idf1_samples.append(m["idf1"])
        cont_samples.append(m["complete_journey_continuity_rate"])
        fmr_samples.append(m["false_merge_rate"])

    def _ci(vals: list[float]) -> list[float]:
        lo, hi = np.percentile(vals, [2.5, 97.5])
        return [round(float(lo), 4), round(float(hi), 4)]

    return {
        "idf1_95ci": _ci(idf1_samples),
        "complete_journey_continuity_95ci": _ci(cont_samples),
        "false_merge_rate_95ci": _ci(fmr_samples),
    }


def run_calibration_and_holdout_evaluation(
    calibration_segments: list[dict[str, Any]],
    calibration_gt: dict[str, Any],
    holdout_segments: list[dict[str, Any]],
    holdout_gt: dict[str, Any],
    *,
    base_config: Optional[AssociationConfig] = None,
    calibration_gaps: Optional[list[dict[str, Any]]] = None,
    holdout_gaps: Optional[list[dict[str, Any]]] = None,
    camera_clock_uncertainty_ms: Optional[dict[str, float]] = None,
    max_false_merge_rate: float = 0.02,
    n_bootstrap: int = 80,
) -> dict[str, Any]:
    """Freeze decision thresholds on calibration data, then score locked models once on holdout.

    Enforces strict zero-leakage between calibration and holdout splits and
    compares three required baselines per Technical Plan p. 6:
      1. `no_link` baseline
      2. `appearance_only` baseline (using frozen appearance threshold)
      3. `full` uncertainty-, topology-, and coverage-aware linker (frozen on calibration)
    """
    verify_no_split_leakage(calibration_gt, holdout_gt)

    base = base_config or AssociationConfig(mode="full")
    cal_result = calibrate_association_thresholds(
        calibration_segments,
        calibration_gt,
        base,
        coverage_gaps=calibration_gaps,
        camera_clock_uncertainty_ms=camera_clock_uncertainty_ms,
        max_false_merge_rate=max_false_merge_rate,
    )
    frozen_full: AssociationConfig = cal_result["frozen_config"]

    no_link_cfg = AssociationConfig(mode="no_link")
    app_only_cfg = AssociationConfig(
        mode="appearance_only",
        appearance_mode=frozen_full.appearance_mode,
        confirm_appearance_min=frozen_full.confirm_appearance_min,
        confirm_score_min=frozen_full.confirm_appearance_min,
        uncertain_score_min=frozen_full.uncertain_score_min,
        ambiguity_margin=frozen_full.ambiguity_margin,
        max_gap_sec=frozen_full.max_gap_sec,
    )

    holdout_comparison: dict[str, Any] = {}
    for label, cfg in (
        ("no_link_baseline", no_link_cfg),
        ("appearance_only_baseline", app_only_cfg),
        ("full_linker_locked", frozen_full),
    ):
        assoc = associate_track_segments(
            holdout_segments,
            cfg,
            coverage_gaps=holdout_gaps,
            camera_clock_uncertainty_ms=camera_clock_uncertainty_ms,
        )
        metrics = evaluate_tracking_continuity(
            holdout_segments,
            assoc["mapping"],
            assoc["candidates"],
            holdout_gt,
        )
        cis = _bootstrap_journey_ci(
            holdout_segments,
            holdout_gt,
            assoc["mapping"],
            assoc["candidates"],
            n_bootstrap=n_bootstrap,
        )
        failures = extract_failure_examples(
            holdout_segments,
            assoc["mapping"],
            assoc["candidates"],
            holdout_gt,
        )
        holdout_comparison[label] = {
            "config": cfg.to_dict(),
            "association_summary": assoc["summary"],
            "metrics": metrics,
            "confidence_intervals_95": cis,
            "failure_analysis": failures,
        }

    return {
        "leakage_verified": True,
        "calibration": {
            "segments": len(calibration_segments),
            "unique_identities": len({str(v) for v in calibration_gt.values()}),
            "feasible_target_met": cal_result["feasible_found"],
            "max_false_merge_rate_target": max_false_merge_rate,
            "frozen_config": frozen_full.to_dict(),
            "calibration_metrics": cal_result["calibration_metrics"],
            "trials_evaluated": cal_result["trials_evaluated"],
        },
        "holdout": {
            "segments": len(holdout_segments),
            "unique_identities": len({str(v) for v in holdout_gt.values()}),
            "models": holdout_comparison,
        },
    }
