"""Person 2 Evaluation Script: Calibration/Holdout Benchmark & CITIC Replay.

Runs two clearly separated evaluations:
  1. Controlled Staged-Journey Benchmark (150 journeys split 60/20/20 into
     development/calibration/holdout per SENTINEL Technical Plan p. 12):
     - Freezes matching thresholds on the calibration split (target FMR <= 2%).
     - Scores no-link baseline, appearance-only baseline, and locked full linker
       once on the holdout split with 95% bootstrap confidence intervals.
     - Evaluates Zone Dwell and Aggregate Occupancy event Precision/Recall,
       coverage-gap interruption, and replay idempotency.
  2. Real CITIC Offline Replay (operational only — CITIC MOT15 lacks camera
     bounding-box/identity labels, so no accuracy numbers are fabricated).
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from multi_camera_intelligence import (
    AggregateOccupancyRule,
    AssociationConfig,
    RuleEngine,
    ZoneDwellRule,
    associate_track_segments,
    evaluate_event_detection,
    run_calibration_and_holdout_evaluation,
)


OUTPUT_DIR = ROOT / "outputs" / "person2" / "evaluation"


def _unit_vec(rng: np.random.Generator, dim: int = 32) -> np.ndarray:
    v = rng.normal(size=dim).astype(np.float32)
    norm = float(np.linalg.norm(v))
    return v / max(norm, 1e-6)


def _perturbed_vec(rng: np.random.Generator, base: np.ndarray, noise_std: float) -> list[float]:
    v = base + rng.normal(scale=noise_std, size=base.shape).astype(np.float32)
    norm = float(np.linalg.norm(v))
    return (v / max(norm, 1e-6)).tolist()


def generate_staged_pilot_benchmark(
    num_journeys: int = 150,
    seed: int = 2026,
) -> dict[str, Any]:
    """Generate a reproducible 60/20/20 staged multi-camera benchmark (Plan p. 12).

    Includes clear views, partial occlusion noise, similar-clothing impostor pairs,
    camera clock jitter, and temporary coverage gaps.
    """
    rng = np.random.default_rng(seed)
    cameras = ("CAM_A", "CAM_B", "CAM_C")
    transition_rules = {
        ("CAM_A", "CAM_B"): {"min_seconds": 2.0, "max_seconds": 14.0, "overlapping_views": False},
        ("CAM_B", "CAM_C"): {"min_seconds": 2.0, "max_seconds": 14.0, "overlapping_views": False},
    }

    # 60% dev, 20% calibration, 20% holdout (journeys strictly partitioned — no leakage).
    n_dev = int(num_journeys * 0.60)
    n_cal = int(num_journeys * 0.20)
    splits = {
        "development": (0, n_dev),
        "calibration": (n_dev, n_dev + n_cal),
        "holdout": (n_dev + n_cal, num_journeys),
    }

    out: dict[str, Any] = {
        "seed": seed,
        "num_journeys": num_journeys,
        "transition_rules": transition_rules,
        "splits": {},
    }

    # Shared wardrobe templates to create realistic similar-clothing impostors.
    shared_wardrobes = [_unit_vec(rng) for _ in range(6)]

    for split_name, (lo, hi) in splits.items():
        segments: list[dict[str, Any]] = []
        gt_ids: dict[str, str] = {}
        coverage_gaps: list[dict[str, Any]] = []
        t_cursor = 10.0

        for j in range(lo, hi):
            person_id = f"P-{j:04d}"
            # 15% of people share similar clothing with a nearby impostor.
            if j % 7 == 0:
                base_feat = shared_wardrobes[j % len(shared_wardrobes)]
                noise_std = 0.08
            else:
                base_feat = _unit_vec(rng)
                noise_std = 0.14 if (j % 5 == 0) else 0.09  # 20% partial occlusion noise

            # Simulate occasional concurrent impostor on another camera to test false-merge rejection.
            start_t = t_cursor
            seg_a_end = start_t + float(rng.uniform(4.0, 7.0))
            gap_ab = float(rng.uniform(3.0, 9.0))
            seg_b_start = seg_a_end + gap_ab
            seg_b_end = seg_b_start + float(rng.uniform(4.0, 7.0))
            gap_bc = float(rng.uniform(3.0, 9.0))
            seg_c_start = seg_b_end + gap_bc
            seg_c_end = seg_c_start + float(rng.uniform(4.0, 7.0))

            # Add realistic per-camera clock jitter within +/- 150ms.
            clock_unc_ms = 200.0
            key_a = f"CAM_A:E1:L{j + 1}"
            key_b = f"CAM_B:E1:L{j + 1}"
            key_c = f"CAM_C:E1:L{j + 1}"

            segments.append({
                "key": key_a, "camera": "CAM_A", "local_id": j + 1,
                "start": round(start_t, 3), "end": round(seg_a_end, 3), "samples": 12,
                "feature": _perturbed_vec(rng, base_feat, noise_std),
                "start_feature": _perturbed_vec(rng, base_feat, noise_std),
                "end_feature": _perturbed_vec(rng, base_feat, noise_std),
                "clock_uncertainty_ms": clock_unc_ms,
            })
            gt_ids[key_a] = person_id

            segments.append({
                "key": key_b, "camera": "CAM_B", "local_id": j + 1,
                "start": round(seg_b_start + float(rng.uniform(-0.1, 0.1)), 3),
                "end": round(seg_b_end, 3), "samples": 12,
                "feature": _perturbed_vec(rng, base_feat, noise_std),
                "start_feature": _perturbed_vec(rng, base_feat, noise_std),
                "end_feature": _perturbed_vec(rng, base_feat, noise_std),
                "clock_uncertainty_ms": clock_unc_ms,
            })
            gt_ids[key_b] = person_id

            segments.append({
                "key": key_c, "camera": "CAM_C", "local_id": j + 1,
                "start": round(seg_c_start + float(rng.uniform(-0.1, 0.1)), 3),
                "end": round(seg_c_end, 3), "samples": 12,
                "feature": _perturbed_vec(rng, base_feat, noise_std),
                "start_feature": _perturbed_vec(rng, base_feat, noise_std),
                "end_feature": _perturbed_vec(rng, base_feat, noise_std),
                "clock_uncertainty_ms": clock_unc_ms,
            })
            gt_ids[key_c] = person_id

            # Inject an impostor on CAM_B overlapping CAM_A in time (non-overlapping rooms -> must reject).
            if j % 4 == 0:
                imp_id = f"IMP-{j:04d}"
                imp_key = f"CAM_B:E1:L{9000 + j}"
                segments.append({
                    "key": imp_key, "camera": "CAM_B", "local_id": 9000 + j,
                    "start": round(start_t + 0.5, 3), "end": round(seg_a_end + 1.0, 3), "samples": 10,
                    "feature": _perturbed_vec(rng, base_feat, 0.07),
                    "start_feature": _perturbed_vec(rng, base_feat, 0.07),
                    "end_feature": _perturbed_vec(rng, base_feat, 0.07),
                    "clock_uncertainty_ms": clock_unc_ms,
                })
                gt_ids[imp_key] = imp_id

            # Inject a brief coverage gap on CAM_B every 15th journey.
            if j % 15 == 5:
                coverage_gaps.append({
                    "camera_id": "CAM_B",
                    "type": "capture_outage",
                    "start_sec": round(seg_a_end + 0.5, 3),
                    "end_sec": round(seg_a_end + 2.0, 3),
                    "duration_seconds": 1.5,
                })

            t_cursor = seg_c_end + 6.0

        out["splits"][split_name] = {
            "segments": segments,
            "ground_truth_ids": gt_ids,
            "coverage_gaps": coverage_gaps,
        }

    return out


def run_event_rule_benchmark() -> dict[str, Any]:
    """Evaluate Zone Dwell & Aggregate Occupancy precision/recall and coverage-gap handling."""
    zone_rule = ZoneDwellRule(
        rule_id="demo_zone_dwell",
        rule_version="1.0.0",
        zone_id="Zone_Entry",
        camera_id="CAM_A",
        xyxy=(0.2, 0.2, 0.8, 0.9),
        dwell_seconds=3.0,
        debounce_seconds=0.5,
        cooldown_seconds=10.0,
    )
    occ_rule = AggregateOccupancyRule(
        rule_id="hall_occupancy",
        rule_version="1.0.0",
        camera_id="CAM_A",
        threshold=3,
        cooldown_seconds=10.0,
    )
    engine = RuleEngine(
        site_id="pilot_training_site",
        zone_rules=[zone_rule],
        occupancy_rules=[occ_rule],
        camera_resolutions={"CAM_A": (1000, 1000)},
        recording_locators={"CAM_A": "CAM_A.mp4"},
        camera_clock_uncertainty_ms={"CAM_A": 120.0},
    )

    observations: list[dict[str, Any]] = []
    # 1. Valid 4s dwell by CAM_A:E1:L1 (t=0..4s) -> SHOULD fire zone_dwell.
    for sec in range(0, 5):
        observations.append({
            "camera": "CAM_A", "key": "CAM_A:E1:L1", "frame": sec * 5 + 1,
            "time": float(sec), "box": [400, 300, 600, 700], "conf": 0.9,
        })
    # 2. Short 2s pass-through by CAM_A:E1:L2 (t=10..12s) -> should NOT fire.
    for sec in range(10, 13):
        observations.append({
            "camera": "CAM_A", "key": "CAM_A:E1:L2", "frame": sec * 5 + 1,
            "time": float(sec), "box": [400, 300, 600, 700], "conf": 0.9,
        })
    # 3. Dwell interrupted by a coverage gap at t=22..24s -> MUST reset and NOT fire (2s before + 2s after).
    for sec in (20, 21, 22, 25, 26, 27):
        observations.append({
            "camera": "CAM_A", "key": "CAM_A:E1:L3", "frame": sec * 5 + 1,
            "time": float(sec), "box": [400, 300, 600, 700], "conf": 0.9,
        })
    # 4. Aggregate occupancy >= 3 at t=40s (3 people simultaneously) -> SHOULD fire aggregate_occupancy.
    for lid in (10, 11, 12):
        observations.append({
            "camera": "CAM_A", "key": f"CAM_A:E1:L{lid}", "frame": 201,
            "time": 40.0, "box": [100 + lid * 10, 300, 180 + lid * 10, 700], "conf": 0.88,
        })
    # 5. Valid 4s dwell by CAM_A:E1:L20 (t=60..64s) -> SHOULD fire zone_dwell.
    for sec in range(60, 65):
        observations.append({
            "camera": "CAM_A", "key": "CAM_A:E1:L20", "frame": sec * 5 + 1,
            "time": float(sec), "box": [400, 300, 600, 700], "conf": 0.92,
        })

    coverage_gaps = [
        {"camera_id": "CAM_A", "type": "capture_outage", "start_sec": 22.5, "end_sec": 24.5, "duration_seconds": 2.0}
    ]
    result = engine.evaluate(observations, coverage_gaps=coverage_gaps)
    replay = engine.evaluate(observations + observations, coverage_gaps=coverage_gaps)

    gt_events = [
        {"event_type": "zone_dwell", "camera_id": "CAM_A", "zone_id": "Zone_Entry", "start_sec": 0.0, "end_sec": 3.0},
        {"event_type": "aggregate_occupancy", "camera_id": "CAM_A", "zone_id": None, "start_sec": 40.0, "end_sec": 40.0},
        {"event_type": "zone_dwell", "camera_id": "CAM_A", "zone_id": "Zone_Entry", "start_sec": 60.0, "end_sec": 63.0},
    ]
    metrics = evaluate_event_detection(
        result["events"],
        gt_events,
        match_window_sec=2.0,
        total_camera_hours=1.0,
        coverage_gaps=coverage_gaps,
    )
    return {
        "event_metrics": metrics,
        "summary": result["summary"],
        "idempotent_replay_verified": [e["event_id"] for e in result["events"]] == [e["event_id"] for e in replay["events"]],
        "coverage_gap_interrupted_dwell": not any(e["segment_id"] == "CAM_A:E1:L3" for e in result["events"]),
        "occupancy_unavailable_marked_during_gap": result["summary"]["occupancy_unavailable_samples"] >= 1,
        "events": result["events"],
    }


def run_real_citic_replay_operational_check() -> dict[str, Any]:
    """Inspect latest saved CITIC run (if present) using Person 2 RuleEngine & Associator."""
    runs_dir = ROOT / "runs"
    if not runs_dir.is_dir():
        return {"available": False, "reason": "No runs/ directory found."}
    run_folders = sorted(
        [p for p in runs_dir.iterdir() if p.is_dir() and (p / "summary.json").is_file()],
        reverse=True,
    )
    if not run_folders:
        return {"available": False, "reason": "No saved offline run found under runs/."}
    latest = run_folders[0]
    summary = json.loads((latest / "summary.json").read_text(encoding="utf-8"))
    observations = json.loads((latest / "observations.json").read_text(encoding="utf-8"))
    tracklets = json.loads((latest / "tracklets.json").read_text(encoding="utf-8"))

    # Saved CITIC observations intentionally omit raw appearance embeddings; Person 2 must
    # mark cross-camera candidates without appearance features as `uncertain` (never forced links).
    assoc = associate_track_segments(tracklets, AssociationConfig(mode="full"))
    cam_res = {c: (1280, 720) for c in summary.get("cameras", [])}
    rules = [
        ZoneDwellRule(
            rule_id="citic_demo_zone",
            zone_id="Center_Corridor",
            camera_id=cam,
            xyxy=(0.2, 0.2, 0.8, 0.9),
            dwell_seconds=2.0,
        )
        for cam in summary.get("cameras", [])
    ]
    occ_rules = [
        AggregateOccupancyRule(rule_id=f"citic_occ_{cam}", camera_id=cam, threshold=2)
        for cam in summary.get("cameras", [])
    ]
    engine = RuleEngine(site_id="citic_offline", zone_rules=rules, occupancy_rules=occ_rules, camera_resolutions=cam_res)
    rule_out = engine.evaluate(observations)
    return {
        "available": True,
        "run_dir": str(latest),
        "capture": summary.get("capture"),
        "cameras": summary.get("cameras"),
        "observations_count": len(observations),
        "tracklets_count": len(tracklets),
        "association_without_persisted_embeddings": assoc["summary"],
        "rule_engine_summary": rule_out["summary"],
        "accuracy_limitation": (
            "CITIC MOT15 ground truth provides world floor positions (x,y,z) without camera-space "
            "bounding boxes or per-camera tracklet identity links; operational replay only."
        ),
    }


def render_markdown_report(report: dict[str, Any]) -> str:
    """Render a human-readable Markdown summary of calibration, holdout, event, and failure results."""
    bench = report["staged_pilot_benchmark"]
    res = bench["results"]
    cal = res["calibration"]
    hold_models = res["holdout"]["models"]
    ev = report["event_rule_benchmark"]
    ev_m = ev["event_metrics"]
    lines = [
        "# Person 2 Evaluation Summary",
        "",
        f"- **Generated (UTC):** {report['created_utc']}",
        f"- **Dataset Version:** `{bench['dataset_version']}` (seed={bench['seed']}, journeys={bench['num_journeys']})",
        f"- **Split Partition (60/20/20, zero leakage verified={res['leakage_verified']}):** "
        f"dev={bench['split_counts']['development']} segs, "
        f"calibration={bench['split_counts']['calibration']} segs, "
        f"holdout={bench['split_counts']['holdout']} segs",
        f"- **Frozen Thresholds (calibrated for FMR <= {cal['max_false_merge_rate_target']}):** "
        f"`confirm_score_min={cal['frozen_config']['confirm_score_min']}`, "
        f"`confirm_appearance_min={cal['frozen_config']['confirm_appearance_min']}`, "
        f"`uncertain_score_min={cal['frozen_config']['uncertain_score_min']}`",
        "",
        "## Calibration Split (Locked Thresholds)",
        "",
        f"- IDF1: `{cal['calibration_metrics']['idf1']}` | Continuity: `{cal['calibration_metrics']['complete_journey_continuity_rate']}` | "
        f"FMR: `{cal['calibration_metrics']['false_merge_rate']}` | "
        f"Assoc Precision/Recall: `{cal['calibration_metrics']['association_precision']}` / `{cal['calibration_metrics']['association_recall']}`",
        "",
        "## Holdout Split Comparison",
        "",
        "| Model | IDF1 (95% CI) | Continuity (95% CI) | Assoc Prec | Assoc Rec | FMR (95% CI) | Missed Segs | Unlinked | Uncertain |",
        "|---|---|---|---:|---:|---|---:|---:|---:|",
    ]
    for name, data in hold_models.items():
        m = data["metrics"]
        ci = data.get("confidence_intervals_95") or {}
        lines.append(
            f"| `{name}` | `{m['idf1']}` `{ci.get('idf1_95ci', [])}` | "
            f"`{m['complete_journey_continuity_rate']}` `{ci.get('complete_journey_continuity_95ci', [])}` | "
            f"`{m['association_precision']}` | `{m['association_recall']}` | "
            f"`{m['false_merge_rate']}` `{ci.get('false_merge_rate_95ci', [])}` | "
            f"{m['missed_segments']} | {m['unlinked_segments']} | {m['uncertain_candidates']} |"
        )

    full_fail = hold_models["full_linker_locked"].get("failure_analysis") or {}
    lines.extend([
        "",
        "## Holdout Failure Analysis (`full_linker_locked`)",
        "",
        f"- False merges recorded: `{len(full_fail.get('false_merges', []))}`",
        f"- Uncertain candidates recorded (held for human review, never merged): `{len(full_fail.get('uncertain_candidates', []))}`",
        f"- Missed true handoffs recorded: `{len(full_fail.get('missed_handoffs', []))}`",
        "",
        "## Event Detection Benchmark",
        "",
        f"- Precision / Recall / F1: `{ev_m['precision']}` / `{ev_m['recall']}` / `{ev_m['f1']}` (TP={ev_m['tp']}, FP={ev_m['fp']}, FN={ev_m['fn']})",
        f"- Duplicate Event Rate: `{ev_m['duplicate_event_rate']}` (`{ev_m['duplicate_events']}` duplicates)",
        f"- Boundary Accuracy: mean_start_err=`{ev_m['boundary_accuracy']['mean_start_error_sec']}s`, "
        f"mean_end_err=`{ev_m['boundary_accuracy']['mean_end_error_sec']}s`, "
        f"mean_temporal_iou=`{ev_m['boundary_accuracy']['mean_temporal_iou']}`",
        f"- Coverage-Gap Violations: `{ev_m['gap_violation_count']}`",
        f"- Coverage-Gap Interrupted Dwell: `{ev['coverage_gap_interrupted_dwell']}` | Idempotent Replay: `{ev['idempotent_replay_verified']}`",
        "",
    ])
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--journeys", type=int, default=150)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--max-fmr", type=float, default=0.02)
    args = parser.parse_args()

    benchmark = generate_staged_pilot_benchmark(num_journeys=args.journeys, seed=args.seed)
    cal_split = benchmark["splits"]["calibration"]
    hold_split = benchmark["splits"]["holdout"]

    base_cfg = AssociationConfig(
        mode="full",
        appearance_mode="cosine",
        transition_rules=benchmark["transition_rules"],
        max_clock_uncertainty_ms=2000.0,
    )
    eval_results = run_calibration_and_holdout_evaluation(
        cal_split["segments"],
        cal_split["ground_truth_ids"],
        hold_split["segments"],
        hold_split["ground_truth_ids"],
        base_config=base_cfg,
        calibration_gaps=cal_split["coverage_gaps"],
        holdout_gaps=hold_split["coverage_gaps"],
        max_false_merge_rate=args.max_fmr,
        n_bootstrap=80,
    )
    event_results = run_event_rule_benchmark()
    citic_replay = run_real_citic_replay_operational_check()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_path = OUTPUT_DIR / f"person2_evaluation_{stamp}.json"
    md_path = OUTPUT_DIR / f"person2_evaluation_{stamp}.md"
    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "schema_version": 2,
        "staged_pilot_benchmark": {
            "dataset_version": f"staged_3cam_v2_j{args.journeys}_s{args.seed}",
            "num_journeys": args.journeys,
            "seed": args.seed,
            "split_ratios": {"development": 0.60, "calibration": 0.20, "holdout": 0.20},
            "split_counts": {
                name: len(data["segments"]) for name, data in benchmark["splits"].items()
            },
            "results": eval_results,
        },
        "event_rule_benchmark": event_results,
        "real_citic_operational_replay": citic_replay,
    }
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    md_path.write_text(render_markdown_report(report), encoding="utf-8")
    print(json.dumps({
        "calibration_frozen_config": eval_results["calibration"]["frozen_config"],
        "holdout_models": {
            name: {
                "idf1": data["metrics"]["idf1"],
                "continuity": data["metrics"]["complete_journey_continuity_rate"],
                "association_precision": data["metrics"]["association_precision"],
                "association_recall": data["metrics"]["association_recall"],
                "false_merge_rate": data["metrics"]["false_merge_rate"],
                "missed_segments": data["metrics"]["missed_segments"],
                "uncertain_candidates": data["metrics"]["uncertain_candidates"],
                "ci_95": data["confidence_intervals_95"],
            }
            for name, data in eval_results["holdout"]["models"].items()
        },
        "event_metrics": event_results["event_metrics"],
        "idempotent_replay_verified": event_results["idempotent_replay_verified"],
        "coverage_gap_interrupted_dwell": event_results["coverage_gap_interrupted_dwell"],
        "citic_replay": citic_replay,
        "report_path": str(out_path),
        "markdown_report_path": str(md_path),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
