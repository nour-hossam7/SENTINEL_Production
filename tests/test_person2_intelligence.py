"""Comprehensive automated tests for Person 2: Multi-Camera Tracking & Event Intelligence."""
from __future__ import annotations

import json
import cv2
import numpy as np
import pytest

from citic_core import Settings, link_tracks
from live_bridge import run_bridge
from multi_camera_intelligence import (
    AggregateOccupancyRule,
    AssociationConfig,
    RuleEngine,
    ZoneDwellRule,
    associate_track_segments,
    calibrate_association_thresholds,
    deduplicate_events,
    evaluate_event_detection,
    evaluate_tracking_continuity,
    make_idempotent_event_id,
    run_calibration_and_holdout_evaluation,
)
from tools.person2_evaluation import (
    generate_staged_pilot_benchmark,
    run_event_rule_benchmark,
)


def _vec(values: list[float]) -> list[float]:
    arr = np.asarray(values, dtype=np.float32)
    return (arr / np.linalg.norm(arr)).tolist()


def _seg(
    key: str,
    camera: str,
    start: float,
    end: float,
    feat: list[float] | None,
    *,
    samples: int = 10,
    clock_uncertainty_ms: float | None = None,
) -> dict:
    return {
        "key": key,
        "camera": camera,
        "local_id": 1,
        "start": start,
        "end": end,
        "samples": samples,
        "feature": feat,
        "start_feature": feat,
        "end_feature": feat,
        "clock_uncertainty_ms": clock_uncertainty_ms,
    }


def test_association_confirmed_uncertain_rejected_outcomes_and_unlinked_preservation():
    f_match = _vec([1.0, 0.0, 0.0, 0.0])
    f_borderline = _vec([0.62, 0.78, 0.0, 0.0])  # cosine ~0.62 -> uncertain band
    f_unrelated = _vec([0.0, 0.0, 1.0, 0.0])     # cosine 0.0 -> rejected

    segs = [
        _seg("A:E1:L1", "A", 0.0, 4.0, f_match),
        _seg("B:E1:L1", "B", 6.0, 10.0, f_match),          # confirmed with A:E1:L1
        _seg("A:E1:L2", "A", 30.0, 34.0, f_match),
        _seg("B:E1:L2", "B", 38.0, 42.0, f_borderline),    # uncertain with A:E1:L2
        _seg("A:E1:L3", "A", 70.0, 74.0, f_match),
        _seg("B:E1:L3", "B", 76.0, 80.0, f_unrelated),     # rejected with A:E1:L3
    ]
    cfg = AssociationConfig(
        mode="full",
        appearance_mode="cosine",
        confirm_appearance_min=0.75,
        confirm_score_min=0.75,
        uncertain_score_min=0.50,
        reject_appearance_min=0.45,
        max_gap_sec=12.0,
    )
    res = associate_track_segments(segs, cfg)
    by_pair = {(c["source"], c["target"]): c for c in res["candidates"]}

    assert by_pair[("A:E1:L1", "B:E1:L1")]["outcome"] == "confirmed"
    assert by_pair[("A:E1:L2", "B:E1:L2")]["outcome"] == "uncertain"
    assert by_pair[("A:E1:L3", "B:E1:L3")]["outcome"] == "rejected"

    # Only confirmed pair shares a global ID; uncertain and rejected stay separate!
    assert res["mapping"]["A:E1:L1"] == res["mapping"]["B:E1:L1"]
    assert res["mapping"]["A:E1:L2"] != res["mapping"]["B:E1:L2"]
    assert res["mapping"]["A:E1:L3"] != res["mapping"]["B:E1:L3"]
    assert {"A:E1:L2", "B:E1:L2", "A:E1:L3", "B:E1:L3"} <= set(res["unlinked_segments"])
    assert len(by_pair[("A:E1:L1", "B:E1:L1")]["evidence_refs"]) == 2


def test_clock_uncertainty_allows_small_jitter_and_suspends_excessive_uncertainty():
    feat = _vec([1.0, 0.0, 0.0, 0.0])
    # Overlap of 0.3s caused by 250ms clock uncertainty on each camera (combined 500ms)
    # should still be permitted when within tolerance.
    segs_jitter = [
        _seg("A:E1:L1", "A", 0.0, 5.0, feat, clock_uncertainty_ms=250.0),
        _seg("B:E1:L1", "B", 4.7, 9.0, feat, clock_uncertainty_ms=250.0),
    ]
    cfg = AssociationConfig(
        mode="full",
        appearance_mode="cosine",
        confirm_appearance_min=0.70,
        confirm_score_min=0.70,
        max_clock_uncertainty_ms=1000.0,
    )
    ok_res = associate_track_segments(segs_jitter, cfg)
    assert ok_res["summary"]["confirmed"] == 1
    assert ok_res["mapping"]["A:E1:L1"] == ok_res["mapping"]["B:E1:L1"]

    # Excessive clock uncertainty (combined 3000ms > max 1000ms) suspends confirmation -> uncertain!
    segs_bad_clock = [
        _seg("A:E1:L2", "A", 0.0, 5.0, feat, clock_uncertainty_ms=1500.0),
        _seg("B:E1:L2", "B", 7.0, 12.0, feat, clock_uncertainty_ms=1500.0),
    ]
    bad_res = associate_track_segments(segs_bad_clock, cfg)
    assert bad_res["summary"]["confirmed"] == 0
    assert bad_res["summary"]["uncertain"] == 1
    assert bad_res["mapping"]["A:E1:L2"] != bad_res["mapping"]["B:E1:L2"]
    assert "clock_uncertainty_exceeds_tolerance" in bad_res["candidates"][0]["reasons"]


def test_coverage_gap_penalizes_and_flags_handoff_candidates():
    feat = _vec([1.0, 0.0, 0.0, 0.0])
    segs = [
        _seg("A:E1:L1", "A", 0.0, 4.0, feat),
        _seg("B:E1:L1", "B", 8.0, 12.0, feat),
    ]
    gaps = [{"camera_id": "B", "type": "capture_outage", "start_sec": 5.0, "end_sec": 7.5}]
    cfg = AssociationConfig(
        mode="full",
        appearance_mode="cosine",
        require_no_coverage_gap_for_confirm=True,
    )
    res = associate_track_segments(segs, cfg, coverage_gaps=gaps)
    assert res["summary"]["confirmed"] == 0
    assert res["summary"]["uncertain"] == 1
    assert res["candidates"][0]["coverage_gap_overlapping"] is True
    assert res["mapping"]["A:E1:L1"] != res["mapping"]["B:E1:L1"]


def test_missing_appearance_feature_marks_uncertain_never_forced_merge():
    segs = [
        _seg("A:E1:L1", "A", 0.0, 4.0, None),
        _seg("B:E1:L1", "B", 6.0, 10.0, _vec([1.0, 0.0, 0.0, 0.0])),
    ]
    res = associate_track_segments(segs, AssociationConfig(mode="full", appearance_mode="cosine"))
    assert res["summary"]["confirmed"] == 0
    assert res["summary"]["uncertain"] == 1
    assert res["candidates"][0]["status"] == "insufficient_evidence"
    assert res["mapping"]["A:E1:L1"] != res["mapping"]["B:E1:L1"]


def test_no_link_and_appearance_only_benchmark_modes():
    feat = _vec([1.0, 0.0, 0.0, 0.0])
    segs = [
        _seg("A:E1:L1", "A", 0.0, 4.0, feat),
        _seg("B:E1:L1", "B", 6.0, 10.0, feat),
    ]
    no_link = associate_track_segments(segs, AssociationConfig(mode="no_link"))
    assert no_link["summary"]["confirmed"] == 0
    assert no_link["mapping"]["A:E1:L1"] != no_link["mapping"]["B:E1:L1"]

    app_only = associate_track_segments(
        segs, AssociationConfig(mode="appearance_only", appearance_mode="cosine")
    )
    assert app_only["summary"]["confirmed"] == 1
    assert app_only["mapping"]["A:E1:L1"] == app_only["mapping"]["B:E1:L1"]


def test_zone_dwell_duration_debounce_cooldown_and_idempotent_replay():
    rule = ZoneDwellRule(
        rule_id="z_dwell",
        rule_version="2.1.0",
        zone_id="VaultDoor",
        camera_id="CAM_1",
        xyxy=(0.2, 0.2, 0.8, 0.9),
        dwell_seconds=3.0,
        debounce_seconds=0.6,
        cooldown_seconds=10.0,
    )
    engine = RuleEngine(
        site_id="site_alpha",
        zone_rules=[rule],
        camera_resolutions={"CAM_1": (1000, 1000)},
        recording_locators={"CAM_1": "CAM_1.mp4"},
        base_unix=1_700_000_000.0,
    )
    # Brief 0.5s glitch outside zone at t=1.5 is tolerated by debounce=0.6s.
    observations = [
        {"camera": "CAM_1", "key": "CAM_1:E1:L7", "frame": 1, "time": 0.0, "box": [400, 300, 600, 700], "conf": 0.9},
        {"camera": "CAM_1", "key": "CAM_1:E1:L7", "frame": 2, "time": 1.0, "box": [400, 300, 600, 700], "conf": 0.9},
        {"camera": "CAM_1", "key": "CAM_1:E1:L7", "frame": 3, "time": 1.5, "box": [10, 10, 50, 50], "conf": 0.9},
        {"camera": "CAM_1", "key": "CAM_1:E1:L7", "frame": 4, "time": 2.0, "box": [400, 300, 600, 700], "conf": 0.9},
        {"camera": "CAM_1", "key": "CAM_1:E1:L7", "frame": 5, "time": 3.2, "box": [400, 300, 600, 700], "conf": 0.9},
        {"camera": "CAM_1", "key": "CAM_1:E1:L7", "frame": 6, "time": 4.0, "box": [400, 300, 600, 700], "conf": 0.9},
    ]
    first = engine.evaluate(observations, now_unix=1_700_000_100.0)
    replay = engine.evaluate(observations + observations, now_unix=1_700_000_100.0)

    assert len(first["events"]) == 1
    ev = first["events"][0]
    assert ev["event_type"] == "zone_dwell"
    assert ev["rule_id"] == "z_dwell" and ev["rule_version"] == "2.1.0"
    assert ev["zone_id"] == "VaultDoor" and ev["segment_id"] == "CAM_1:E1:L7"
    assert ev["observed_interval"]["start_sec"] == 0.0
    assert ev["observed_interval"]["end_sec"] == 3.2
    assert ev["observed_interval"]["duration_sec"] == 3.2
    assert ev["observed_interval"]["start_at"] is not None
    assert ev["review_state"] == "pending"
    assert len(ev["evidence_refs"]) == 1
    assert ev["evidence_refs"][0]["status"] == "available"
    assert ev["evidence_refs"][0]["expires_at"] is not None

    # Idempotent replay produces identical event_id and zero duplicates.
    assert [e["event_id"] for e in replay["events"]] == [ev["event_id"]]
    assert len(deduplicate_events(first["events"] + replay["events"])) == 1


def test_coverage_gap_interrupts_zone_dwell_and_marks_occupancy_unavailable():
    result = run_event_rule_benchmark()
    assert result["coverage_gap_interrupted_dwell"] is True
    assert result["occupancy_unavailable_marked_during_gap"] is True
    assert result["idempotent_replay_verified"] is True
    assert result["event_metrics"]["precision"] == 1.0
    assert result["event_metrics"]["recall"] == 1.0
    assert result["event_metrics"]["fp"] == 0


def test_idf1_continuity_false_merge_rate_and_missed_segments_exact_math():
    f1 = _vec([1.0, 0.0, 0.0, 0.0])
    f2 = _vec([0.0, 1.0, 0.0, 0.0])
    segs = [
        _seg("A:L1", "A", 0.0, 4.0, f1, samples=10),
        _seg("B:L1", "B", 6.0, 10.0, f1, samples=10),
        _seg("A:L2", "A", 20.0, 24.0, f2, samples=10),
        _seg("B:L2", "B", 26.0, 30.0, f2, samples=10),
    ]
    gt = {"A:L1": "P1", "B:L1": "P1", "A:L2": "P2", "B:L2": "P2"}

    # Perfect linking -> IDF1=1.0, Continuity=1.0, False Merge Rate=0.0, Missed=0
    perfect = evaluate_tracking_continuity(
        segs,
        {"A:L1": "G-0001", "B:L1": "G-0001", "A:L2": "G-0002", "B:L2": "G-0002"},
        [
            {"source": "A:L1", "target": "B:L1", "outcome": "confirmed", "status": "linked"},
            {"source": "A:L2", "target": "B:L2", "outcome": "confirmed", "status": "linked"},
        ],
        gt,
    )
    assert perfect["idf1"] == 1.0
    assert perfect["complete_journey_continuity_rate"] == 1.0
    assert perfect["false_merge_rate"] == 0.0
    assert perfect["missed_segments"] == 0

    # One false merge between P1 and P2 -> False Merge Rate = 0.5, impure_global_groups = 1
    bad = evaluate_tracking_continuity(
        segs,
        {"A:L1": "G-0001", "B:L1": "G-0001", "A:L2": "G-0001", "B:L2": "G-0002"},
        [
            {"source": "A:L1", "target": "B:L1", "outcome": "confirmed", "status": "linked"},
            {"source": "B:L1", "target": "A:L2", "outcome": "confirmed", "status": "linked"},
        ],
        gt,
        expected_segment_keys={"A:L1", "B:L1", "A:L2", "B:L2", "C:L_MISSING"},
    )
    assert bad["false_merge_rate"] == 0.5
    assert bad["impure_global_groups"] == 1
    assert bad["upstream_missed_segments"] == 1
    assert bad["idf1"] < 1.0


def test_event_precision_recall_f1_and_false_alerts_per_camera_hour():
    preds = [
        {"event_id": "e1", "event_type": "zone_dwell", "camera_id": "A", "zone_id": "Z1", "observed_interval": {"start_sec": 10.5, "end_sec": 14.0}},
        {"event_id": "e2", "event_type": "zone_dwell", "camera_id": "A", "zone_id": "Z1", "observed_interval": {"start_sec": 90.0, "end_sec": 93.0}},  # FP
    ]
    gts = [
        {"event_type": "zone_dwell", "camera_id": "A", "zone_id": "Z1", "start_sec": 10.0, "end_sec": 13.0},
        {"event_type": "zone_dwell", "camera_id": "A", "zone_id": "Z1", "start_sec": 40.0, "end_sec": 44.0},  # FN
    ]
    m = evaluate_event_detection(preds, gts, match_window_sec=2.0, total_camera_hours=2.0)
    assert (m["tp"], m["fp"], m["fn"]) == (1, 1, 1)
    assert m["precision"] == 0.5
    assert m["recall"] == 0.5
    assert m["f1"] == 0.5
    assert m["false_alerts_per_camera_hour"] == 0.5


def test_calibration_freezes_thresholds_and_evaluates_once_on_holdout():
    bench = generate_staged_pilot_benchmark(num_journeys=30, seed=123)
    cal = bench["splits"]["calibration"]
    hold = bench["splits"]["holdout"]
    res = run_calibration_and_holdout_evaluation(
        cal["segments"],
        cal["ground_truth_ids"],
        hold["segments"],
        hold["ground_truth_ids"],
        base_config=AssociationConfig(
            mode="full",
            appearance_mode="cosine",
            transition_rules=bench["transition_rules"],
        ),
        calibration_gaps=cal["coverage_gaps"],
        holdout_gaps=hold["coverage_gaps"],
        max_false_merge_rate=0.02,
        n_bootstrap=20,
    )
    assert res["calibration"]["feasible_target_met"] is True
    models = res["holdout"]["models"]
    assert set(models) == {"no_link_baseline", "appearance_only_baseline", "full_linker_locked"}
    full_m = models["full_linker_locked"]["metrics"]
    no_link_m = models["no_link_baseline"]["metrics"]
    assert full_m["idf1"] > no_link_m["idf1"]
    assert full_m["false_merge_rate"] <= 0.05
    assert "idf1_95ci" in models["full_linker_locked"]["confidence_intervals_95"]


def test_citic_core_link_tracks_exposes_person2_outcomes_and_evidence_refs():
    feat = [1.0] + [0.0] * 127
    t1 = {
        "key": "A:L1", "camera": "A", "start": 0.0, "end": 4.0,
        "start_feature": feat, "end_feature": feat, "start_world": None, "end_world": None,
    }
    t2 = {
        "key": "B:L1", "camera": "B", "start": 6.0, "end": 10.0,
        "start_feature": feat, "end_feature": feat, "start_world": None, "end_world": None,
    }
    mapping, candidates = link_tracks([t1, t2], Settings(match_appearance_min=0.6, match_score_min=0.6))
    assert mapping["A:L1"] == mapping["B:L1"]
    assert candidates[0]["outcome"] == "confirmed"
    assert len(candidates[0]["evidence_refs"]) == 2


def test_live_bridge_exports_person2_candidate_outcomes_and_rule_events(tmp_path):
    vdir = tmp_path / "vids"
    vdir.mkdir()
    for name in ("A", "B"):
        writer = cv2.VideoWriter(str(vdir / f"{name}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 10, (80, 96))
        assert writer.isOpened()
        for _ in range(6):
            frame = np.zeros((96, 80, 3), dtype=np.uint8)
            cv2.rectangle(frame, (15, 10), (55, 85), (40, 170, 200), -1)
            writer.write(frame)
        writer.release()
    cfg_path = tmp_path / "live.json"
    cfg_path.write_text(
        json.dumps({
            "version": 1,
            "sources": [{"name": n, "path": f"vids/{n}.mp4"} for n in ("A", "B")],
            "analysis": {"stride": 1, "min_track_samples": 1, "crowd_threshold": 1},
            "ingestion": {"queue_capacity": 4, "pace_file_sources": False},
            "report_every_frames": 2,
        }),
        encoding="utf-8",
    )
    out = run_bridge(
        cfg_path,
        max_frames=8,
        tracker_factory=lambda *_: lambda _f: [{"id": 1, "box": [15, 10, 55, 85], "conf": 0.9}],
        output_dir=tmp_path / "out",
    )
    status = json.loads((out / "bridge_status.json").read_text(encoding="utf-8"))
    assert "candidate_outcomes" in status
    assert set(status["candidate_outcomes"]) == {"confirmed", "uncertain", "rejected"}
    assert "rule_events" in status
    assert len(status["rule_events"]) >= 1
    assert status["rule_events"][0]["event_type"] == "aggregate_occupancy"
    assert status["rule_events"][0]["review_state"] == "pending"
    assert make_idempotent_event_id("s", "r", "1", "A", None, None, "b") == make_idempotent_event_id("s", "r", "1", "A", None, None, "b")
