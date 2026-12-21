"""Comprehensive unit, regression, failure-injection, and full P1->P2 integration tests."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import torch
import yaml
from ultralytics.engine.results import Results
from ultralytics.trackers.byte_tracker import BYTETracker

import citic_core
from citic_core import (
    ResNet18Features,
    Settings,
    YoloTracker,
    get_appearance_backend_info,
    run_analysis,
    summarize_tracklets,
)
import live_bridge
from multi_camera_intelligence import (
    AggregateOccupancyRule,
    AssociationConfig,
    RuleEngine,
    TrackingObservation,
    ZoneDwellRule,
    associate_track_segments,
    compute_appearance_similarity,
    evaluate_event_detection,
    evaluate_tracking_continuity,
    merge_or_update_events,
    normalize_review_state,
    run_calibration_and_holdout_evaluation,
    update_review_state,
    validate_observation_contract,
    verify_no_split_leakage,
)
from scripts.validate_setup import validate_project_configs
from tools import person1_detection_evaluation as det_eval_tool
from tools.benchmark_pipeline import benchmark_camera_count, measure_camera_recovery_time
from video_processing import (
    CameraCaptureWorker,
    compute_file_sha256,
    evaluate_detections,
    evaluate_single_camera_tracking,
    load_coco_person_annotations,
    load_mot2d_annotations,
)


ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# 1. Person 1: Detection & Tracking Hardening
# ---------------------------------------------------------------------------

def _make_bytetrack_wrapper(rows_per_frame, *, fake_tracks=None):
    cfg_data = yaml.safe_load((ROOT / "configs" / "custom_bytetrack.yaml").read_text(encoding="utf-8"))
    args = SimpleNamespace(**cfg_data)

    class _Det:
        def __init__(self, frames):
            self.frames = list(frames)

        def predict(self, **kwargs):
            rows = self.frames.pop(0) if self.frames else []
            boxes = torch.tensor(rows, dtype=torch.float32).reshape(-1, 6)
            return [Results(orig_img=kwargs["source"], path="synth.jpg", names={0: "person"}, boxes=boxes)]

    tracker = YoloTracker.__new__(YoloTracker)
    tracker.cfg = Settings(conf=0.25, iou=0.7, imgsz=640, stride=1, classes=[0])
    tracker.conf = 0.25
    tracker.iou = 0.7
    tracker.device = "cpu"
    tracker.model = _Det(rows_per_frame)
    tracker.model_version = "yolo11n.pt"
    tracker.model_sha256 = None
    tracker.tracker_config_path = str(ROOT / "configs" / "custom_bytetrack.yaml")
    tracker.track_buffer_updates = int(cfg_data["track_buffer"])
    tracker._byte_tracker_class = BYTETracker
    tracker._tracker_args = args
    if fake_tracks is not None:
        tracker.tracker = SimpleNamespace(update=lambda _b, _f: np.asarray(fake_tracks, dtype=np.float32))
    else:
        tracker.tracker = BYTETracker(args=args)
    tracker.last_failure_stage = None
    tracker.containment_threshold = 0.90
    tracker.center_x_threshold = 0.25
    tracker.bottom_alignment_threshold = 0.08
    tracker.total_raw_detections = 0
    tracker.total_kept_detections = 0
    tracker.total_removed_detections = 0
    tracker.inference_seconds_total = 0.0
    tracker.inference_calls = 0
    tracker.inference_successes = 0
    tracker.inference_failures = 0
    tracker.tracking_calls = 0
    tracker.tracking_updates = 0
    tracker.tracking_failures = 0
    tracker.tracking_seconds_total = 0.0
    return tracker


@pytest.mark.parametrize("bad_imgsz", [0, -320, True, "640"])
def test_yolo_tracker_rejects_invalid_imgsz(tmp_path, bad_imgsz):
    weights = tmp_path / "dummy.pt"
    weights.write_bytes(b"not-a-model")
    with pytest.raises(ValueError, match="imgsz"):
        YoloTracker(Settings(model=str(weights), device="cpu", imgsz=bad_imgsz))


def test_yolo_tracker_wraps_corrupt_weights_cleanly(tmp_path):
    corrupt = tmp_path / "corrupt.pt"
    corrupt.write_bytes(b"this is definitely not a valid PyTorch checkpoint")
    with pytest.raises(ValueError, match="Failed to load local YOLO weights"):
        YoloTracker(Settings(model=str(corrupt), device="cpu"))


def test_yolo_tracker_rejects_invalid_frame_dims_and_filters_nan_and_duplicate_ids():
    tracker = _make_bytetrack_wrapper([
        [
            [10, 10, 80, 180, 0.90, 0],
            [float("nan"), 10, 80, 180, 0.85, 0],
            [10, 10, 80, 180, 1.50, 0],
        ]
    ])
    with pytest.raises(ValueError, match="2D or 3D"):
        tracker(np.zeros((10,), dtype=np.uint8))

    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    out = tracker(frame)
    assert len(out) == 1
    assert tracker.total_raw_detections == 1

    # Duplicate active track IDs and invalid <=0 IDs are sanitized cleanly.
    dup_tracker = _make_bytetrack_wrapper(
        [[]],
        fake_tracks=[
            [10, 10, 80, 180, 7, 0.65],
            [12, 12, 82, 182, 7, 0.92],  # duplicate active ID 7, higher conf wins
            [90, 10, 150, 180, 0, 0.88],  # invalid track ID 0
            [160, 10, 220, 180, -2, 0.80],  # invalid negative ID
        ],
    )
    sanitized = dup_tracker(frame)
    assert len(sanitized) == 1
    assert sanitized[0]["id"] == 7
    assert sanitized[0]["conf"] == pytest.approx(0.92)


def test_yolo_tracker_reset_recreates_bytetrack_state():
    tracker = _make_bytetrack_wrapper([[[10, 10, 80, 180, 0.90, 0]]])
    old_internal = tracker.tracker
    tracker.reset()
    assert tracker.tracker is not old_internal


def test_resnet18_blocks_silent_runtime_download_and_provenance_helper(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.hub, "get_dir", lambda: str(tmp_path / "empty_torch_hub"))
    with pytest.raises(FileNotFoundError, match="Runtime weight downloads are disabled"):
        ResNet18Features(device="cpu", allow_download=False)

    hsv_info = get_appearance_backend_info("hsv")
    assert hsv_info["feature_dim"] == 128 and hsv_info["is_person_reid_trained"] is False
    res_info = get_appearance_backend_info("resnet18")
    assert res_info["feature_dim"] == 512 and res_info["is_person_reid_trained"] is False
    onnx_info = get_appearance_backend_info("onnx", model_path="models/reid.onnx")
    assert onnx_info["is_person_reid_trained"] == "user_supplied_unverified"


# ---------------------------------------------------------------------------
# 2. Person 1: Detection & Single-Camera MOT Evaluation
# ---------------------------------------------------------------------------

def test_detection_evaluation_exact_metrics_and_empty_gt():
    gt = {
        1: [{"box": [10, 10, 50, 100]}, {"box": [100, 20, 160, 140]}],
        2: [],  # negative frame (no people)
    }
    preds = {
        1: [
            {"box": [10, 10, 50, 100], "conf": 0.95},    # TP (IoU=1.0)
            {"box": [200, 20, 240, 100], "conf": 0.60},  # FP
        ],
        2: [
            {"box": [5, 5, 30, 50], "conf": 0.40},       # FP on negative frame
        ],
    }
    metrics = evaluate_detections(preds, gt, latencies_sec=[0.02, 0.04])
    assert metrics["status"] == "evaluated"
    assert (metrics["tp"], metrics["fp"], metrics["fn"]) == (1, 2, 1)
    assert metrics["precision"] == pytest.approx(1 / 3, abs=1e-4)
    assert metrics["recall"] == pytest.approx(0.5, abs=1e-4)
    assert metrics["false_negative_rate"] == pytest.approx(0.5, abs=1e-4)
    assert metrics["false_positive_rate_negative_frames"] == pytest.approx(1.0, abs=1e-4)
    assert metrics["map_50"] is not None and 0.45 <= metrics["map_50"] <= 0.55
    assert metrics["map_50_95"] == metrics["map_50"]  # IoU=1.0 for the TP
    assert metrics["mean_latency_ms"] == pytest.approx(30.0)
    assert metrics["fps"] == pytest.approx(33.333, abs=1e-2)

    empty = evaluate_detections({}, {})
    assert empty["status"] == "no_ground_truth"
    assert empty["precision"] is None and empty["map_50"] is None


def test_annotation_loaders_parse_coco_and_mot2d_and_reject_world_only_citic(tmp_path):
    coco_file = tmp_path / "coco.json"
    coco_file.write_text(
        json.dumps({
            "images": [{"id": 1, "file_name": "f1.jpg", "width": 640, "height": 480}],
            "categories": [{"id": 1, "name": "person"}, {"id": 2, "name": "car"}],
            "annotations": [
                {"id": 10, "image_id": 1, "category_id": 1, "bbox": [10, 20, 40, 80], "iscrowd": 0},
                {"id": 11, "image_id": 1, "category_id": 2, "bbox": [50, 50, 100, 60], "iscrowd": 0},
            ],
        }),
        encoding="utf-8",
    )
    coco = load_coco_person_annotations(coco_file)
    assert coco["num_boxes"] == 1
    assert coco["frames"][1][0]["box"] == [10.0, 20.0, 50.0, 100.0]

    mot_file = tmp_path / "mot2d.txt"
    mot_file.write_text("1,7,10,20,40,80,1,-1,-1,-1\n2,7,12,20,40,80,1,-1,-1,-1\n", encoding="utf-8")
    mot = load_mot2d_annotations(mot_file)
    assert mot["num_boxes"] == 2
    assert mot["frames"][1][0]["id"] == 7

    # Real CITIC world-only MOT15 must be rejected cleanly (never fabricated into 2D metrics).
    citic_gt = ROOT / "data" / "CITIC" / "capture1_gt.mot.txt"
    with pytest.raises(ValueError, match="0 valid 2D image bounding boxes"):
        load_mot2d_annotations(citic_gt)


def test_single_camera_mot_metrics_perfect_vs_id_switch_and_fragmentation():
    gt = {
        1: [{"id": 1, "box": [10, 10, 60, 110]}],
        2: [{"id": 1, "box": [12, 10, 62, 110]}],
        3: [{"id": 1, "box": [14, 10, 64, 110]}],
        4: [{"id": 1, "box": [16, 10, 66, 110]}],
        5: [{"id": 1, "box": [18, 10, 68, 110]}],
    }
    perfect = evaluate_single_camera_tracking(gt, gt)
    assert perfect["mota"] == 1.0
    assert perfect["idf1"] == 1.0
    assert perfect["hota"] == 1.0
    assert perfect["id_switches"] == 0
    assert perfect["track_fragmentations"] == 0
    assert perfect["mostly_tracked"] == 1 and perfect["mostly_lost"] == 0

    # Frame 3 missed (fragmentation) and frame 4-5 switch to track ID 99 (ID switch).
    degraded_preds = {
        1: [{"id": 1, "box": [10, 10, 60, 110]}],
        2: [{"id": 1, "box": [12, 10, 62, 110]}],
        3: [],
        4: [{"id": 99, "box": [16, 10, 66, 110]}],
        5: [{"id": 99, "box": [18, 10, 68, 110]}],
    }
    degraded = evaluate_single_camera_tracking(degraded_preds, gt)
    assert degraded["fn"] == 1
    assert degraded["id_switches"] == 1
    assert degraded["track_fragmentations"] == 1
    assert degraded["mota"] == pytest.approx(1.0 - (1 + 0 + 1) / 5.0)
    assert degraded["idf1"] < 1.0
    assert degraded["hota"] < 1.0
    assert degraded["mostly_tracked"] == 1  # 4/5 = 80%

    empty = evaluate_single_camera_tracking({}, {})
    assert empty["status"] == "no_ground_truth" and empty["mota"] is None


def test_detection_eval_cli_records_model_hash_and_evaluates_2d_annotations(tmp_path, monkeypatch):
    weights = tmp_path / "yolo11n.pt"
    weights.write_bytes(b"fake-weights-bytes")
    video = tmp_path / "sample.mp4"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (160, 120))
    assert writer.isOpened()
    for _ in range(3):
        writer.write(np.zeros((120, 160, 3), dtype=np.uint8))
    writer.release()

    ann = tmp_path / "gt.txt"
    ann.write_text("1,1,10,10,40,80,1\n2,1,10,10,40,80,1\n3,1,10,10,40,80,1\n", encoding="utf-8")

    class _FakeTensor:
        def __init__(self, data):
            self._d = data

        def float(self):
            return self

        def cpu(self):
            return self

        def tolist(self):
            return self._d

    class _FakeBoxes:
        def __init__(self):
            self.conf = _FakeTensor([0.92])
            self.xyxy = _FakeTensor([[10.0, 10.0, 50.0, 90.0]])

        def __len__(self):
            return 1

    monkeypatch.setattr(det_eval_tool, "MODEL", weights)
    monkeypatch.setattr(det_eval_tool, "OUTPUT_DIR", tmp_path / "out")
    monkeypatch.setattr(det_eval_tool, "choose_device", lambda _d: "cpu")
    import sys
    monkeypatch.setitem(
        sys.modules,
        "ultralytics",
        SimpleNamespace(YOLO=lambda _p: SimpleNamespace(predict=lambda **_kw: [SimpleNamespace(boxes=_FakeBoxes())])),
    )

    summary_path = det_eval_tool.evaluate([video], max_frames=3, stride=1, device="cpu", annotations_path=ann)
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["model_sha256"] == compute_file_sha256(weights)
    assert summary["precision_recall_f1"]["precision"] == 1.0
    assert summary["precision_recall_f1"]["recall"] == 1.0
    assert summary["precision_recall_f1"]["map_50"] == 1.0
    assert summary["inference_latency_ms"]["mean"] is not None


# ---------------------------------------------------------------------------
# 3. Person 1: Webcam Ingestion, Expected FPS, Downtime, Config Validation
# ---------------------------------------------------------------------------

def test_webcam_device_index_config_and_capture_worker(tmp_path):
    cfg = tmp_path / "webcam.json"
    cfg.write_text(
        json.dumps({
            "version": 1,
            "sources": [{"name": "WEBCAM_0", "device_index": 0}],
        }),
        encoding="utf-8",
    )
    parsed = live_bridge.read_config(cfg)
    assert live_bridge._source_value(parsed["sources"][0], tmp_path) == 0

    bad_cfg = tmp_path / "bad_webcam.json"
    bad_cfg.write_text(
        json.dumps({"version": 1, "sources": [{"name": "W", "device_index": -1}]}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="device_index"):
        live_bridge.read_config(bad_cfg)

    seen_sources = []

    class _DevCap:
        def __init__(self, src):
            seen_sources.append(src)
            self.n = 0

        def isOpened(self):
            return True

        def get(self, prop):
            return 30.0 if prop == cv2.CAP_PROP_FPS else self.n * 33.3

        def read(self):
            if self.n >= 2:
                return False, None
            self.n += 1
            return True, np.zeros((32, 32, 3), dtype=np.uint8)

        def release(self):
            pass

    worker = CameraCaptureWorker(
        "WEBCAM_0",
        0,
        queue_capacity=4,
        retry_interval=0.01,
        max_retry_interval=0.02,
        max_retry_attempts=1,
        clock_alignment_method="source_pts",
        clock_uncertainty_ms=15.0,
        capture_factory=_DevCap,
    ).start()
    import time
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline and worker.health()["total_captured_frames"] < 2:
        time.sleep(0.01)
    pkt = worker.get()
    health = worker.health()
    worker.stop()

    assert seen_sources and seen_sources[0] == 0 and isinstance(seen_sources[0], int)
    assert health["is_device_source"] is True
    assert health["is_file_source"] is False
    assert health["expected_fps"] == 30.0
    assert health["downtime_seconds"] >= 0.0
    assert pkt is not None
    assert pkt.timestamp_source == "source_pts"
    assert pkt.clock_uncertainty_ms == 15.0


def test_validate_project_configs_passes_all_repo_configs():
    results = validate_project_configs(ROOT)
    assert len(results) == 5
    assert all(item["ok"] for item in results), results


# ---------------------------------------------------------------------------
# 4. Person 2: Cosine Fix, Entry/Exit Zones, Short Segments, Rule Engine, Eval
# ---------------------------------------------------------------------------

def test_cosine_similarity_is_strictly_monotonic_for_negative_angles():
    base = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    anti = np.array([-0.1, 0.995, 0.0, 0.0], dtype=np.float32)
    pos_small = np.array([0.1, 0.995, 0.0, 0.0], dtype=np.float32)
    sim_anti = compute_appearance_similarity(base, anti, mode="cosine")
    sim_pos = compute_appearance_similarity(base, pos_small, mode="cosine")
    sim_same = compute_appearance_similarity(base, base, mode="cosine")
    assert sim_anti == 0.0
    assert sim_anti < sim_pos < sim_same == 1.0


def test_entry_exit_zones_and_short_segment_gating_in_association():
    feat = [1.0, 0.0, 0.0, 0.0]
    seg_a_good = {
        "key": "A:E1:L1", "camera": "A", "start": 0.0, "end": 4.0, "samples": 8,
        "feature": feat, "end_foot": [0.9, 0.8], "start_frame": 1, "end_frame": 20,
    }
    seg_b_good = {
        "key": "B:E1:L1", "camera": "B", "start": 6.0, "end": 10.0, "samples": 8,
        "feature": feat, "start_foot": [0.1, 0.8], "start_frame": 30, "end_frame": 50,
    }
    seg_b_wrong_entry = {
        "key": "B:E1:L2", "camera": "B", "start": 6.0, "end": 10.0, "samples": 8,
        "feature": feat, "start_foot": [0.9, 0.2], "start_frame": 30, "end_frame": 50,
    }
    rules = {
        ("A", "B"): {
            "min_seconds": 0.5,
            "max_seconds": 10.0,
            "exit_zone": [0.7, 0.5, 1.0, 1.0],
            "entry_zone": [0.0, 0.5, 0.3, 1.0],
        }
    }
    cfg = AssociationConfig(
        mode="full",
        appearance_mode="cosine",
        transition_rules=rules,
        require_zone_match_for_confirm=True,
        min_segment_samples_for_confirm=3,
    )
    ok_res = associate_track_segments([seg_a_good, seg_b_good], cfg, recording_locators={"A": "a.mp4", "B": "b.mp4"})
    assert ok_res["summary"]["confirmed"] == 1
    cand = ok_res["candidates"][0]
    assert cand["zone_compatible"] is True
    assert cand["transition_compatible"] is True
    assert "confirm_score_min" in cand["decision_threshold"]
    assert cand["decision_reason"]
    assert cand["evidence_refs"][0]["clip_interval"]["start_frame"] == 1

    bad_zone = associate_track_segments([seg_a_good, seg_b_wrong_entry], cfg)
    assert bad_zone["summary"]["confirmed"] == 0
    assert bad_zone["candidates"][0]["outcome"] == "uncertain"
    assert bad_zone["candidates"][0]["zone_compatible"] is False
    assert "entry_exit_zone_mismatch" in bad_zone["candidates"][0]["reasons"]
    # Without recording_locators, evidence is honestly marked unavailable (not fabricated).
    assert bad_zone["candidates"][0]["evidence_refs"][0]["status"] == "unavailable"

    short_seg = dict(seg_b_good, key="B:E1:L_SHORT", samples=1)
    short_res = associate_track_segments([seg_a_good, short_seg], cfg)
    assert short_res["summary"]["confirmed"] == 0
    assert short_res["candidates"][0]["outcome"] == "uncertain"
    assert "short_or_incomplete_segment" in short_res["candidates"][0]["reasons"]


def test_zone_dwell_missing_observation_gap_and_exit_detection():
    rule = ZoneDwellRule(
        rule_id="z_gap",
        zone_id="Door",
        camera_id="CAM_1",
        xyxy=(0.2, 0.2, 0.8, 0.9),
        dwell_seconds=3.0,
        debounce_seconds=0.2,
        cooldown_seconds=5.0,
        max_observation_gap_sec=2.0,
    )
    engine = RuleEngine(site_id="s1", zone_rules=[rule], camera_resolutions={"CAM_1": (100, 100)})

    # Unobserved 6s gap between t=0 and t=6 MUST NOT invent continuous dwell!
    sparse_obs = [
        {"camera": "CAM_1", "key": "CAM_1:E1:L1", "frame": 1, "time": 0.0, "box": [40, 30, 60, 70], "conf": 0.9},
        {"camera": "CAM_1", "key": "CAM_1:E1:L1", "frame": 150, "time": 6.0, "box": [40, 30, 60, 70], "conf": 0.9},
    ]
    assert engine.evaluate(sparse_obs)["events"] == []

    # Continuous dwell from t=0..4 followed by clean exit at t=5 -> event_status="closed", exit_detected=True.
    full_visit = [
        {"camera": "CAM_1", "key": "CAM_1:E1:L2", "frame": i + 1, "time": float(i), "box": [40, 30, 60, 70], "conf": 0.85}
        for i in range(5)
    ] + [
        {"camera": "CAM_1", "key": "CAM_1:E1:L2", "frame": 6, "time": 5.0, "box": [1, 1, 10, 10], "conf": 0.85}
    ]
    res = engine.evaluate(full_visit, now_unix=1_700_000_000.0)
    assert len(res["events"]) == 1
    ev = res["events"][0]
    assert ev["event_status"] == "closed"
    assert ev["metadata"]["exit_detected"] is True
    assert ev["metadata"]["exit_time_sec"] == 5.0
    assert ev["metadata"]["visit_end_sec"] == 4.0
    assert ev["metadata"]["visit_duration_sec"] == 4.0
    assert ev["event_confidence"] == pytest.approx(0.85)
    assert ev["created_at"] is not None


def test_overlapping_camera_occupancy_deduplicates_observed_vs_inferred_and_handles_partial_coverage():
    rule = AggregateOccupancyRule(
        rule_id="atrium_occ",
        camera_id="CAM_A",
        camera_ids=("CAM_A", "CAM_B"),
        overlapping_cameras=True,
        zone_id="Atrium",
        threshold=2,
        cooldown_seconds=5.0,
    )
    engine = RuleEngine(site_id="s1", occupancy_rules=[rule])
    obs = [
        # At t=1.0: Person 1 confirmed on both CAM_A & CAM_B; Person 2 uncertain between CAM_A:L2 & CAM_B:L2.
        {"camera": "CAM_A", "key": "CAM_A:L1", "frame": 1, "time": 1.0, "box": [10, 10, 50, 90], "conf": 0.9},
        {"camera": "CAM_B", "key": "CAM_B:L1", "frame": 1, "time": 1.0, "box": [10, 10, 50, 90], "conf": 0.9},
        {"camera": "CAM_A", "key": "CAM_A:L2", "frame": 1, "time": 1.0, "box": [60, 10, 90, 90], "conf": 0.9},
        {"camera": "CAM_B", "key": "CAM_B:L2", "frame": 1, "time": 1.0, "box": [60, 10, 90, 90], "conf": 0.9},
        # At t=10.0: CAM_B is in a coverage gap -> partial coverage.
        {"camera": "CAM_A", "key": "CAM_A:L1", "frame": 250, "time": 10.0, "box": [10, 10, 50, 90], "conf": 0.9},
    ]
    assoc = {
        "mapping": {"CAM_A:L1": "G-0001", "CAM_B:L1": "G-0001", "CAM_A:L2": "G-0002", "CAM_B:L2": "G-0003"},
        "candidates": [
            {"source": "CAM_A:L1", "target": "CAM_B:L1", "camera_from": "CAM_A", "camera_to": "CAM_B", "outcome": "confirmed", "score": 0.95},
            {"source": "CAM_A:L2", "target": "CAM_B:L2", "camera_from": "CAM_A", "camera_to": "CAM_B", "outcome": "uncertain", "score": 0.58},
        ],
    }
    gaps = [{"camera_id": "CAM_B", "type": "capture_outage", "start_sec": 9.0, "end_sec": 12.0}]
    out = engine.evaluate(obs, coverage_gaps=gaps, association_result=assoc, now_unix=1_700_000_000.0)
    by_t = {row["time_sec"]: row for row in out["occupancy_timeline"]}

    # At t=1.0: 4 raw local observations, 3 confirmed groups (inferred), 1 uncertain merge -> range [2, 4].
    assert by_t[1.0]["observed_count"] == 4
    assert by_t[1.0]["inferred_count"] == 3
    assert by_t[1.0]["inferred_count_range"] == [2, 4]
    assert by_t[1.0]["association_uncertainty"] == 1
    assert by_t[1.0]["coverage_state"] == "available"

    # At t=10.0: CAM_B offline -> partial coverage, upper bound unknown (None).
    assert by_t[10.0]["coverage_state"] == "partial"
    assert by_t[10.0]["unavailable_cameras"] == ["CAM_B"]
    assert by_t[10.0]["inferred_count_range"] == [1, None]


def test_event_merge_update_review_states_and_leakage_and_boundary_eval():
    assert normalize_review_state("Pending Review") == "pending"
    ev1 = {"event_id": "e1", "review_state": "pending", "event_status": "active"}
    reviewed = update_review_state(ev1, "confirmed", reviewer="op1", note="verified", reviewed_at_unix=1_700_000_000.0)
    assert reviewed["review_state"] == "confirmed"
    # Replay of pending event preserves operator confirmation and updates status cleanly.
    merged = merge_or_update_events([reviewed], [{"event_id": "e1", "review_state": "pending", "event_status": "closed"}])
    assert merged["updated"] == 1 and merged["events"][0]["review_state"] == "confirmed"
    assert merged["events"][0]["event_status"] == "closed"
    # Identical replay is suppressed as duplicate.
    replay = merge_or_update_events(merged["events"], merged["events"])
    assert replay["duplicates_suppressed"] == 1

    # Split leakage guard raises ValueError when person or segment overlaps.
    with pytest.raises(ValueError, match="Data leakage detected"):
        verify_no_split_leakage({"A:1": "P1"}, {"B:2": "P1"})
    with pytest.raises(ValueError, match="Data leakage detected"):
        verify_no_split_leakage({"A:1": "P1"}, {"A:1": "P2"})

    # Event evaluation reports boundary accuracy, duplicate rate, and coverage-gap violations.
    preds = [
        {"event_id": "e1", "event_type": "zone_dwell", "camera_id": "A", "zone_id": "Z1", "observed_interval": {"start_sec": 10.5, "end_sec": 14.0}},
        {"event_id": "e1", "event_type": "zone_dwell", "camera_id": "A", "zone_id": "Z1", "observed_interval": {"start_sec": 10.5, "end_sec": 14.0}},
    ]
    gts = [{"event_type": "zone_dwell", "camera_id": "A", "zone_id": "Z1", "start_sec": 10.0, "end_sec": 13.5}]
    m = evaluate_event_detection(
        preds,
        gts,
        coverage_gaps=[{"camera_id": "A", "start_sec": 12.0, "end_sec": 12.5}],
    )
    assert m["duplicate_events"] == 1
    assert m["duplicate_event_rate"] == 0.5
    assert m["boundary_accuracy"]["mean_start_error_sec"] == 0.5
    assert m["boundary_accuracy"]["mean_end_error_sec"] == 0.5
    assert m["boundary_accuracy"]["mean_temporal_iou"] is not None
    assert m["gap_violation_count"] == 2

    # Empty tracking continuity set does not crash.
    empty_m = evaluate_tracking_continuity([], {}, [], {})
    assert empty_m["evaluated_segments"] == 0
    assert empty_m["association_precision"] is None


# ---------------------------------------------------------------------------
# 5. Full End-to-End Person 1 -> Person 2 Integration & Benchmark Smoke
# ---------------------------------------------------------------------------

def test_full_end_to_end_person1_to_person2_pipeline_and_contract_validation(tmp_path):
    """Video -> Detection -> Real ByteTrack -> Observations (Contract) -> Segments -> Association -> Events -> Eval."""
    dataset = tmp_path / "dataset"
    cap_dir = dataset / "capture_custom"
    cap_dir.mkdir(parents=True)
    for cam, color in (("CAM_A", (40, 180, 210)), ("CAM_B", (40, 180, 210))):
        writer = cv2.VideoWriter(str(cap_dir / f"{cam}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (160, 120))
        assert writer.isOpened()
        for f in range(30):
            frame = np.zeros((120, 160, 3), dtype=np.uint8)
            cv2.rectangle(frame, (50, 20), (100, 105), color, -1)
            writer.write(frame)
        writer.release()

    def real_bytetrack_factory(cam, _cfg):
        frames_rows = []
        for idx in range(30):
            # Person visible in CAM_A frames 0..9 (0.0..0.9s), then CAM_B frames 16..26 (1.6..2.6s).
            visible = (idx < 10) if cam == "CAM_A" else (16 <= idx <= 26)
            frames_rows.append([[50, 20, 100, 105, 0.92, 0]] if visible else [])
        return _make_bytetrack_wrapper(frames_rows)

    cfg = Settings(
        stride=1,
        duration_sec=3.0,
        min_track_samples=3,
        match_appearance_min=0.5,
        match_score_min=0.5,
        crowd_threshold=1,
        zones=[{"name": "EntryZone", "camera": "CAM_A", "xyxy": [0.1, 0.1, 0.9, 0.95], "dwell_sec": 0.4}],
    )
    run_dir = run_analysis(dataset, "capture_custom", ["CAM_A", "CAM_B"], cfg, tmp_path / "runs", tracker_factory=real_bytetrack_factory)

    observations = json.loads((run_dir / "observations.json").read_text(encoding="utf-8"))
    tracklets = json.loads((run_dir / "tracklets.json").read_text(encoding="utf-8"))
    candidates = json.loads((run_dir / "candidates.json").read_text(encoding="utf-8"))
    rule_events = json.loads((run_dir / "rule_events.json").read_text(encoding="utf-8"))

    # Every emitted observation must satisfy the formal Person 1 -> Person 2 contract.
    assert observations
    for obs in observations:
        assert validate_observation_contract(obs) == []

    # Real ByteTrack produced clean segments on both cameras and Person 2 confirmed their link.
    assert len(tracklets) == 2
    assert any(c["outcome"] == "confirmed" for c in candidates)
    assert tracklets[0]["global_id"] == tracklets[1]["global_id"]

    # Person 2 RuleEngine produced traceable zone_dwell + aggregate_occupancy events with real evidence locators.
    dwell_evs = [e for e in rule_events if e["event_type"] == "zone_dwell"]
    assert len(dwell_evs) == 1
    assert dwell_evs[0]["evidence_refs"][0]["status"] == "available"
    assert dwell_evs[0]["evidence_refs"][0]["recording_locator"] == "videos/CAM_A.mp4"
    assert dwell_evs[0]["related_candidate_links"]

    # Evaluate multi-camera association & events against known synthetic ground truth.
    gt_ids = {t["key"]: "PERSON_1" for t in tracklets}
    mapping = {t["key"]: t["global_id"] for t in tracklets}
    mc_metrics = evaluate_tracking_continuity(tracklets, mapping, candidates, gt_ids)
    assert mc_metrics["idf1"] == 1.0
    assert mc_metrics["false_merge_rate"] == 0.0
    assert mc_metrics["association_precision"] == 1.0
    assert mc_metrics["association_recall"] == 1.0

    ev_metrics = evaluate_event_detection(
        dwell_evs,
        [{"event_type": "zone_dwell", "camera_id": "CAM_A", "zone_id": "EntryZone", "start_sec": 0.0, "end_sec": 0.4}],
    )
    assert ev_metrics["precision"] == 1.0 and ev_metrics["recall"] == 1.0


def test_benchmark_helpers_smoke():
    rec = measure_camera_recovery_time()
    assert rec["successful_reconnections"] >= 1
    assert rec["stream_epoch"] >= 2
    assert rec["downtime_seconds"] >= 0.0

    res = benchmark_camera_count(1, frames_per_camera=8, use_real_yolo=False)
    assert res["total_processed_frames"] == 8
    assert res["event_generation_latency_ms"] >= 0.0
    assert res["end_to_end_aggregate_fps"] > 0.0
