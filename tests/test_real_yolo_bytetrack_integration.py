"""Automated real-model YOLO11n + ByteTrack integration tests on local CITIC video.

Unlike unit tests that mock YOLO, these tests load the local models/yolo11n.pt
weights and execute real inference + lap-backed ByteTrack on real CITIC frames.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import pytest

from citic_core import Settings, YoloTracker
from live_bridge import run_bridge
from scripts.validate_setup import verify_h264_encoder, verify_model_manifest


ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "yolo11n.pt"
HALLWIDE_PATH = ROOT / "data" / "CITIC" / "capture1" / "HallWide.mp4"
PC_PATH = ROOT / "data" / "CITIC" / "capture1" / "PC.mp4"


@pytest.mark.skipif(
    not (MODEL_PATH.is_file() and HALLWIDE_PATH.is_file()),
    reason="Local models/yolo11n.pt and CITIC capture1/HallWide.mp4 required",
)
def test_real_yolo11n_and_bytetrack_detect_and_persist_id_on_citic_video():
    cfg = Settings(
        model=str(MODEL_PATH),
        conf=0.25,
        iou=0.7,
        imgsz=640,
        stride=1,
        device="auto",
        classes=[0],
    )
    tracker = YoloTracker(cfg)
    cap = cv2.VideoCapture(str(HALLWIDE_PATH))
    assert cap.isOpened()

    id_frames: dict[int, list[int]] = {}
    total_dets = 0
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 170)
        for offset in range(35):
            ok, frame = cap.read()
            assert ok and frame is not None
            h, w = frame.shape[:2]
            dets = tracker(frame)
            total_dets += len(dets)
            for det in dets:
                assert set(det.keys()) == {"id", "box", "conf"}
                x1, y1, x2, y2 = det["box"]
                assert 0 <= x1 < x2 <= w
                assert 0 <= y1 < y2 <= h
                assert 0.25 <= det["conf"] <= 1.0
                id_frames.setdefault(int(det["id"]), []).append(171 + offset)
    finally:
        cap.release()

    stats = tracker.get_performance_statistics()
    assert total_dets >= 20
    assert any(len(frames) >= 15 for frames in id_frames.values())
    assert stats["inference_calls"] == 35
    assert stats["inference_failures"] == 0
    assert stats["tracking_updates"] == 35
    assert stats["tracking_failures"] == 0
    assert stats["model_version"] == "yolo11n.pt"
    assert stats["track_buffer_updates"] == 90


@pytest.mark.skipif(
    not (MODEL_PATH.is_file() and HALLWIDE_PATH.is_file() and PC_PATH.is_file()),
    reason="Local models/yolo11n.pt and CITIC capture1 videos required",
)
def test_real_multi_camera_live_bridge_with_real_yolo_and_previews(tmp_path):
    config = tmp_path / "real_live.json"
    config.write_text(
        json.dumps({
            "version": 1,
            "sources": [
                {"name": "HallWide", "path": str(HALLWIDE_PATH)},
                {"name": "PC", "path": str(PC_PATH)},
            ],
            "analysis": {
                "model": str(MODEL_PATH),
                "device": "auto",
                "conf": 0.25,
                "stride": 5,
                "appearance_backend": "hsv",
                "min_track_samples": 1,
            },
            "ingestion": {
                "queue_capacity": 4,
                "pace_file_sources": False,
                "health_ttl_seconds": 5.0,
                "clock_alignment_method": "source_pts",
                "clock_uncertainty_ms": 40.0,
            },
            "save_previews": True,
            "report_every_frames": 4,
        }),
        encoding="utf-8",
    )

    out = run_bridge(config, max_frames=8, output_dir=tmp_path / "real_out")
    status = json.loads((out / "bridge_status.json").read_text(encoding="utf-8"))

    assert status["processed_frames"] == 8
    assert status["updated_at"] is not None
    assert status["health_ttl_seconds"] == 5.0
    assert set(status["cameras"]) == {"HallWide", "PC"}
    for cam in ("HallWide", "PC"):
        cam_health = status["cameras"][cam]
        assert cam_health["clock_alignment_method"] == "source_pts"
        assert cam_health["clock_uncertainty_ms"] == 40.0
        assert cam_health["clock_sync_verified"] is True
        assert cam_health["tracker_epoch"] >= 1
        assert cam_health["detector"]["inference_failures"] == 0
        assert cam_health["detector"]["tracking_failures"] == 0


def test_model_manifest_and_h264_preflight_checks():
    if MODEL_PATH.is_file():
        results = verify_model_manifest(ROOT)
        assert results
        assert all(item["ok"] for item in results), results
    enc_ok, detail = verify_h264_encoder()
    assert enc_ok, detail
