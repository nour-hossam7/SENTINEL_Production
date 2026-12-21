"""Regression tests for Person 1 hardening: clock sync, timestamp discontinuities,
stale health freshness, bounded retries, worker restarts, and condition stress transforms.
"""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

import live_bridge
from citic_core import Settings, YoloTracker
from tools.person1_condition_evaluation import CONDITIONS, transform_frame
from video_processing import (
    CameraCaptureWorker,
    CameraManager,
    assess_health_freshness,
)


def wait_for(predicate, timeout=2.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.005)
    return predicate()


class SequenceCapture:
    def __init__(self, frames, media_times, *, fps=25.0):
        self.frames = list(frames)
        self.media_times = list(media_times)
        self.fps = fps
        self.index = 0
        self.pos_msec = 0.0
        self.released = False

    def isOpened(self):
        return True

    def get(self, prop):
        if prop == cv2.CAP_PROP_FPS:
            return self.fps
        if prop == cv2.CAP_PROP_POS_MSEC:
            return self.pos_msec
        return 0

    def read(self):
        if self.released or not self.frames:
            return False, None
        frame = self.frames.pop(0)
        if self.index < len(self.media_times):
            self.pos_msec = self.media_times[self.index]
        self.index += 1
        return True, frame

    def release(self):
        self.released = True


def test_clock_uncertainty_and_camera_health_contract_fields(tmp_path):
    source = tmp_path / "clocked.mp4"
    source.touch()
    imgs = [np.zeros((16, 16, 3), dtype=np.uint8) for _ in range(3)]
    worker = CameraCaptureWorker(
        "CAM_SYNC",
        str(source),
        queue_capacity=4,
        pace_file_sources=False,
        clock_alignment_method="ntp",
        clock_offset_ms=12.5,
        clock_uncertainty_ms=8.0,
        health_ttl_seconds=4.0,
        capture_factory=lambda _src: SequenceCapture(imgs, [0, 40, 80]),
    ).start()
    assert wait_for(lambda: worker.health()["status"] == "finished")
    health = worker.health()
    assert health["state"] == "finished"
    assert health["updated_at"] is not None
    assert health["last_frame_at"] is not None
    assert health["tracker_epoch"] == health["stream_epoch"] == 1
    assert health["gap_intervals"] == health["coverage_gaps"]
    assert health["source_timestamp_available"] is True
    assert health["last_source_timestamp"] == pytest.approx(0.08)
    assert health["timestamp_discontinuities"] == 0
    assert health["clock_alignment_method"] == "ntp"
    assert health["clock_offset_ms"] == 12.5
    assert health["clock_uncertainty_ms"] == 8.0
    assert health["clock_sync_verified"] is True
    assert health["health_ttl_seconds"] == 4.0
    worker.stop()


def test_timestamp_discontinuity_backward_and_forward_jumps_segment_epoch(tmp_path):
    source = tmp_path / "jumpy.mp4"
    source.touch()
    imgs = [np.full((8, 8, 3), i, dtype=np.uint8) for i in range(5)]
    # 0ms -> 40ms -> 80ms -> 15000ms (forward jump > 5s) -> 2000ms (backward jump)
    media_times = [0, 40, 80, 15000, 2000]
    worker = CameraCaptureWorker(
        "CAM_JUMP",
        str(source),
        queue_capacity=8,
        pace_file_sources=False,
        max_timestamp_jump_sec=5.0,
        capture_factory=lambda _src: SequenceCapture(imgs, media_times),
    ).start()
    assert wait_for(lambda: worker.health()["status"] == "finished")
    health = worker.health()
    assert health["timestamp_discontinuities"] == 2
    assert health["stream_epoch"] == 3
    assert health["tracker_epoch"] == 3
    disc_gaps = [g for g in health["coverage_gaps"] if g["type"] == "timestamp_discontinuity"]
    assert len(disc_gaps) == 2
    assert {g["reason"] for g in disc_gaps} == {
        "forward_source_timestamp_jump",
        "backward_source_timestamp_jump",
    }
    worker.stop()


def test_assess_health_freshness_detects_fresh_stale_and_missing():
    now = 1_700_000_100.0
    fresh = assess_health_freshness(
        {"updated_unix": now - 1.2, "health_ttl_seconds": 5.0}, now_unix=now
    )
    assert fresh["stale"] is False
    assert fresh["status"] == "fresh"
    assert fresh["age_seconds"] == pytest.approx(1.2)

    stale = assess_health_freshness(
        {"updated_unix": now - 12.5, "health_ttl_seconds": 5.0}, now_unix=now
    )
    assert stale["stale"] is True
    assert stale["status"] == "stale"
    assert stale["age_seconds"] == pytest.approx(12.5)

    unknown = assess_health_freshness({"processed_frames": 0}, now_unix=now)
    assert unknown["stale"] is True
    assert unknown["status"] == "unknown"


def test_max_retry_attempts_bounds_live_retries():
    attempts = 0

    class ClosedCapture:
        def isOpened(self):
            return False

        def release(self):
            pass

    def factory(_source):
        nonlocal attempts
        attempts += 1
        return ClosedCapture()

    worker = CameraCaptureWorker(
        "CAM_FAIL",
        "rtsp://127.0.0.1:8554/offline",
        retry_interval=0.005,
        max_retry_interval=0.01,
        max_retry_attempts=3,
        capture_factory=factory,
    ).start()
    assert wait_for(lambda: worker.health()["status"] == "error", timeout=2.0)
    health = worker.health()
    assert attempts == 3
    assert health["failed_open_attempts"] == 3
    assert health["max_retry_attempts"] == 3
    assert "max retry attempts (3) exceeded" in (health["last_error"] or "")
    assert worker.stop()


def test_processing_worker_transient_failure_restarts_and_recovers_camera_only(tmp_path, monkeypatch):
    sources = []
    for name in ("A", "B"):
        path = tmp_path / f"{name}.mp4"
        path.touch()
        sources.append({"name": name, "path": path.name})
    config = tmp_path / "live.json"
    config.write_text(
        json.dumps({
            "version": 1,
            "sources": sources,
            "analysis": {"stride": 1, "appearance_backend": "hsv", "min_track_samples": 1},
            "ingestion": {
                "queue_capacity": 8,
                "pace_file_sources": False,
                "max_worker_restarts": 2,
            },
            "report_every_frames": 100,
        }),
        encoding="utf-8",
    )

    real_manager = live_bridge.CameraManager

    def manager_factory(src_map, **options):
        def cap_factory(_src):
            imgs = [np.zeros((64, 80, 3), dtype=np.uint8) for _ in range(4)]
            return SequenceCapture(imgs, [0, 40, 80, 120])
        return real_manager(src_map, capture_factory=cap_factory, **options)

    monkeypatch.setattr(live_bridge, "CameraManager", manager_factory)

    original_start = threading.Thread.start
    a_starts = {"count": 0}

    def fail_first_processing_a(thread):
        if thread.name == "processing-A":
            a_starts["count"] += 1
            if a_starts["count"] == 1:
                raise RuntimeError("transient processing thread start failure")
        return original_start(thread)

    monkeypatch.setattr(threading.Thread, "start", fail_first_processing_a)

    tracker_creations = {"A": 0, "B": 0}

    def tracker_factory(cam, _cfg):
        tracker_creations[cam] += 1
        return lambda _frame: [{"id": 1, "box": [10, 10, 50, 55], "conf": 0.9}]

    out = live_bridge.run_bridge(config, tracker_factory=tracker_factory, output_dir=tmp_path / "out")
    status = json.loads((out / "bridge_status.json").read_text(encoding="utf-8"))

    assert status["run_partial"] is True
    assert status["cameras"]["A"]["processing_worker_restarts"] == 1
    assert status["cameras"]["B"]["processing_worker_restarts"] == 0
    assert status["cameras"]["A"]["frames"] == 4
    assert status["cameras"]["B"]["frames"] == 4
    assert tracker_creations["A"] >= 2
    assert tracker_creations["B"] == 1
    assert any(
        gap["camera_id"] == "A" and gap["type"] == "processing_worker_restart"
        for gap in status["coverage_gaps"]
    )
    assert status["observation_segments"]
    seg = status["observation_segments"][0]
    assert {"segment_id", "camera_id", "tracker_epoch", "start_at", "end_at", "coverage_state", "model_version"} <= set(seg)


def test_capture_worker_unexpected_crash_is_restarted_by_bridge_with_new_epoch(tmp_path, monkeypatch):
    monkeypatch.setenv("CAM_A_URL", "rtsp://127.0.0.1:8554/a")
    monkeypatch.setenv("CAM_B_URL", "rtsp://127.0.0.1:8555/b")
    config = tmp_path / "crash.json"
    config.write_text(
        json.dumps({
            "version": 1,
            "sources": [
                {"name": "A", "env_var": "CAM_A_URL"},
                {"name": "B", "env_var": "CAM_B_URL"},
            ],
            "analysis": {"stride": 1, "appearance_backend": "hsv", "min_track_samples": 1},
            "ingestion": {
                "queue_capacity": 4,
                "retry_interval": 0.01,
                "max_retry_interval": 0.02,
                "max_worker_restarts": 2,
                "pace_file_sources": False,
            },
        }),
        encoding="utf-8",
    )

    open_counts = {"A": 0, "B": 0}

    class LiveInfiniteCapture:
        def __init__(self, camera):
            self.camera = camera
            self.released = False
            self.count = 0

        def isOpened(self):
            return True

        def get(self, prop):
            if prop == cv2.CAP_PROP_POS_MSEC:
                return self.count * 40
            return 25 if prop == cv2.CAP_PROP_FPS else 0

        def read(self):
            if self.released:
                return False, None
            self.count += 1
            time.sleep(0.002)
            return True, np.zeros((64, 80, 3), dtype=np.uint8)

        def release(self):
            self.released = True

    original_enqueue = CameraCaptureWorker._enqueue
    crashed_once = {"done": False}

    def crash_camera_a_once(self, packet):
        if self.camera_id == "A" and not crashed_once["done"]:
            crashed_once["done"] = True
            raise RuntimeError("simulated unexpected capture worker crash")
        return original_enqueue(self, packet)

    monkeypatch.setattr(CameraCaptureWorker, "_enqueue", crash_camera_a_once)

    real_manager = live_bridge.CameraManager

    def manager_factory(sources, **options):
        def cap_factory(uri):
            cam = "A" if uri.endswith("/a") else "B"
            open_counts[cam] += 1
            return LiveInfiniteCapture(cam)
        return real_manager(sources, capture_factory=cap_factory, **options)

    monkeypatch.setattr(live_bridge, "CameraManager", manager_factory)

    out = live_bridge.run_bridge(
        config,
        max_frames=12,
        tracker_factory=lambda *_: lambda _frame: [],
        output_dir=tmp_path / "out",
    )
    status = json.loads((out / "bridge_status.json").read_text(encoding="utf-8"))
    assert status["run_partial"] is True
    assert status["cameras"]["A"]["capture_worker_restarts"] >= 1
    assert status["cameras"]["A"]["stream_epoch"] >= 2
    assert status["cameras"]["B"]["capture_worker_restarts"] == 0
    assert status["cameras"]["B"]["frames"] > 0
    assert any(
        g["camera_id"] == "A" and g["type"] == "capture_worker_restart"
        for g in status["coverage_gaps"]
    )


def test_custom_tracker_config_and_condition_transforms(tmp_path):
    bad_cfg = tmp_path / "missing.yaml"
    weights = tmp_path / "dummy.pt"
    weights.touch()
    with pytest.raises(FileNotFoundError, match="ByteTrack configuration not found"):
        YoloTracker(Settings(model=str(weights), device="cpu", tracker_config=str(bad_cfg)))

    sample = np.full((120, 160, 3), 120, dtype=np.uint8)
    for condition in CONDITIONS:
        transformed = transform_frame(sample, condition, local_index=40)
        assert transformed.shape == sample.shape
        assert transformed.dtype == np.uint8


def test_atomic_json_retries_transient_windows_permission_error(tmp_path, monkeypatch):
    target = tmp_path / "bridge_status.json"
    attempts = {"count": 0}
    original_replace = Path.replace

    def flaky_replace(self, dst):
        if self.name == "bridge_status.tmp":
            attempts["count"] += 1
            if attempts["count"] <= 2:
                raise PermissionError("simulated Windows concurrent reader lock")
        return original_replace(self, dst)

    monkeypatch.setattr(Path, "replace", flaky_replace)
    live_bridge._atomic_json(target, {"version": 1, "ok": True})
    assert attempts["count"] == 3
    assert json.loads(target.read_text(encoding="utf-8")) == {"version": 1, "ok": True}


def test_streamlit_app_renders_cleanly_with_apptest(tmp_path, monkeypatch):
    apptest_mod = pytest.importorskip("streamlit.testing.v1")
    repo_root = Path(__file__).resolve().parents[1]
    real_capture1 = repo_root / "data" / "CITIC" / "capture1"
    if not real_capture1.is_dir() or not list(real_capture1.glob("*.mp4")):
        cap_dir = tmp_path / "capture1"
        cap_dir.mkdir(parents=True)
        for cam in ("HallWide", "PC", "PF"):
            writer = cv2.VideoWriter(str(cap_dir / f"{cam}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (64, 48))
            assert writer.isOpened()
            for _ in range(5):
                writer.write(np.zeros((48, 64, 3), dtype=np.uint8))
            writer.release()
        monkeypatch.setenv("CITIC_DATASET_PATH", str(tmp_path))
    app_file = repo_root / "app.py"
    at = apptest_mod.AppTest.from_file(str(app_file), default_timeout=30)
    at.run()
    assert not at.exception
    assert len(at.tabs) == 8
