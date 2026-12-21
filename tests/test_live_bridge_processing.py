from __future__ import annotations

import json
import queue
import threading
import time
from pathlib import Path

import numpy as np
import pytest

import live_bridge
from video_processing import CameraManager, FramePacket
from video_processing.processing import CameraProcessingWorker, FrameBudget, FrameProcessingResult


def wait_for(predicate, timeout=2.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.005)
    return predicate()


class FiniteCapture:
    def __init__(self, count, marker=0):
        self.frames = [np.full((64, 80, 3), marker + i, dtype=np.uint8) for i in range(count)]
        self.pos = 0
        self.released = False

    def isOpened(self):
        return True

    def get(self, prop):
        if prop == live_bridge.cv2.CAP_PROP_FPS:
            return 0
        if prop == live_bridge.cv2.CAP_PROP_POS_MSEC:
            return self.pos * 40
        return 0

    def read(self):
        if self.released or not self.frames:
            return False, None
        frame = self.frames.pop(0)
        self.pos += 1
        return True, frame

    def release(self):
        self.released = True


def make_config(tmp_path, names, *, queue_capacity=8, stride=1):
    sources = []
    for name in names:
        path = tmp_path / f"{name}.mp4"
        path.touch()
        sources.append({"name": name, "path": path.name})
    config = tmp_path / "live.json"
    config.write_text(json.dumps({
        "version": 1,
        "sources": sources,
        "analysis": {"stride": stride, "appearance_backend": "hsv", "min_track_samples": 1},
        "ingestion": {"queue_capacity": queue_capacity, "pace_file_sources": False},
        "report_every_frames": 1000,
    }), encoding="utf-8")
    return config


def install_finite_capture_factory(monkeypatch, counts, markers=None):
    real_manager = live_bridge.CameraManager
    markers = markers or {}

    def manager_factory(sources, **options):
        def capture_factory(source):
            camera = Path(source).stem
            return FiniteCapture(counts[camera], markers.get(camera, 0))
        return real_manager(sources, capture_factory=capture_factory, **options)

    monkeypatch.setattr(live_bridge, "CameraManager", manager_factory)


def test_slow_camera_processing_does_not_delay_other_camera(tmp_path, monkeypatch):
    config = make_config(tmp_path, ["A", "B"])
    install_finite_capture_factory(monkeypatch, {"A": 6, "B": 6})
    a_started = threading.Event()
    release_a = threading.Event()
    b_finished = threading.Event()
    calls = {"A": 0, "B": 0}
    calls_lock = threading.Lock()

    def tracker_factory(camera, _settings):
        def process(_frame):
            with calls_lock:
                calls[camera] += 1
                camera_calls = calls[camera]
            if camera == "A" and camera_calls == 1:
                a_started.set()
                release_a.wait(3)
            if camera == "B" and camera_calls == 6:
                b_finished.set()
            return []
        return process

    outcome = {}

    def run():
        try:
            outcome["path"] = live_bridge.run_bridge(
                config, tracker_factory=tracker_factory, output_dir=tmp_path / "out"
            )
        except Exception as exc:  # surfaced in the test thread below
            outcome["error"] = exc

    bridge_thread = threading.Thread(target=run)
    bridge_thread.start()
    try:
        assert a_started.wait(2), "camera A should begin frame 1 and block"
        assert b_finished.wait(2), "camera B should finish while camera A is blocked"
        with calls_lock:
            assert calls["A"] == 1
    finally:
        release_a.set()
    bridge_thread.join(5)
    assert not bridge_thread.is_alive()
    assert "error" not in outcome
    status = json.loads((outcome["path"] / "bridge_status.json").read_text(encoding="utf-8"))
    assert status["cameras"]["A"]["frames"] == 6
    assert status["cameras"]["B"]["frames"] == 6
    assert status["processing_workers_stopped"] == {"A": True, "B": True}


def test_camera_local_processing_failure_does_not_stop_other_workers(tmp_path, monkeypatch):
    config = make_config(tmp_path, ["A", "B"])
    install_finite_capture_factory(monkeypatch, {"A": 4, "B": 4})
    tracker_creations = {"A": 0, "B": 0}
    b_calls = []

    def tracker_factory(camera, _settings):
        tracker_creations[camera] += 1
        if camera == "A" and tracker_creations[camera] == 1:
            class FailsOnce:
                last_failure_stage = None

                def __call__(self, _frame):
                    raise RuntimeError("synthetic camera-local processing failure")
            return FailsOnce()

        def process(_frame):
            if camera == "B":
                b_calls.append(1)
            return []
        return process

    out = live_bridge.run_bridge(config, tracker_factory=tracker_factory, output_dir=tmp_path / "out")
    status = json.loads((out / "bridge_status.json").read_text(encoding="utf-8"))
    assert status["cameras"]["A"]["errors"] >= 1
    assert tracker_creations["A"] >= 2
    assert len(b_calls) == 4
    assert status["cameras"]["B"]["errors"] == 0
    assert status["cameras"]["B"]["frames"] == 4


def test_processor_backpressure_keeps_input_and_result_queues_bounded_and_drains_on_stop():
    capture_queue = queue.Queue(maxsize=1)
    release_second = threading.Event()
    second_started = threading.Event()

    def packet(index):
        return FramePacket("A", np.zeros((2, 2, 3)), index, float(index), float(index), 1)

    def get_packet():
        try:
            return capture_queue.get_nowait()
        except queue.Empty:
            return None

    def process(frame_packet, _context):
        if frame_packet.frame_index == 2:
            second_started.set()
            release_second.wait(2)
        return {"observations": []}

    worker = CameraProcessingWorker(
        "A", get_packet=get_packet, input_finished=lambda: False,
        process_packet=process, context={}, result_queue_capacity=1,
        stride=1, frame_budget=FrameBudget(0),
    ).start()
    capture_queue.put(packet(1))
    try:
        # Wait until result 1 fills the result queue and frame 2 is in flight.
        assert wait_for(worker.result_queue.full)
        capture_queue.put(packet(2))
        assert second_started.wait(1)
        capture_queue.put(packet(3))
        assert capture_queue.qsize() == 1
        with pytest.raises(queue.Full):
            capture_queue.put_nowait(packet(4))
    finally:
        release_second.set()
    worker.request_stop()
    first = worker.result_queue.get(timeout=1)
    second = worker.result_queue.get(timeout=1)
    assert [first.frame_index, second.frame_index] == [1, 2]
    assert worker.join(1)
    health = worker.health()
    assert health["result_queue_size"] <= health["result_queue_capacity"] == 1
    assert health["frames_completed"] == 2


def test_bridge_drains_full_result_queue_during_finite_file_shutdown(tmp_path, monkeypatch):
    config = make_config(tmp_path, ["A"], queue_capacity=2)
    install_finite_capture_factory(monkeypatch, {"A": 12})
    payload = json.loads(config.read_text(encoding="utf-8"))
    payload["report_every_frames"] = 1
    config.write_text(json.dumps(payload), encoding="utf-8")
    summary_started = threading.Event()
    release_summary = threading.Event()
    created_workers = []
    original_worker = live_bridge.CameraProcessingWorker
    original_summary = live_bridge.summarize_tracklets

    def recording_worker(*args, **kwargs):
        worker = original_worker(*args, **kwargs)
        created_workers.append(worker)
        return worker

    def slow_summary(*args, **kwargs):
        summary_started.set()
        release_summary.wait(2)
        return original_summary(*args, **kwargs)

    monkeypatch.setattr(live_bridge, "CameraProcessingWorker", recording_worker)
    monkeypatch.setattr(live_bridge, "summarize_tracklets", slow_summary)
    outcome = {}

    def run():
        try:
            outcome["path"] = live_bridge.run_bridge(
                config,
                tracker_factory=lambda *_: lambda _frame: [
                    {"id": 1, "box": [15, 5, 55, 60], "conf": 0.8}
                ],
                output_dir=tmp_path / "out",
            )
        except Exception as exc:
            outcome["error"] = exc

    bridge_thread = threading.Thread(target=run)
    bridge_thread.start()
    try:
        assert summary_started.wait(2)
        worker = created_workers[0]
        # Hold the coordinator inside reporting while its result queue fills,
        # then verify finite-file shutdown drains those completed messages.
        while not worker.result_queue.full():
            worker.result_queue.put_nowait(FrameProcessingResult(
                camera_id="A", frame_index=10_000 + worker.result_queue.qsize(),
                capture_timestamp=0.0, arrival_monotonic=time.monotonic(),
                stream_epoch=1, media_timestamp=None, selected_for_processing=False,
            ))
    finally:
        release_summary.set()
    bridge_thread.join(5)
    assert not bridge_thread.is_alive()
    assert "error" not in outcome
    status = json.loads((outcome["path"] / "bridge_status.json").read_text(encoding="utf-8"))
    assert status["cameras"]["A"]["status"] == "finished"
    assert status["cameras"]["A"]["processing_result_queue_size"] == 0
    assert status["processing_workers_stopped"] == {"A": True}
    assert not (outcome["path"] / "bridge_status.tmp").exists()


def test_per_camera_processing_preserves_fifo_order(tmp_path, monkeypatch):
    config = make_config(tmp_path, ["A", "B"], queue_capacity=8, stride=2)
    install_finite_capture_factory(monkeypatch, {"A": 5, "B": 5}, {"A": 10, "B": 30})
    observed = {"A": [], "B": []}

    def tracker_factory(camera, _settings):
        return lambda frame: (observed[camera].append(int(frame[0, 0, 0])) or [])

    out = live_bridge.run_bridge(config, tracker_factory=tracker_factory, output_dir=tmp_path / "out")
    status = json.loads((out / "bridge_status.json").read_text(encoding="utf-8"))
    assert observed["A"] == [10, 12, 14]
    assert observed["B"] == [30, 32, 34]
    assert status["processed_frames"] == 6


def test_detector_models_are_distinct_per_camera(tmp_path, monkeypatch):
    config = make_config(tmp_path, ["A", "B"])
    install_finite_capture_factory(monkeypatch, {"A": 2, "B": 2})
    constructed = []

    class FakeYoloTracker:
        def __init__(self, _settings, shared_model=None):
            self.model = shared_model if shared_model is not None else object()
            constructed.append(self)

        def __call__(self, _frame):
            return []

        def get_performance_statistics(self):
            return {"metrics_available": True}

    monkeypatch.setattr(live_bridge, "YoloTracker", FakeYoloTracker)
    out = live_bridge.run_bridge(config, output_dir=tmp_path / "out")
    status = json.loads((out / "bridge_status.json").read_text(encoding="utf-8"))
    assert len(constructed) == 2
    assert constructed[0].model is not constructed[1].model
    assert status["cameras"]["A"]["frames"] == status["cameras"]["B"]["frames"] == 2


def test_model_backed_feature_extractors_are_distinct_per_camera(tmp_path, monkeypatch):
    config = make_config(tmp_path, ["A", "B"])
    install_finite_capture_factory(monkeypatch, {"A": 2, "B": 2})
    payload = json.loads(config.read_text(encoding="utf-8"))
    payload["analysis"]["appearance_backend"] = "resnet18"
    config.write_text(json.dumps(payload), encoding="utf-8")
    extractors = []

    class FakeExtractor:
        def __init__(self, _device):
            self.calls = 0
            extractors.append(self)

        def __call__(self, _frame, _box):
            self.calls += 1
            return [1.0]

    monkeypatch.setattr(live_bridge, "ResNet18Features", FakeExtractor)
    tracker_factory = lambda _camera, _settings: (
        lambda _frame: [{"id": 1, "box": [15, 5, 55, 60], "conf": 0.8}]
    )
    out = live_bridge.run_bridge(
        config, tracker_factory=tracker_factory, output_dir=tmp_path / "out"
    )
    status = json.loads((out / "bridge_status.json").read_text(encoding="utf-8"))
    assert len(extractors) == 2
    assert extractors[0] is not extractors[1]
    assert all(extractor.calls == 2 for extractor in extractors)
    assert status["processed_frames"] == 4


def test_reconnect_reuses_only_the_affected_camera_detector_model(tmp_path, monkeypatch):
    url_a = "rtsp://127.0.0.1:8554/camera-a"
    url_b = "rtsp://127.0.0.1:8555/camera-b"
    monkeypatch.setenv("CAM_A_URL", url_a)
    monkeypatch.setenv("CAM_B_URL", url_b)
    config = tmp_path / "network.json"
    config.write_text(json.dumps({
        "version": 1,
        "sources": [
            {"name": "A", "env_var": "CAM_A_URL"},
            {"name": "B", "env_var": "CAM_B_URL"},
        ],
        "analysis": {"stride": 1, "appearance_backend": "hsv"},
        "ingestion": {
            "queue_capacity": 2, "retry_interval": 0.01,
            "max_retry_interval": 0.02, "pace_file_sources": False,
        },
    }), encoding="utf-8")
    first_a_frame_processed = threading.Event()
    open_counts = {"A": 0, "B": 0}

    class LiveCapture:
        def __init__(self, camera, reconnect=False):
            self.camera = camera
            self.reconnect = reconnect
            self.reads = 0
            self.released = False

        def isOpened(self):
            return True

        def get(self, _prop):
            return 0

        def read(self):
            if self.released:
                return False, None
            if self.camera == "A" and not self.reconnect and self.reads:
                first_a_frame_processed.wait(2)
                return False, None
            marker = 10 if self.camera == "A" and not self.reconnect else (
                20 if self.camera == "A" else 30
            )
            self.reads += 1
            return True, np.full((64, 80, 3), marker, dtype=np.uint8)

        def release(self):
            self.released = True

    real_manager = live_bridge.CameraManager

    def manager_factory(sources, **options):
        def capture_factory(uri):
            camera = "A" if uri == url_a else "B"
            open_counts[camera] += 1
            return LiveCapture(camera, reconnect=(camera == "A" and open_counts[camera] > 1))
        return real_manager(sources, capture_factory=capture_factory, **options)

    monkeypatch.setattr(live_bridge, "CameraManager", manager_factory)
    models = []

    class FakeYoloTracker:
        def __init__(self, _settings, shared_model=None):
            self.model = shared_model if shared_model is not None else object()
            models.append(self.model)

        def __call__(self, frame):
            if int(frame[0, 0, 0]) == 10:
                first_a_frame_processed.set()
            time.sleep(0.005)
            return []

        def get_performance_statistics(self):
            return {"metrics_available": True}

    monkeypatch.setattr(live_bridge, "YoloTracker", FakeYoloTracker)
    out = live_bridge.run_bridge(config, max_frames=8, output_dir=tmp_path / "out")
    status = json.loads((out / "bridge_status.json").read_text(encoding="utf-8"))
    assert status["cameras"]["A"]["stream_epoch"] >= 2
    assert status["cameras"]["B"]["stream_epoch"] == 1
    assert len(models) >= 3
    assert models[0] is models[2]
    assert models[1] is not models[0]


def test_per_camera_tracker_initialization_failure_is_reported_and_isolated(tmp_path, monkeypatch):
    config = make_config(tmp_path, ["A", "B"])
    install_finite_capture_factory(monkeypatch, {"A": 3, "B": 3})
    constructor_calls = []

    class FakeYoloTracker:
        def __init__(self, _settings, shared_model=None):
            constructor_calls.append(shared_model)
            if len(constructor_calls) == 1:
                raise RuntimeError("synthetic first camera model initialization failure")
            self.model = shared_model if shared_model is not None else object()

        def __call__(self, _frame):
            return []

        def get_performance_statistics(self):
            return {"metrics_available": True}

    monkeypatch.setattr(live_bridge, "YoloTracker", FakeYoloTracker)
    out = live_bridge.run_bridge(config, output_dir=tmp_path / "out")
    status = json.loads((out / "bridge_status.json").read_text(encoding="utf-8"))
    assert len(constructor_calls) >= 3
    assert constructor_calls[:2] == [None, None]
    assert status["cameras"]["A"]["frames"] == 3
    assert status["cameras"]["A"]["errors"] >= 1
    assert status["cameras"]["B"]["frames"] == 3
    assert status["cameras"]["B"]["errors"] == 0


def test_processing_worker_start_failure_is_camera_local(tmp_path, monkeypatch):
    config = make_config(tmp_path, ["A", "B"])
    install_finite_capture_factory(monkeypatch, {"A": 3, "B": 3})
    original_start = threading.Thread.start

    def fail_camera_a_processing(thread):
        if thread.name == "processing-A":
            raise RuntimeError("synthetic thread start failure")
        return original_start(thread)

    monkeypatch.setattr(threading.Thread, "start", fail_camera_a_processing)
    b_calls = []
    out = live_bridge.run_bridge(
        config,
        tracker_factory=lambda camera, _settings: (
            lambda _frame: b_calls.append(1) or [] if camera == "B" else []
        ),
        output_dir=tmp_path / "out",
    )
    status = json.loads((out / "bridge_status.json").read_text(encoding="utf-8"))
    assert status["cameras"]["A"]["processing_worker_status"] == "error"
    assert status["cameras"]["A"]["errors"] >= 1
    assert status["cameras"]["B"]["frames"] == 3
    assert len(b_calls) == 3
