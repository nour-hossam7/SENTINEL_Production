"""Deterministic tests for isolated capture workers and bounded queues."""
from __future__ import annotations

import threading
import time
import json
import sqlite3

import cv2
import numpy as np

from video_processing import CameraCaptureWorker, CameraManager, FramePacket
import live_bridge
from live_bridge import run_bridge


class FakeCapture:
    def __init__(self, frames, *, fps=0, read_gate=None, media_times=None):
        self.frames = list(frames)
        self.fps = fps
        self.read_gate = read_gate
        self.released = threading.Event()
        self.media_times = list(media_times or [])
        self.read_count = 0
        self.pos_msec = 0.0

    def isOpened(self):
        return True

    def get(self, prop):
        if prop == cv2.CAP_PROP_FPS:
            return self.fps
        if prop == cv2.CAP_PROP_POS_MSEC:
            return self.pos_msec
        return 0

    def set(self, *_args):
        return True

    def read(self):
        if self.read_gate is not None:
            deadline = time.monotonic() + 2
            while not self.read_gate.is_set() and not self.released.is_set() and time.monotonic() < deadline:
                self.read_gate.wait(0.005)
            if self.released.is_set():
                return False, None
        if not self.frames:
            return False, None
        frame = self.frames.pop(0)
        if self.read_count < len(self.media_times):
            self.pos_msec = self.media_times[self.read_count]
        self.read_count += 1
        return True, frame

    def release(self):
        self.released.set()


def wait_for(predicate, timeout=2.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.005)
    return predicate()


def frames(n):
    return [np.full((8, 8, 3), i, dtype=np.uint8) for i in range(n)]


def test_packet_metadata_and_drop_oldest_policy(tmp_path):
    source = tmp_path / 'finite.mp4'
    source.touch()
    worker = CameraCaptureWorker(
        'A', str(source), queue_capacity=2, overflow_policy='drop_oldest',
        capture_factory=lambda _src: FakeCapture(frames(5)),
    ).start()
    assert wait_for(lambda: worker.health()['status'] == 'finished')
    packets = [worker.get(), worker.get()]
    assert all(isinstance(packet, FramePacket) for packet in packets)
    assert [packet.frame_index for packet in packets] == [4, 5]
    assert all(packet.camera_id == 'A' and packet.stream_epoch == 1 for packet in packets)
    assert all(packet.capture_timestamp > 0 and packet.arrival_monotonic > 0 for packet in packets)
    assert worker.health()['dropped_frames'] == 3
    assert worker.health()['queue_capacity'] == 2
    assert worker.stop()


def test_media_timestamp_uses_capture_position_or_none(tmp_path):
    source = tmp_path / 'timestamped.mp4'
    source.touch()
    worker = CameraCaptureWorker(
        'A', str(source), queue_capacity=3,
        capture_factory=lambda _src: FakeCapture(frames(3), media_times=[0, 40, 80]),
    ).start()
    assert wait_for(lambda: worker.health()['status'] == 'finished')
    packets = [worker.get(), worker.get(), worker.get()]
    assert [packet.media_timestamp for packet in packets] == [0.0, 0.04, 0.08]
    assert all(packet.capture_timestamp > 0 and packet.arrival_monotonic > 0 for packet in packets)

    invalid = tmp_path / 'timestamp_unknown.mp4'
    invalid.touch()
    worker = CameraCaptureWorker(
        'B', str(invalid), queue_capacity=3,
        capture_factory=lambda _src: FakeCapture(frames(3), media_times=[0, 0, float('nan')]),
    ).start()
    assert wait_for(lambda: worker.health()['status'] == 'finished')
    packets = [worker.get(), worker.get(), worker.get()]
    assert [packet.media_timestamp for packet in packets] == [0.0, None, None]


def test_invalid_empty_local_file_is_error_and_not_reopened(tmp_path):
    source = tmp_path / 'empty.mp4'
    source.touch()
    opens = []
    worker = CameraCaptureWorker(
        'A', str(source), capture_factory=lambda path: (opens.append(path) or FakeCapture([])),
    ).start()
    assert wait_for(lambda: worker.health()['status'] == 'error')
    health = worker.health()
    assert health['failed_reads'] == 1
    assert health['failed_open_attempts'] == 0
    assert health['connection_attempts'] == 1
    assert len(opens) == 1


def test_drop_newest_policy_counts_discarded_frames(tmp_path):
    source = tmp_path / 'finite.mp4'
    source.touch()
    worker = CameraCaptureWorker(
        'A', str(source), queue_capacity=2, overflow_policy='drop_newest',
        capture_factory=lambda _src: FakeCapture(frames(5)),
    ).start()
    assert wait_for(lambda: worker.health()['status'] == 'finished')
    assert [worker.get().frame_index, worker.get().frame_index] == [1, 2]
    assert worker.health()['dropped_frames'] == 3


def test_file_source_pacing_and_open_failures_are_distinct(tmp_path):
    source = tmp_path / 'paced.mp4'
    source.touch()
    worker = CameraCaptureWorker(
        'A', str(source), queue_capacity=2, pace_file_sources=True,
        capture_factory=lambda _src: FakeCapture(frames(2), fps=20),
    ).start()
    assert wait_for(lambda: worker.health()['status'] == 'finished')
    packets = [worker.get(), worker.get()]
    assert packets[1].arrival_monotonic - packets[0].arrival_monotonic >= 0.035

    secret_url = 'rtsp://test_user:test_password@127.0.0.1:8554/stream'
    worker = CameraCaptureWorker(
        'B', secret_url, retry_interval=0.01, max_retry_interval=0.02,
        capture_factory=lambda _src: FakeCapture([], fps=0),
    ).start()
    # An opened live stream with no frame is a read failure, not an open failure.
    assert wait_for(lambda: worker.health()['failed_reads'] > 0)
    health = worker.health()
    assert health['failed_open_attempts'] == 0
    assert secret_url not in str(health)
    worker.stop()


def test_failed_open_is_not_counted_as_failed_read_and_redacts_url():
    secret_url = 'rtsp://test_user:test_password@127.0.0.1:8554/stream'

    class ClosedCapture(FakeCapture):
        def isOpened(self):
            return False

    worker = CameraCaptureWorker(
        'A', secret_url, retry_interval=0.01, max_retry_interval=0.02,
        capture_factory=lambda _src: ClosedCapture([]),
    ).start()
    assert wait_for(lambda: worker.health()['failed_open_attempts'] >= 1)
    health = worker.health()
    assert health['failed_reads'] == 0
    assert health['connection_attempts'] >= health['failed_open_attempts']
    assert health['failed_open_attempts'] >= 1
    assert secret_url not in str(health)
    worker.stop()


def test_failed_initial_open_retries_and_delivers_frame():
    attempts = 0

    class ClosedCapture(FakeCapture):
        def isOpened(self):
            return False

    def factory(_source):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return ClosedCapture([])
        return FakeCapture(frames(1))

    worker = CameraCaptureWorker(
        'A', 'rtsp://camera-a', queue_capacity=2, retry_interval=0.01,
        max_retry_interval=0.02, capture_factory=factory,
    ).start()
    try:
        assert wait_for(lambda: worker.health()['total_captured_frames'] >= 1)
        packet = worker.get()
        assert packet is not None
        assert packet.camera_id == 'A'
        assert packet.frame_index == 1
        health = worker.health()
        assert attempts >= 2
        assert health['failed_open_attempts'] >= 1
        assert health['total_captured_frames'] >= 1
    finally:
        worker.stop()


def test_camera_manager_workers_own_independent_queues_and_drop_counters():
    manager = CameraManager(
        {'A': 'rtsp://camera-a', 'B': 'rtsp://camera-b'},
        queue_capacity=1, overflow_policy='drop_newest',
    )
    worker_a = manager.workers['A']
    worker_b = manager.workers['B']
    assert worker_a.queue is not worker_b.queue

    def packet(camera_id, frame_index):
        return FramePacket(
            camera_id=camera_id,
            frame=np.zeros((2, 2, 3), dtype=np.uint8),
            frame_index=frame_index,
            capture_timestamp=float(frame_index),
            arrival_monotonic=float(frame_index),
            stream_epoch=1,
        )

    worker_a._enqueue(packet('A', 1))
    worker_a._enqueue(packet('A', 2))
    worker_b._enqueue(packet('B', 1))

    assert worker_a.health()['dropped_frames'] == 1
    assert worker_b.health()['dropped_frames'] == 0
    assert worker_a.get().frame_index == 1
    packet_b = worker_b.get()
    assert packet_b.camera_id == 'B' and packet_b.frame_index == 1


def test_timeout_and_backend_health_separates_request_acceptance_and_verification(monkeypatch):
    import video_processing.capture as capture_module

    class OpenCapture:
        def isOpened(self):
            return True

        def get(self, prop):
            if prop == cv2.CAP_PROP_READ_TIMEOUT_MSEC:
                return 5000
            return 0

        def getBackendName(self):
            return 'FFMPEG'

        def release(self):
            pass

    calls = []

    def factory(*args):
        calls.append(args)
        return OpenCapture()

    monkeypatch.setattr(capture_module.cv2, 'VideoCapture', factory)
    worker = CameraCaptureWorker('A', 'rtsp://camera-a', capture_factory=factory)
    opened = worker._open()
    health = worker.health()
    assert opened is not None
    assert len(calls[0]) == 3  # source, CAP_ANY preference, timeout parameters
    assert health['capture_backend_name'] == 'FFMPEG'
    assert health['capture_backend_introspection_available'] is True
    assert health['capture_backend_preference'] == 'CAP_ANY'
    assert health['timeout_parameters_requested'] is True
    assert health['timeout_constructor_accepted'] is True
    assert health['read_timeout_supported'] is True  # legacy property readback only
    assert health['timeout_backend_support_documented'] is True
    assert health['timeout_behavior_verified'] is False
    assert health['timeout_guarantee'] == 'unverified_cap_any'
    opened.release()


def test_rejected_timeout_constructor_is_reported_without_claiming_verification(monkeypatch):
    import video_processing.capture as capture_module

    class OpenCapture:
        def isOpened(self):
            return True

        def get(self, _prop):
            return 0

        def getBackendName(self):
            return 'MSMF'

        def release(self):
            pass

    calls = []

    def factory(*args):
        calls.append(args)
        if len(args) == 3:
            raise TypeError('timeout parameters rejected')
        return OpenCapture()

    monkeypatch.setattr(capture_module.cv2, 'VideoCapture', factory)
    worker = CameraCaptureWorker('A', 'rtsp://camera-a', capture_factory=factory)
    opened = worker._open()
    health = worker.health()
    assert opened is not None
    assert len(calls) == 2
    assert health['timeout_parameters_requested'] is True
    assert health['timeout_constructor_accepted'] is False
    assert health['timeout_behavior_verified'] is False
    assert health['timeout_backend_support_documented'] is False
    assert health['timeout_guarantee'] == 'backend_not_documented_for_timeouts'
    assert health['last_error'] is None
    opened.release()


def test_backend_introspection_failure_is_safe_and_does_not_expose_exception():
    class BrokenIntrospectionCapture(FakeCapture):
        def getBackendName(self):
            raise RuntimeError('rtsp://secret-user:secret-password/backend failure')

    capture = BrokenIntrospectionCapture([])
    worker = CameraCaptureWorker('A', 'rtsp://camera-a', capture_factory=lambda _source: capture)
    opened = worker._open()
    health = worker.health()
    assert opened is capture
    assert health['capture_backend_name'] is None
    assert health['capture_backend_introspection_available'] is False
    assert 'secret-user' not in str(health) and 'secret-password' not in str(health)
    assert worker._safe_backend_name(FakeCapture([])) is None
    opened.release()


def test_backend_exception_text_is_not_exposed_in_health():
    secret_url = 'rtsp://test_user:test_password@127.0.0.1:8554/stream'

    def fail_open(_source):
        raise RuntimeError(f'backend rejected {secret_url}')

    worker = CameraCaptureWorker(
        'A', secret_url, retry_interval=0.01, max_retry_interval=0.02,
        capture_factory=fail_open,
    ).start()
    try:
        assert wait_for(lambda: worker.health()['failed_open_attempts'] > 0)
        health = worker.health()
        assert health['last_error'] == 'open failed: RuntimeError'
        assert secret_url not in json.dumps(health)
    finally:
        worker.stop()


def test_stop_unblocks_simulated_blocked_read_within_timeout():
    gate = threading.Event()
    worker = CameraCaptureWorker(
        'A', 'rtsp://camera-a', capture_factory=lambda _src: FakeCapture([], read_gate=gate),
    ).start()
    assert wait_for(lambda: worker.health()['connection_attempts'] > 0)
    assert worker.stop(timeout=0.05)
    assert worker.health()['status'] == 'stopped'


def test_health_reports_active_and_completed_outage_without_negative_metrics():
    gate = threading.Event()

    class StallAfterFirst(FakeCapture):
        def read(self):
            if self.read_count == 1:
                while not gate.is_set() and not self.released.is_set():
                    gate.wait(0.005)
                return False, None
            self.read_count += 1
            return True, np.zeros((8, 8, 3), dtype=np.uint8)

    worker = CameraCaptureWorker(
        'A', 'rtsp://camera-a', offline_timeout=0.03,
        capture_factory=lambda _src: StallAfterFirst(frames(2)),
    ).start()
    try:
        assert wait_for(lambda: worker.health()['total_captured_frames'] == 1)
        assert wait_for(lambda: worker.health()['status'] == 'offline')
        active = worker.health()
        assert active['capture_fps'] is None
        assert active['queue_utilization'] <= 1
        assert active['frame_age_seconds'] >= 0
        assert active['uptime_seconds'] >= 0
        assert any(gap.get('active') for gap in active['coverage_gaps'])
    finally:
        assert worker.stop(timeout=0.05)
    completed = worker.health()
    assert any(gap.get('end_timestamp') is not None for gap in completed['coverage_gaps'])
    assert completed['failed_reads'] == 0  # stopping a blocked read is not a stream failure


def test_completed_capture_gap_history_is_bounded():
    worker = CameraCaptureWorker('A', 'unused-source')
    for index in range(205):
        worker._gap_started_wall = float(index)
        worker._gap_started_mono = time.monotonic()
        worker._end_gap()

    gaps = worker.health()['coverage_gaps']
    assert len(gaps) == 200
    assert gaps[0]['start_timestamp'] == 5.0


def test_bridge_coverage_gap_history_is_bounded():
    from live_bridge import _append_coverage_gap

    gaps = []
    for index in range(205):
        _append_coverage_gap(gaps, {'index': index})

    assert len(gaps) == 200
    assert gaps[0]['index'] == 5


def test_slow_camera_does_not_block_other_camera_or_file_eof(tmp_path):
    file_b = tmp_path / 'B.mp4'
    file_b.touch()
    gate_a = threading.Event()
    captures = {}

    def factory(source):
        if source == 'rtsp://camera-a':
            captures['A'] = FakeCapture([], read_gate=gate_a)
            return captures['A']
        captures['B'] = FakeCapture(frames(3))
        return captures['B']

    manager = CameraManager(
        {'A': 'rtsp://camera-a', 'B': str(file_b)},
        queue_capacity=2, retry_interval=0.02, max_retry_interval=0.05,
        capture_factory=factory,
    ).start()
    try:
        assert wait_for(lambda: manager.health()['B']['status'] == 'finished')
        assert manager.health()['B']['total_captured_frames'] == 3
        assert manager.health()['A']['status'] in {'connecting', 'online', 'offline', 'reconnecting'}
    finally:
        gate_a.set()
        manager.stop()


def test_reconnect_increments_epoch_without_sharing_camera_state():
    opened = {'A': 0, 'B': 0}

    def factory(source):
        opened[source] += 1
        # Both fake live sources disconnect after one frame and are reopened.
        return FakeCapture([np.full((8, 8, 3), opened[source], dtype=np.uint8)])

    a = CameraCaptureWorker('A', 'A', retry_interval=0.01, max_retry_interval=0.02,
                            capture_factory=factory).start()
    b = CameraCaptureWorker('B', 'B', retry_interval=0.01, max_retry_interval=0.02,
                            capture_factory=factory).start()
    try:
        assert wait_for(lambda: a.health()['stream_epoch'] >= 2 and b.health()['stream_epoch'] >= 2)
        assert a.health()['successful_reconnections'] >= 1
        assert b.health()['successful_reconnections'] >= 1
    finally:
        a.stop()
        b.stop()
    outage_gaps = [gap for gap in a.health()['coverage_gaps'] if gap['type'] == 'capture_outage']
    assert outage_gaps
    assert all(gap['end_timestamp'] >= gap['start_timestamp'] for gap in outage_gaps)
    assert all(gap['duration_seconds'] >= 0 for gap in outage_gaps)


def test_reconnect_clears_old_epoch_packets_and_records_outage():
    opens = 0

    def factory(_source):
        nonlocal opens
        opens += 1
        return FakeCapture([np.full((8, 8, 3), opens, dtype=np.uint8)])

    worker = CameraCaptureWorker(
        'A', 'rtsp://camera-a', queue_capacity=8,
        retry_interval=0.01, max_retry_interval=0.02,
        capture_factory=factory,
    ).start()
    try:
        assert wait_for(lambda: worker.health()['stream_epoch'] >= 3 and worker.health()['total_captured_frames'] >= 3)
        assert wait_for(lambda: bool(worker.health()['coverage_gaps']))
        epoch = worker.health()['stream_epoch']
        worker.stop()
        packets = []
        while (packet := worker.get()) is not None:
            packets.append(packet)
        assert packets
        assert all(packet.stream_epoch == epoch for packet in packets)
        assert worker.health()['dropped_frames'] >= 2
    finally:
        worker.stop()


def test_bridge_health_contract_and_camera_local_inference_failure(tmp_path):
    video_dir = tmp_path / 'videos'
    video_dir.mkdir()
    for name in ('A', 'B'):
        path = video_dir / f'{name}.mp4'
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), 15, (80, 64))
        assert writer.isOpened()
        for _ in range(8):
            frame = np.zeros((64, 80, 3), dtype=np.uint8)
            cv2.rectangle(frame, (15, 5), (55, 60), (20, 150, 210), -1)
            writer.write(frame)
        writer.release()
    config = tmp_path / 'live.json'
    config.write_text(json.dumps({
        'version': 1,
        'sources': [{'name': name, 'path': f'videos/{name}.mp4'} for name in ('A', 'B')],
        'analysis': {'stride': 1, 'min_track_samples': 1},
        'ingestion': {'queue_capacity': 4, 'pace_file_sources': True},
        'report_every_frames': 2,
    }), encoding='utf-8')

    tracker_instances = {}

    class RecoveringTracker:
        def __init__(self):
            self.calls = 0
            self.empty_advances = 0
            self.last_failure_stage = None

        def __call__(self, _frame):
            self.calls += 1
            if self.calls == 1:
                self.last_failure_stage = 'inference'
                raise RuntimeError('synthetic failure from rtsp://test_user:test_password@127.0.0.1:8554/stream')
            self.last_failure_stage = None
            return []

        def recover_after_inference_failure(self, _frame):
            self.empty_advances += 1

    def tracker_factory(camera_id, _settings):
        if camera_id == 'A':
            tracker_instances[camera_id] = RecoveringTracker()
            return tracker_instances[camera_id]
        tracker_instances[camera_id] = lambda _frame: [{'id': 1, 'box': [15, 5, 55, 60], 'conf': 0.8}]
        return tracker_instances[camera_id]

    out = run_bridge(config, max_frames=6, tracker_factory=tracker_factory, output_dir=tmp_path / 'out')
    status = json.loads((out / 'bridge_status.json').read_text(encoding='utf-8'))
    status_text = json.dumps(status)
    assert status['processed_frames'] == 6
    assert {'status', 'frames', 'errors', 'last_seen', 'epoch'} <= set(status['cameras']['A'])
    assert status['cameras']['A']['errors'] > 0
    assert status['cameras']['B']['total_processed_frames'] > 0
    assert tracker_instances['A'].empty_advances == 1
    assert tracker_instances['A'].calls > 1
    assert 'queue_capacity' in status['cameras']['B']
    assert 'processing_latency_seconds' in status['cameras']['B']
    assert status['global_ids_provisional'] is True
    assert 'test_user' not in status_text and 'test_password' not in status_text
    with sqlite3.connect(out / 'events.sqlite3') as connection:
        columns = [row[1] for row in connection.execute('PRAGMA table_info(event_log)')]
    assert columns == ['key', 'event_type', 'timestamp', 'camera', 'details_json']


def test_run_bridge_reconnect_resets_only_failed_camera_tracker(tmp_path, monkeypatch):
    video_dir = tmp_path / 'sources'
    video_dir.mkdir()
    (video_dir / 'a.marker').touch()
    (video_dir / 'b.marker').touch()
    a_url = 'rtsp://test_user:test_password@127.0.0.1:8554/stream-a'
    b_url = 'rtsp://127.0.0.1:8555/stream-b'
    monkeypatch.setenv('CAM_A_URL', a_url)
    monkeypatch.setenv('CAM_B_URL', b_url)
    disconnect_a = threading.Event()
    open_counts = {'A': 0, 'B': 0}

    class NetworkCapture:
        def __init__(self, camera, first_a=False):
            self.camera = camera
            self.first_a = first_a
            self.reads = 0
            self.released = threading.Event()

        def isOpened(self):
            return True

        def get(self, prop):
            if prop == cv2.CAP_PROP_FPS:
                return 25
            if prop == cv2.CAP_PROP_POS_MSEC:
                return self.reads * 40
            return 0

        def set(self, *_args):
            return False

        def read(self):
            if self.released.is_set():
                return False, None
            if self.first_a and self.reads >= 1:
                disconnect_a.wait(2)
                return False, None
            if self.first_a and self.reads >= 1:
                return False, None
            self.reads += 1
            return True, np.zeros((64, 80, 3), dtype=np.uint8)

        def release(self):
            self.released.set()

    def capture_factory(uri):
        if uri == a_url:
            open_counts['A'] += 1
            return NetworkCapture('A', first_a=open_counts['A'] == 1)
        open_counts['B'] += 1
        return NetworkCapture('B')

    real_manager = live_bridge.CameraManager
    monkeypatch.setattr(
        live_bridge, 'CameraManager',
        lambda sources, **options: real_manager(sources, capture_factory=capture_factory, **options),
    )
    config = tmp_path / 'bridge.json'
    config.write_text(json.dumps({
        'version': 1,
        'sources': [
            {'name': 'A', 'env_var': 'CAM_A_URL'},
            {'name': 'B', 'env_var': 'CAM_B_URL'},
        ],
        'analysis': {'stride': 1, 'min_track_samples': 1},
        'ingestion': {'queue_capacity': 2, 'retry_interval': 0.01, 'max_retry_interval': 0.02},
        'report_every_frames': 2,
    }), encoding='utf-8')
    tracker_instances = {'A': 0, 'B': 0}

    def tracker_factory(camera_id, _settings):
        tracker_instances[camera_id] += 1
        if camera_id == 'A' and tracker_instances[camera_id] == 1:
            return lambda _frame: disconnect_a.set() or []
        return lambda _frame: []

    out = run_bridge(config, max_frames=16, tracker_factory=tracker_factory, output_dir=tmp_path / 'bridge-out')
    status = json.loads((out / 'bridge_status.json').read_text(encoding='utf-8'))
    assert status['processed_frames'] == 16
    assert status['cameras']['B']['total_processed_frames'] > 0
    assert status['cameras']['A']['stream_epoch'] >= 2
    assert status['cameras']['A']['successful_reconnections'] >= 1
    assert status['cameras']['A']['reconnection_attempts'] >= 1
    assert status['cameras']['A']['failed_reads'] >= 1
    assert status['cameras']['A']['failed_open_attempts'] == 0
    assert tracker_instances['A'] >= 2
    assert tracker_instances['B'] == 1
    assert status['cameras']['B']['stream_epoch'] == 1
    assert status['cameras']['B']['reconnection_attempts'] == 0
    assert any(gap['camera_id'] == 'A' and gap['type'] == 'capture_outage'
               for gap in status['coverage_gaps'])
    assert status['capture_workers_stopped']['A'] is True
    assert status['capture_workers_stopped']['B'] is True
    serialized = json.dumps(status)
    assert 'test_user' not in serialized and 'test_password' not in serialized and a_url not in serialized
    assert 'test_password' not in (out / 'events.sqlite3').read_bytes().decode('latin1')


def test_bridge_max_frames_zero_drains_local_files_and_preserves_final_status(tmp_path):
    video = tmp_path / 'short.mp4'
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*'mp4v'), 15, (80, 64))
    assert writer.isOpened()
    for _ in range(4):
        writer.write(np.zeros((64, 80, 3), dtype=np.uint8))
    writer.release()
    config = tmp_path / 'finite.json'
    config.write_text(json.dumps({
        'version': 1,
        'sources': [{'name': 'A', 'path': 'short.mp4'}],
        'analysis': {'stride': 1},
        'ingestion': {'queue_capacity': 4, 'pace_file_sources': True},
    }), encoding='utf-8')
    out = run_bridge(config, max_frames=0, tracker_factory=lambda *_: lambda _f: [], output_dir=tmp_path / 'finite-out')
    status = json.loads((out / 'bridge_status.json').read_text(encoding='utf-8'))
    camera = status['cameras']['A']
    assert status['processed_frames'] == 4
    assert camera['status'] == 'finished'
    assert camera['frames'] == camera['total_captured_frames'] == camera['total_processed_frames'] == 4
    assert camera['failed_reads'] == camera['failed_open_attempts'] == 0
    assert camera['reconnection_attempts'] == camera['successful_reconnections'] == 0
    assert status['capture_workers_stopped'] == {'A': True}
    assert not (out / 'bridge_status.tmp').exists()


def test_bridge_exports_exact_queue_frame_gap_and_bounded_health(tmp_path, monkeypatch):
    url = 'rtsp://127.0.0.1:8554/fast'
    monkeypatch.setenv('FAST_CAMERA_URL', url)

    class FastCapture:
        def __init__(self):
            self.index = 0
            self.released = threading.Event()

        def isOpened(self):
            return True

        def get(self, prop):
            if prop == cv2.CAP_PROP_FPS:
                return 25
            if prop == cv2.CAP_PROP_POS_MSEC:
                return self.index * 40
            return 0

        def set(self, *_args):
            return False

        def read(self):
            if self.released.is_set():
                return False, None
            self.index += 1
            return True, np.zeros((64, 80, 3), dtype=np.uint8)

        def release(self):
            self.released.set()

    real_manager = live_bridge.CameraManager
    monkeypatch.setattr(
        live_bridge, 'CameraManager',
        lambda sources, **options: real_manager(sources, capture_factory=lambda _url: FastCapture(), **options),
    )
    config = tmp_path / 'overflow.json'
    config.write_text(json.dumps({
        'version': 1,
        'sources': [{'name': 'A', 'env_var': 'FAST_CAMERA_URL'}],
        'analysis': {'stride': 1},
        'ingestion': {'queue_capacity': 1, 'overflow_policy': 'drop_oldest'},
    }), encoding='utf-8')

    def slow_tracker(_camera, _settings):
        def process(_frame):
            time.sleep(0.01)
            return []
        return process

    out = run_bridge(config, max_frames=4, tracker_factory=slow_tracker, output_dir=tmp_path / 'overflow-out')
    status = json.loads((out / 'bridge_status.json').read_text(encoding='utf-8'))
    camera = status['cameras']['A']
    gaps = [gap for gap in status['coverage_gaps'] if gap['type'] == 'frame_index_gap']
    assert camera['dropped_frames'] > 0
    assert camera['queue_capacity'] == 1 and camera['queue_utilization'] <= 1.0
    assert gaps
    assert all(gap['current_frame_index'] - gap['previous_frame_index'] - 1 == gap['missing_frames'] for gap in gaps)
