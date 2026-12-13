"""Independent, bounded, per-camera OpenCV capture workers.

Workers own their VideoCapture and queue. They never run detection or tracking.
The default ``drop_oldest`` queue policy favors recent frames for live monitoring;
every discarded frame is counted and frame-index gaps remain observable.
"""
from __future__ import annotations

from dataclasses import dataclass
import os
import math
import queue
import re
import threading
import time
from typing import Callable, Optional

import cv2

MAX_COVERAGE_GAPS = 200


@dataclass(frozen=True)
class FramePacket:
    camera_id: str
    frame: object
    frame_index: int
    capture_timestamp: float
    arrival_monotonic: float
    stream_epoch: int
    media_timestamp: Optional[float] = None


class CameraCaptureWorker:
    """Capture one source on a daemon thread and publish into a bounded queue."""

    def __init__(
        self,
        camera_id: str,
        source: str,
        *,
        queue_capacity: int = 4,
        overflow_policy: str = "drop_oldest",
        retry_interval: float = 1.0,
        max_retry_interval: float = 15.0,
        offline_timeout: float = 10.0,
        pace_file_sources: bool = True,
        capture_factory: Callable = cv2.VideoCapture,
        read_timeout_ms: int = 5000,
    ):
        if isinstance(queue_capacity, bool) or not isinstance(queue_capacity, int) or queue_capacity < 1:
            raise ValueError("queue_capacity must be at least 1")
        if overflow_policy not in {"drop_oldest", "drop_newest"}:
            raise ValueError("overflow_policy must be drop_oldest or drop_newest")
        retry_interval = float(retry_interval)
        max_retry_interval = float(max_retry_interval)
        offline_timeout = float(offline_timeout)
        if (not math.isfinite(retry_interval) or not math.isfinite(max_retry_interval)
                or retry_interval <= 0 or max_retry_interval < retry_interval):
            raise ValueError("retry intervals must be positive and max >= initial")
        if (not math.isfinite(offline_timeout) or offline_timeout <= 0
                or isinstance(read_timeout_ms, bool) or not isinstance(read_timeout_ms, int)
                or read_timeout_ms < 0):
            raise ValueError("offline_timeout must be positive and read_timeout_ms nonnegative")

        self.camera_id = camera_id
        self.source = str(source)
        self.queue: queue.Queue[FramePacket] = queue.Queue(maxsize=queue_capacity)
        self.queue_capacity = queue_capacity
        self.overflow_policy = overflow_policy
        self.retry_interval = retry_interval
        self.max_retry_interval = max_retry_interval
        self.offline_timeout = offline_timeout
        self.pace_file_sources = pace_file_sources
        self.capture_factory = capture_factory
        self.read_timeout_ms = read_timeout_ms
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self._capture = None
        self._last_frame_at: Optional[float] = None
        self._last_frame_wall: Optional[float] = None
        self._last_media_timestamp: Optional[float] = None
        self._online_since: Optional[float] = None
        self._online_total = 0.0
        self._gap_started_wall: Optional[float] = None
        self._gap_started_mono: Optional[float] = None
        self._gaps: list[dict] = []
        self._last_error: Optional[str] = None
        self._status = "stopped"
        self._epoch = 0
        self._frame_index = 0
        self._captured = 0
        self._dropped = 0
        self._failed_reads = 0
        self._failed_open_attempts = 0
        self._connection_attempts = 0
        self._reconnect_attempts = 0
        self._successful_reconnections = 0
        self._capture_times: list[float] = []
        self._file_source = os.path.isfile(self.source)
        self._finished = False
        self._started_at: Optional[float] = None
        self._read_timeout_supported = False
        self._capture_backend_name: Optional[str] = None
        self._timeout_parameters_requested = False
        self._timeout_constructor_accepted: Optional[bool] = None
        self._timeout_behavior_verified = False
        self._timeout_backend_support_documented: Optional[bool] = None
        self._pending_reconnection = False

    def start(self) -> "CameraCaptureWorker":
        with self._lock:
            if self._thread and self._thread.is_alive():
                return self
            self._stop.clear()
            self._status = "connecting"
            self._started_at = time.monotonic()
            self._thread = threading.Thread(
                target=self._run, name=f"capture-{self.camera_id}", daemon=True
            )
            self._thread.start()
        return self

    def _open(self):
        prop = getattr(cv2, "CAP_PROP_READ_TIMEOUT_MSEC", None)
        open_timeout = getattr(cv2, "CAP_PROP_OPEN_TIMEOUT_MSEC", None)
        cap = None
        if self.capture_factory is cv2.VideoCapture and self.read_timeout_ms and prop is not None:
            params = []
            if open_timeout is not None:
                params.extend((open_timeout, self.read_timeout_ms))
            params.extend((prop, self.read_timeout_ms))
            with self._lock:
                self._timeout_parameters_requested = bool(params)
                self._timeout_constructor_accepted = None
                self._read_timeout_supported = False
            try:
                cap = self.capture_factory(self.source, cv2.CAP_ANY, params)
                if cap is not None and cap.isOpened():
                    with self._lock:
                        # This records that the parameterized constructor returned an
                        # opened capture. It does not prove that the backend enforced
                        # either timeout.
                        self._timeout_constructor_accepted = True
                    try:
                        property_value = cap.get(prop)
                    except Exception:
                        property_value = 0
                    with self._lock:
                        # Legacy compatibility field: property readback only.
                        self._read_timeout_supported = property_value > 0
                elif cap is not None:
                    cap.release()
                    cap = None
            except (TypeError, cv2.error):
                with self._lock:
                    self._timeout_constructor_accepted = False
                cap = None
        if cap is None:
            cap = self.capture_factory(self.source)
        if cap is None or not cap.isOpened():
            if cap is not None:
                cap.release()
            return None
        backend_name = self._safe_backend_name(cap)
        with self._lock:
            self._capture_backend_name = backend_name
            self._timeout_backend_support_documented = (
                backend_name.upper() in {"FFMPEG", "GSTREAMER"}
                if backend_name is not None else None
            )
        return cap

    @staticmethod
    def _safe_backend_name(capture) -> Optional[str]:
        """Read a backend label without exposing arbitrary backend text."""
        try:
            getter = getattr(capture, "getBackendName", None)
            name = getter() if callable(getter) else None
        except Exception:
            return None
        if not isinstance(name, str):
            return None
        name = name.strip()
        if not name or len(name) > 32 or re.fullmatch(r"[A-Za-z][A-Za-z0-9_/-]*", name) is None:
            return None
        return name

    def _set_status(self, status: str):
        with self._lock:
            self._status = status

    def _begin_gap(self):
        with self._lock:
            if self._gap_started_mono is None:
                self._gap_started_mono = time.monotonic()
                self._gap_started_wall = time.time()

    def _end_gap(self):
        with self._lock:
            if self._gap_started_mono is not None:
                ended_mono = time.monotonic()
                self._gaps.append({
                    "camera_id": self.camera_id,
                    "type": "capture_outage",
                    "start_timestamp": self._gap_started_wall,
                    "end_timestamp": time.time(),
                    "duration_seconds": round(ended_mono - self._gap_started_mono, 3),
                    "stream_epoch": self._epoch,
                })
                if len(self._gaps) > MAX_COVERAGE_GAPS:
                    del self._gaps[:-MAX_COVERAGE_GAPS]
                self._gap_started_mono = None
                self._gap_started_wall = None

    def _enqueue(self, packet: FramePacket):
        try:
            self.queue.put_nowait(packet)
            return
        except queue.Full:
            pass
        with self._lock:
            self._dropped += 1
        if self.overflow_policy == "drop_newest":
            return
        try:
            self.queue.get_nowait()
        except queue.Empty:
            pass
        try:
            self.queue.put_nowait(packet)
        except queue.Full:
            # A concurrent consumer can only free capacity; this protects against
            # unusual queue implementations without ever blocking capture.
            with self._lock:
                self._dropped += 1

    def _discard_queued_epoch(self):
        discarded = 0
        while True:
            try:
                self.queue.get_nowait()
                discarded += 1
            except queue.Empty:
                break
        if discarded:
            with self._lock:
                self._dropped += discarded

    def _run(self):
        retry_delay = self.retry_interval
        try:
            while not self._stop.is_set():
                if self._capture is None:
                    self._set_status("reconnecting" if self._epoch else "connecting")
                    with self._lock:
                        self._connection_attempts += 1
                        if self._epoch:
                            self._reconnect_attempts += 1
                    try:
                        cap = self._open()
                    except Exception as exc:
                        cap = None
                        with self._lock:
                            # Exception text from a backend may echo a credentialed URL.
                            self._last_error = f"open failed: {type(exc).__name__}"
                    if cap is None:
                        with self._lock:
                            self._failed_open_attempts += 1
                            self._last_error = self._last_error or "could not open camera source"
                            if self._file_source:
                                self._finished = True
                                self._status = "error"
                                self._last_error = self._last_error or "could not open local video file"
                            else:
                                self._status = "offline"
                        if self._file_source:
                            break
                        self._begin_gap()
                        self._stop.wait(retry_delay)
                        retry_delay = min(self.max_retry_interval, retry_delay * 2)
                        continue
                    self._capture = cap
                    if self._epoch:
                        # No frame from an older stream generation may leak
                        # across a reconnect boundary.
                        self._discard_queued_epoch()
                    self._pending_reconnection = self._epoch > 0
                    self._epoch += 1
                    self._frame_index = 0
                    self._last_media_timestamp = None
                    self._capture_times.clear()
                    self._online_since = time.monotonic()
                    self._set_status("reconnecting" if self._pending_reconnection else "connecting")
                    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
                    frame_interval = 1.0 / fps if fps > 0 else 0.0
                read_started = time.monotonic()
                try:
                    ok, frame = self._capture.read()
                except Exception as exc:
                    ok, frame = False, None
                    with self._lock:
                        self._last_error = f"read failed: {type(exc).__name__}"
                if not ok or frame is None:
                    if self._stop.is_set():
                        break
                    cap = self._capture
                    self._capture = None
                    if cap is not None:
                        try:
                            cap.release()
                        except Exception:
                            pass
                    if self._file_source:
                        self._finished = True
                        if self._captured == 0:
                            with self._lock:
                                self._failed_reads += 1
                                self._last_error = "local video opened but produced no frames"
                            self._set_status("error")
                        else:
                            self._set_status("finished")
                        break
                    if self._online_since is not None:
                        with self._lock:
                            self._online_total += time.monotonic() - self._online_since
                        self._online_since = None
                    with self._lock:
                        self._failed_reads += 1
                        self._last_error = self._last_error or "capture read returned no frame"
                    self._begin_gap()
                    self._set_status("offline")
                    self._stop.wait(retry_delay)
                    retry_delay = min(self.max_retry_interval, retry_delay * 2)
                    continue
                now_mono = time.monotonic()
                self._frame_index += 1
                try:
                    pos_msec = float(self._capture.get(cv2.CAP_PROP_POS_MSEC))
                except (AttributeError, TypeError, ValueError, cv2.error):
                    pos_msec = float('nan')
                media_timestamp = pos_msec / 1000.0 if math.isfinite(pos_msec) and pos_msec >= 0 else None
                if media_timestamp is not None and self._frame_index > 1:
                    if media_timestamp <= 0 or (self._last_media_timestamp is not None and media_timestamp < self._last_media_timestamp):
                        media_timestamp = None
                packet = FramePacket(
                    camera_id=self.camera_id,
                    frame=frame,
                    frame_index=self._frame_index,
                    capture_timestamp=time.time(),
                    arrival_monotonic=now_mono,
                    stream_epoch=self._epoch,
                    media_timestamp=media_timestamp,
                )
                with self._lock:
                    self._captured += 1
                    self._last_frame_at = now_mono
                    self._last_frame_wall = packet.capture_timestamp
                    if media_timestamp is not None:
                        self._last_media_timestamp = media_timestamp
                    self._last_error = None
                    self._capture_times.append(now_mono)
                    self._capture_times = self._capture_times[-30:]
                self._end_gap()
                retry_delay = self.retry_interval
                if self._pending_reconnection:
                    with self._lock:
                        self._successful_reconnections += 1
                    self._pending_reconnection = False
                self._set_status("online")
                self._enqueue(packet)
                if self._file_source and self.pace_file_sources and frame_interval > 0:
                    remaining = frame_interval - (time.monotonic() - read_started)
                    if remaining > 0:
                        self._stop.wait(remaining)
        finally:
            cap = self._capture
            self._capture = None
            if cap is not None:
                try:
                    cap.release()
                except Exception:
                    pass
            self._end_gap()
            if not self._finished:
                self._set_status("stopped")
            if self._online_since is not None:
                self._online_total += time.monotonic() - self._online_since
                self._online_since = None

    def get(self) -> Optional[FramePacket]:
        try:
            return self.queue.get_nowait()
        except queue.Empty:
            return None

    def empty(self) -> bool:
        return self.queue.empty()

    def stop(self, timeout: float = 2.0) -> bool:
        self._stop.set()
        thread = self._thread
        if thread:
            thread.join(max(0.0, timeout))
            if thread.is_alive() and self._capture is not None:
                # Best effort unblock for backends that ignore read timeout.
                # Most OpenCV backends tolerate release while read is blocked.
                try:
                    self._capture.release()
                except Exception:
                    pass
                thread.join(max(0.0, timeout))
            return not thread.is_alive()
        return True

    def health(self) -> dict:
        now_mono = time.monotonic()
        with self._lock:
            online_total = self._online_total
            if self._online_since is not None:
                online_total += now_mono - self._online_since
            times = self._capture_times
            capture_fps = None
            if len(times) >= 2 and times[-1] > times[0]:
                capture_fps = round((len(times) - 1) / (times[-1] - times[0]), 3)
            last_frame = self._last_frame_at
            status = self._status
            if status == "online" and last_frame is not None and now_mono - last_frame > self.offline_timeout:
                status = "offline"
                if self._gap_started_mono is None:
                    self._gap_started_mono = last_frame + self.offline_timeout
                    self._gap_started_wall = (self._last_frame_wall or time.time()) + self.offline_timeout
                self._last_error = self._last_error or "no frame arrived before offline timeout"
            gaps = list(self._gaps)
            if self._gap_started_mono is not None:
                gaps.append({
                    'camera_id': self.camera_id,
                    'type': 'capture_outage',
                    'start_timestamp': self._gap_started_wall,
                    'end_timestamp': None,
                    'duration_seconds': round(max(0.0, now_mono - self._gap_started_mono), 3),
                    'stream_epoch': self._epoch,
                    'active': True,
                })
            return {
                "camera_id": self.camera_id,
                "status": status,
                "last_successful_frame_timestamp": self._last_frame_wall,
                "last_frame_arrival_monotonic": last_frame,
                "stream_epoch": self._epoch,
                "total_captured_frames": self._captured,
                "total_processed_frames": 0,
                "dropped_frames": self._dropped,
                "failed_reads": self._failed_reads,
                "failed_open_attempts": self._failed_open_attempts,
                "connection_attempts": self._connection_attempts,
                "reconnection_attempts": self._reconnect_attempts,
                "successful_reconnections": self._successful_reconnections,
                "capture_fps": capture_fps,
                "processing_fps": None,
                "queue_size": self.queue.qsize(),
                "queue_capacity": self.queue_capacity,
                "queue_utilization": round(min(1.0, max(0.0, self.queue.qsize() / self.queue_capacity)), 3),
                "processing_latency_seconds": None,
                "frame_age_seconds": round(max(0.0, now_mono - last_frame), 3) if last_frame is not None else None,
                "uptime_seconds": round(max(0.0, online_total), 3),
                "last_error": self._last_error,
                "read_timeout_supported": self._read_timeout_supported,
                "capture_backend_name": self._capture_backend_name,
                "capture_backend_introspection_available": self._capture_backend_name is not None,
                "capture_backend_preference": "CAP_ANY",
                "timeout_parameters_requested": self._timeout_parameters_requested,
                "timeout_constructor_accepted": self._timeout_constructor_accepted,
                "timeout_behavior_verified": self._timeout_behavior_verified,
                "timeout_backend_support_documented": self._timeout_backend_support_documented,
                "timeout_guarantee": (
                    "not_requested" if not self._timeout_parameters_requested else
                    "unknown_backend_unverified" if self._capture_backend_name is None else
                    "backend_not_documented_for_timeouts"
                    if self._timeout_backend_support_documented is False else
                    "unverified_cap_any"
                ),
                "coverage_gaps": gaps,
                "is_file_source": self._file_source,
            }


class CameraManager:
    """Own one isolated capture worker and queue per configured camera."""

    def __init__(self, sources: dict[str, str], **worker_options):
        self.workers = {
            name: CameraCaptureWorker(name, source, **worker_options)
            for name, source in sources.items()
        }

    def start(self):
        for worker in self.workers.values():
            worker.start()
        return self

    def get_frame(self, camera_id: str) -> Optional[FramePacket]:
        return self.workers[camera_id].get()

    def health(self) -> dict[str, dict]:
        return {name: worker.health() for name, worker in self.workers.items()}

    def all_finished_and_empty(self) -> bool:
        return all(worker.health()["status"] in {"finished", "stopped", "error"} and worker.empty()
                   for worker in self.workers.values())

    def stop(self, timeout: float = 2.0) -> dict[str, bool]:
        return {name: worker.stop(timeout) for name, worker in self.workers.items()}
