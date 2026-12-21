"""Independent, bounded, per-camera OpenCV capture workers.

Workers own their VideoCapture and queue. They never run detection or tracking.
The default ``drop_oldest`` queue policy favors recent frames for live monitoring;
every discarded frame is counted and frame-index gaps remain observable.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import os
import math
import queue
import re
import threading
import time
from typing import Callable, Optional

import cv2

MAX_COVERAGE_GAPS = 200
DEFAULT_HEALTH_TTL_SECONDS = 5.0
DEFAULT_MAX_TIMESTAMP_JUMP_SEC = 5.0
VALID_CLOCK_ALIGNMENT_METHODS = frozenset({
    "host_wall_clock_unverified",
    "ntp",
    "ptp",
    "configured_offset",
    "source_pts",
})


def _utc_iso(unix_timestamp: Optional[float]) -> Optional[str]:
    if unix_timestamp is None:
        return None
    try:
        value = float(unix_timestamp)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(value):
        return None
    return datetime.fromtimestamp(value, tz=timezone.utc).isoformat()


def assess_health_freshness(
    status_payload: Optional[dict],
    *,
    now_unix: Optional[float] = None,
    default_ttl_seconds: float = DEFAULT_HEALTH_TTL_SECONDS,
) -> dict:
    """Determine whether a persisted bridge health snapshot is fresh or stale."""
    now = time.time() if now_unix is None else float(now_unix)
    ttl = float(default_ttl_seconds)
    if isinstance(status_payload, dict) and status_payload.get("health_ttl_seconds") is not None:
        try:
            candidate = float(status_payload["health_ttl_seconds"])
            if math.isfinite(candidate) and candidate > 0:
                ttl = candidate
        except (TypeError, ValueError):
            pass
    if not isinstance(status_payload, dict):
        return {
            "stale": True,
            "status": "unknown",
            "age_seconds": None,
            "ttl_seconds": ttl,
            "updated_unix": None,
            "updated_at": None,
        }
    updated_raw = status_payload.get("updated_unix")
    try:
        updated_unix = float(updated_raw) if updated_raw is not None else None
    except (TypeError, ValueError):
        updated_unix = None
    if updated_unix is None or not math.isfinite(updated_unix):
        return {
            "stale": True,
            "status": "unknown",
            "age_seconds": None,
            "ttl_seconds": ttl,
            "updated_unix": None,
            "updated_at": status_payload.get("updated_at"),
        }
    age = round(max(0.0, now - updated_unix), 3)
    is_stale = (now - updated_unix) > ttl
    return {
        "stale": is_stale,
        "status": "stale" if is_stale else "fresh",
        "age_seconds": age,
        "ttl_seconds": ttl,
        "updated_unix": updated_unix,
        "updated_at": status_payload.get("updated_at") or _utc_iso(updated_unix),
    }


@dataclass(frozen=True)
class FramePacket:
    camera_id: str
    frame: object
    frame_index: int
    capture_timestamp: float
    arrival_monotonic: float
    stream_epoch: int
    media_timestamp: Optional[float] = None
    timestamp_source: str = "host_wall_clock"
    clock_uncertainty_ms: Optional[float] = None


class CameraCaptureWorker:
    """Capture one source on a daemon thread and publish into a bounded queue."""

    def __init__(
        self,
        camera_id: str,
        source: str | int,
        *,
        queue_capacity: int = 4,
        overflow_policy: str = "drop_oldest",
        retry_interval: float = 1.0,
        max_retry_interval: float = 15.0,
        max_retry_attempts: Optional[int] = None,
        offline_timeout: float = 10.0,
        pace_file_sources: bool = True,
        capture_factory: Callable = cv2.VideoCapture,
        read_timeout_ms: int = 5000,
        max_timestamp_jump_sec: Optional[float] = DEFAULT_MAX_TIMESTAMP_JUMP_SEC,
        clock_alignment_method: str = "host_wall_clock_unverified",
        clock_offset_ms: float = 0.0,
        clock_uncertainty_ms: Optional[float] = None,
        health_ttl_seconds: float = DEFAULT_HEALTH_TTL_SECONDS,
        initial_epoch: int = 0,
    ):
        if isinstance(queue_capacity, bool) or not isinstance(queue_capacity, int) or queue_capacity < 1:
            raise ValueError("queue_capacity must be at least 1")
        if overflow_policy not in {"drop_oldest", "drop_newest"}:
            raise ValueError("overflow_policy must be drop_oldest or drop_newest")
        retry_interval = float(retry_interval)
        max_retry_interval = float(max_retry_interval)
        offline_timeout = float(offline_timeout)
        health_ttl_seconds = float(health_ttl_seconds)
        clock_offset_ms = float(clock_offset_ms)
        if (not math.isfinite(retry_interval) or not math.isfinite(max_retry_interval)
                or retry_interval <= 0 or max_retry_interval < retry_interval):
            raise ValueError("retry intervals must be positive and max >= initial")
        if max_retry_attempts is not None and (
            isinstance(max_retry_attempts, bool) or not isinstance(max_retry_attempts, int)
            or max_retry_attempts < 1
        ):
            raise ValueError("max_retry_attempts must be a positive integer or None")
        if (not math.isfinite(offline_timeout) or offline_timeout <= 0
                or isinstance(read_timeout_ms, bool) or not isinstance(read_timeout_ms, int)
                or read_timeout_ms < 0):
            raise ValueError("offline_timeout must be positive and read_timeout_ms nonnegative")
        if max_timestamp_jump_sec is not None:
            max_timestamp_jump_sec = float(max_timestamp_jump_sec)
            if not math.isfinite(max_timestamp_jump_sec) or max_timestamp_jump_sec <= 0:
                raise ValueError("max_timestamp_jump_sec must be positive or None")
        if clock_alignment_method not in VALID_CLOCK_ALIGNMENT_METHODS:
            raise ValueError(
                f"clock_alignment_method must be one of {sorted(VALID_CLOCK_ALIGNMENT_METHODS)}"
            )
        if not math.isfinite(clock_offset_ms):
            raise ValueError("clock_offset_ms must be finite")
        if clock_uncertainty_ms is not None:
            clock_uncertainty_ms = float(clock_uncertainty_ms)
            if not math.isfinite(clock_uncertainty_ms) or clock_uncertainty_ms < 0:
                raise ValueError("clock_uncertainty_ms must be nonnegative or None")
        if not math.isfinite(health_ttl_seconds) or health_ttl_seconds <= 0:
            raise ValueError("health_ttl_seconds must be positive")
        if isinstance(initial_epoch, bool) or not isinstance(initial_epoch, int) or initial_epoch < 0:
            raise ValueError("initial_epoch must be a nonnegative integer")
        if isinstance(source, bool):
            raise ValueError("source must be a path/URL string or nonnegative webcam device index")
        if isinstance(source, int) and source < 0:
            raise ValueError("webcam device index must be nonnegative")

        self.camera_id = camera_id
        self._is_device_source = isinstance(source, int)
        self.source: str | int = source if self._is_device_source else str(source)
        self.queue: queue.Queue[FramePacket] = queue.Queue(maxsize=queue_capacity)
        self.queue_capacity = queue_capacity
        self.overflow_policy = overflow_policy
        self.retry_interval = retry_interval
        self.max_retry_interval = max_retry_interval
        self.max_retry_attempts = max_retry_attempts
        self.offline_timeout = offline_timeout
        self.pace_file_sources = pace_file_sources
        self.capture_factory = capture_factory
        self.read_timeout_ms = read_timeout_ms
        self.max_timestamp_jump_sec = max_timestamp_jump_sec
        self.clock_alignment_method = clock_alignment_method
        self.clock_offset_ms = clock_offset_ms
        self.clock_uncertainty_ms = clock_uncertainty_ms
        self.health_ttl_seconds = health_ttl_seconds
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self._capture = None
        self._last_frame_at: Optional[float] = None
        self._last_frame_wall: Optional[float] = None
        self._last_media_timestamp: Optional[float] = None
        self._expected_fps: Optional[float] = None
        self._online_since: Optional[float] = None
        self._online_total = 0.0
        self._downtime_total = 0.0
        self._gap_started_wall: Optional[float] = None
        self._gap_started_mono: Optional[float] = None
        self._gaps: list[dict] = []
        self._last_error: Optional[str] = None
        self._status = "stopped"
        self._epoch = initial_epoch
        self._frame_index = 0
        self._captured = 0
        self._dropped = 0
        self._failed_reads = 0
        self._failed_open_attempts = 0
        self._connection_attempts = 0
        self._reconnect_attempts = 0
        self._successful_reconnections = 0
        self._consecutive_retry_failures = 0
        self._timestamp_discontinuities = 0
        self._last_timestamp_discontinuity: Optional[dict] = None
        self._capture_times: list[float] = []
        self._file_source = (not self._is_device_source) and os.path.isfile(str(self.source))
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

    def is_alive(self) -> bool:
        thread = self._thread
        return bool(thread and thread.is_alive())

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

    def _append_gap_locked(self, gap: dict):
        self._gaps.append(gap)
        if len(self._gaps) > MAX_COVERAGE_GAPS:
            del self._gaps[:-MAX_COVERAGE_GAPS]

    def _begin_gap(self):
        with self._lock:
            if self._gap_started_mono is None:
                self._gap_started_mono = time.monotonic()
                self._gap_started_wall = time.time()

    def _end_gap(self):
        with self._lock:
            if self._gap_started_mono is not None:
                ended_mono = time.monotonic()
                gap_duration = max(0.0, ended_mono - self._gap_started_mono)
                self._downtime_total += gap_duration
                self._append_gap_locked({
                    "camera_id": self.camera_id,
                    "type": "capture_outage",
                    "start_timestamp": self._gap_started_wall,
                    "end_timestamp": time.time(),
                    "duration_seconds": round(gap_duration, 3),
                    "stream_epoch": self._epoch,
                })
                self._gap_started_mono = None
                self._gap_started_wall = None

    def _record_discontinuity(
        self,
        discontinuity_type: str,
        *,
        wall_timestamp: float,
        observed_seconds: Optional[float],
        previous_seconds: Optional[float],
        segment_epoch: bool,
    ):
        if segment_epoch:
            self._discard_queued_epoch()
        with self._lock:
            self._timestamp_discontinuities += 1
            if segment_epoch:
                self._epoch += 1
                self._frame_index = 1
                self._capture_times.clear()
            details = {
                "type": discontinuity_type,
                "timestamp": wall_timestamp,
                "observed_seconds": observed_seconds,
                "previous_seconds": previous_seconds,
                "frame_index": self._frame_index,
                "stream_epoch": self._epoch,
                "epoch_segmented": segment_epoch,
            }
            self._last_timestamp_discontinuity = details
            if segment_epoch:
                delta = (
                    round(abs(observed_seconds - previous_seconds), 3)
                    if observed_seconds is not None and previous_seconds is not None
                    else None
                )
                self._append_gap_locked({
                    "camera_id": self.camera_id,
                    "type": "timestamp_discontinuity",
                    "reason": discontinuity_type,
                    "start_timestamp": self._last_frame_wall or wall_timestamp,
                    "end_timestamp": wall_timestamp,
                    "duration_seconds": delta,
                    "stream_epoch": self._epoch,
                })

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
                        retry_exhausted = False
                        with self._lock:
                            self._failed_open_attempts += 1
                            self._consecutive_retry_failures += 1
                            self._last_error = self._last_error or "could not open camera source"
                            if self._file_source:
                                self._finished = True
                                self._status = "error"
                                self._last_error = self._last_error or "could not open local video file"
                            elif (
                                self.max_retry_attempts is not None
                                and self._consecutive_retry_failures >= self.max_retry_attempts
                            ):
                                retry_exhausted = True
                                self._finished = True
                                self._status = "error"
                                self._last_error = (
                                    f"max retry attempts ({self.max_retry_attempts}) exceeded"
                                )
                            else:
                                self._status = "offline"
                        if self._file_source or retry_exhausted:
                            if retry_exhausted:
                                self._begin_gap()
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
                    try:
                        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
                    except Exception:
                        fps = 0.0
                    with self._lock:
                        self._expected_fps = round(fps, 3) if math.isfinite(fps) and fps > 0 else None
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
                    retry_exhausted = False
                    with self._lock:
                        self._failed_reads += 1
                        self._consecutive_retry_failures += 1
                        if (
                            self.max_retry_attempts is not None
                            and self._consecutive_retry_failures >= self.max_retry_attempts
                        ):
                            retry_exhausted = True
                            self._finished = True
                            self._status = "error"
                            self._last_error = (
                                f"max retry attempts ({self.max_retry_attempts}) exceeded"
                            )
                        else:
                            self._last_error = self._last_error or "capture read returned no frame"
                    self._begin_gap()
                    if retry_exhausted:
                        break
                    self._set_status("offline")
                    self._stop.wait(retry_delay)
                    retry_delay = min(self.max_retry_interval, retry_delay * 2)
                    continue
                now_mono = time.monotonic()
                now_wall = time.time()
                self._frame_index += 1
                try:
                    pos_msec = float(self._capture.get(cv2.CAP_PROP_POS_MSEC))
                except (AttributeError, TypeError, ValueError, cv2.error):
                    pos_msec = float("nan")
                raw_media_ts = pos_msec / 1000.0 if math.isfinite(pos_msec) and pos_msec >= 0 else None
                media_timestamp = raw_media_ts
                previous_media = self._last_media_timestamp

                if self._last_frame_wall is not None and (now_wall + 0.5) < self._last_frame_wall:
                    self._record_discontinuity(
                        "wall_clock_step_backward",
                        wall_timestamp=now_wall,
                        observed_seconds=now_wall,
                        previous_seconds=self._last_frame_wall,
                        segment_epoch=True,
                    )

                if raw_media_ts is not None and self._frame_index > 1:
                    if raw_media_ts <= 0:
                        media_timestamp = None
                        self._record_discontinuity(
                            "non_positive_source_timestamp",
                            wall_timestamp=now_wall,
                            observed_seconds=raw_media_ts,
                            previous_seconds=previous_media,
                            segment_epoch=False,
                        )
                    elif previous_media is not None and raw_media_ts < previous_media:
                        media_timestamp = None
                        self._record_discontinuity(
                            "backward_source_timestamp_jump",
                            wall_timestamp=now_wall,
                            observed_seconds=raw_media_ts,
                            previous_seconds=previous_media,
                            segment_epoch=True,
                        )
                    elif (
                        previous_media is not None
                        and self.max_timestamp_jump_sec is not None
                        and (raw_media_ts - previous_media) > self.max_timestamp_jump_sec
                    ):
                        self._record_discontinuity(
                            "forward_source_timestamp_jump",
                            wall_timestamp=now_wall,
                            observed_seconds=raw_media_ts,
                            previous_seconds=previous_media,
                            segment_epoch=True,
                        )

                ts_source = (
                    "source_pts"
                    if (media_timestamp is not None and self.clock_alignment_method == "source_pts")
                    else self.clock_alignment_method
                )
                packet = FramePacket(
                    camera_id=self.camera_id,
                    frame=frame,
                    frame_index=self._frame_index,
                    capture_timestamp=now_wall,
                    arrival_monotonic=now_mono,
                    stream_epoch=self._epoch,
                    media_timestamp=media_timestamp,
                    timestamp_source=ts_source,
                    clock_uncertainty_ms=self.clock_uncertainty_ms,
                )
                with self._lock:
                    self._captured += 1
                    self._consecutive_retry_failures = 0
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
        except Exception as exc:
            with self._lock:
                self._finished = True
                self._status = "error"
                self._last_error = f"capture worker failed: {type(exc).__name__}"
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
        now_wall = time.time()
        with self._lock:
            online_total = self._online_total
            if self._online_since is not None:
                online_total += now_mono - self._online_since
            downtime_total = self._downtime_total
            if self._gap_started_mono is not None:
                downtime_total += max(0.0, now_mono - self._gap_started_mono)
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
                    self._gap_started_wall = (self._last_frame_wall or now_wall) + self.offline_timeout
                    downtime_total += max(0.0, now_mono - self._gap_started_mono)
                self._last_error = self._last_error or "no frame arrived before offline timeout"
            gaps = list(self._gaps)
            if self._gap_started_mono is not None:
                gaps.append({
                    "camera_id": self.camera_id,
                    "type": "capture_outage",
                    "start_timestamp": self._gap_started_wall,
                    "end_timestamp": None,
                    "duration_seconds": round(max(0.0, now_mono - self._gap_started_mono), 3),
                    "stream_epoch": self._epoch,
                    "active": True,
                })
            return {
                "camera_id": self.camera_id,
                "status": status,
                "state": status,
                "updated_at": _utc_iso(now_wall),
                "last_frame_at": _utc_iso(self._last_frame_wall),
                "last_successful_frame_timestamp": self._last_frame_wall,
                "last_frame_arrival_monotonic": last_frame,
                "last_source_timestamp": self._last_media_timestamp,
                "source_timestamp_available": self._last_media_timestamp is not None,
                "timestamp_discontinuities": self._timestamp_discontinuities,
                "last_timestamp_discontinuity": (
                    dict(self._last_timestamp_discontinuity)
                    if self._last_timestamp_discontinuity is not None else None
                ),
                "clock_alignment_method": self.clock_alignment_method,
                "clock_offset_ms": self.clock_offset_ms,
                "clock_uncertainty_ms": self.clock_uncertainty_ms,
                "clock_sync_verified": (
                    self.clock_uncertainty_ms is not None
                    and self.clock_alignment_method != "host_wall_clock_unverified"
                ),
                "health_ttl_seconds": self.health_ttl_seconds,
                "stream_epoch": self._epoch,
                "tracker_epoch": self._epoch,
                "total_captured_frames": self._captured,
                "total_processed_frames": 0,
                "dropped_frames": self._dropped,
                "failed_reads": self._failed_reads,
                "failed_open_attempts": self._failed_open_attempts,
                "connection_attempts": self._connection_attempts,
                "reconnection_attempts": self._reconnect_attempts,
                "successful_reconnections": self._successful_reconnections,
                "max_retry_attempts": self.max_retry_attempts,
                "consecutive_retry_failures": self._consecutive_retry_failures,
                "capture_fps": capture_fps,
                "expected_fps": self._expected_fps,
                "processing_fps": None,
                "queue_size": self.queue.qsize(),
                "queue_capacity": self.queue_capacity,
                "queue_utilization": round(min(1.0, max(0.0, self.queue.qsize() / self.queue_capacity)), 3),
                "queue_delay_seconds": None,
                "processing_latency_seconds": None,
                "frame_age_seconds": round(max(0.0, now_mono - last_frame), 3) if last_frame is not None else None,
                "uptime_seconds": round(max(0.0, online_total), 3),
                "downtime_seconds": round(max(0.0, downtime_total), 3),
                "thread_alive": self.is_alive(),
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
                "gap_intervals": gaps,
                "is_file_source": self._file_source,
                "is_device_source": self._is_device_source,
            }


class CameraManager:
    """Own one isolated capture worker and queue per configured camera."""

    def __init__(self, sources: dict[str, str | int], **worker_options):
        self._sources = dict(sources)
        self._worker_options = dict(worker_options)
        self._restart_counts = {name: 0 for name in sources}
        self._lock = threading.Lock()
        self.workers = {
            name: CameraCaptureWorker(name, source, **worker_options)
            for name, source in sources.items()
        }

    def start(self):
        for worker in self.workers.values():
            worker.start()
        return self

    def restart_worker(self, camera_id: str, timeout: float = 2.0) -> CameraCaptureWorker:
        """Stop and replace one camera's capture worker with an incremented epoch."""
        old_worker = self.workers[camera_id]
        old_health = old_worker.health()
        old_worker.stop(timeout=timeout)
        next_epoch = int(old_health.get("stream_epoch", 0)) + 1
        replacement = CameraCaptureWorker(
            camera_id,
            self._sources[camera_id],
            initial_epoch=next_epoch,
            **self._worker_options,
        )
        with self._lock:
            self._restart_counts[camera_id] = self._restart_counts.get(camera_id, 0) + 1
            self.workers[camera_id] = replacement
        replacement.start()
        return replacement

    def restart_count(self, camera_id: str) -> int:
        with self._lock:
            return self._restart_counts.get(camera_id, 0)

    def get_frame(self, camera_id: str) -> Optional[FramePacket]:
        return self.workers[camera_id].get()

    def health(self) -> dict[str, dict]:
        result = {}
        for name, worker in self.workers.items():
            snapshot = worker.health()
            snapshot["capture_worker_restarts"] = self.restart_count(name)
            result[name] = snapshot
        return result

    def all_finished_and_empty(self) -> bool:
        return all(
            worker.health()["status"] in {"finished", "stopped", "error"} and worker.empty()
            for worker in self.workers.values()
        )

    def stop(self, timeout: float = 2.0) -> dict[str, bool]:
        return {name: worker.stop(timeout) for name, worker in self.workers.items()}
