"""Private per-camera processing workers for the live bridge."""
from __future__ import annotations

from dataclasses import dataclass, field
import queue
import threading
import time
from typing import Callable, Optional

from .capture import FramePacket


@dataclass(frozen=True)
class FrameProcessingResult:
    """Compact coordinator message; never carries the source image."""

    camera_id: str
    frame_index: int
    capture_timestamp: float
    arrival_monotonic: float
    stream_epoch: int
    media_timestamp: Optional[float]
    selected_for_processing: bool
    observations: list[dict] = field(default_factory=list)
    error_count: int = 0
    last_error: Optional[str] = None
    clear_error: bool = False
    processing_latency_seconds: Optional[float] = None
    processing_finished_monotonic: Optional[float] = None
    detector_metrics: Optional[dict] = None
    queue_delay_seconds: Optional[float] = None
    timestamp_source: str = "host_wall_clock"


class FrameBudget:
    """Thread-safe reservation of the bridge's global selected-frame limit."""

    def __init__(self, maximum: int):
        self.maximum = maximum
        self._reserved = 0
        self._lock = threading.Lock()

    def try_reserve(self) -> bool:
        with self._lock:
            if self.maximum > 0 and self._reserved >= self.maximum:
                return False
            self._reserved += 1
            return True

    @property
    def exhausted(self) -> bool:
        with self._lock:
            return self.maximum > 0 and self._reserved >= self.maximum

    @property
    def reserved(self) -> int:
        with self._lock:
            return self._reserved


class CameraProcessingWorker:
    """Consume one camera's FIFO queue and publish results to a bounded queue.

    The callback and its context are private to this worker. Result publication
    waits in short intervals while the coordinator drains the queue; completed
    results are never dropped, including during graceful shutdown.
    """

    def __init__(
        self,
        camera_id: str,
        *,
        get_packet: Callable[[], Optional[FramePacket]],
        input_finished: Callable[[], bool],
        process_packet: Callable[[FramePacket, object], dict],
        context: object,
        result_queue_capacity: int,
        stride: int,
        frame_budget: FrameBudget,
        poll_interval: float = 0.01,
    ):
        if result_queue_capacity < 1:
            raise ValueError("result_queue_capacity must be at least 1")
        if stride < 1:
            raise ValueError("stride must be at least 1")
        self.camera_id = camera_id
        self.result_queue: queue.Queue[FrameProcessingResult] = queue.Queue(
            maxsize=result_queue_capacity
        )
        self.result_queue_capacity = result_queue_capacity
        self.get_packet = get_packet
        self.input_finished = input_finished
        self.process_packet = process_packet
        self.context = context
        self.stride = stride
        self.frame_budget = frame_budget
        self.poll_interval = max(0.001, float(poll_interval))
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self._health = {
            "status": "stopped",
            "frames_completed": 0,
            "errors": 0,
            "last_error": None,
            "last_processing_latency_seconds": None,
            "last_queue_delay_seconds": None,
            "result_queue_blocked": False,
            "shutdown_waited_for_result_drain": False,
        }

    def start(self) -> "CameraProcessingWorker":
        with self._lock:
            if self._thread and self._thread.is_alive():
                return self
            self._stop.clear()
            self._health["status"] = "starting"
            self._thread = threading.Thread(
                target=self._run,
                name=f"processing-{self.camera_id}",
                daemon=True,
            )
            try:
                self._thread.start()
            except Exception as exc:
                self._thread = None
                self._health["status"] = "error"
                self._health["errors"] += 1
                self._health["last_error"] = f"worker start failed: {type(exc).__name__}"
        return self

    def request_stop(self) -> None:
        self._stop.set()

    def status(self) -> str:
        with self._lock:
            return str(self._health["status"])

    def is_alive(self) -> bool:
        thread = self._thread
        return bool(thread and thread.is_alive())

    def join(self, timeout: Optional[float] = None) -> bool:
        thread = self._thread
        if thread is None:
            return True
        thread.join(timeout)
        return not thread.is_alive()

    def _publish_result(self, result: FrameProcessingResult) -> None:
        while True:
            try:
                self.result_queue.put(result, timeout=0.05)
                with self._lock:
                    self._health["result_queue_blocked"] = False
                return
            except queue.Full:
                with self._lock:
                    self._health["result_queue_blocked"] = True
                    if self._stop.is_set():
                        self._health["shutdown_waited_for_result_drain"] = True

    def _run(self) -> None:
        status = "finished"
        with self._lock:
            self._health["status"] = "running"
        try:
            while not self._stop.is_set():
                if self.frame_budget.exhausted:
                    status = "limit_reached"
                    break
                packet = self.get_packet()
                if packet is None:
                    if self.input_finished():
                        status = "finished"
                        break
                    self._stop.wait(self.poll_interval)
                    continue

                dequeued_mono = time.monotonic()
                queue_delay = round(max(0.0, dequeued_mono - packet.arrival_monotonic), 4)
                selected = (packet.frame_index - 1) % self.stride == 0
                if selected and not self.frame_budget.try_reserve():
                    # Preserve coordinator frame-index/gap accounting for the
                    # one packet raced against another camera's final budget
                    # reservation, without processing it or exceeding the cap.
                    self._publish_result(FrameProcessingResult(
                        camera_id=self.camera_id,
                        frame_index=packet.frame_index,
                        capture_timestamp=packet.capture_timestamp,
                        arrival_monotonic=packet.arrival_monotonic,
                        stream_epoch=packet.stream_epoch,
                        media_timestamp=packet.media_timestamp,
                        selected_for_processing=False,
                        queue_delay_seconds=queue_delay,
                        timestamp_source=getattr(packet, "timestamp_source", "host_wall_clock"),
                    ))
                    status = "limit_reached"
                    break

                payload: dict = {}
                errors = 0
                error = None
                try:
                    if selected:
                        payload = self.process_packet(packet, self.context) or {}
                        errors = max(0, int(payload.get("error_count", 0)))
                        error = payload.get("last_error")
                except Exception as exc:
                    errors = 1
                    error = f"processing failed: {type(exc).__name__}"
                finished = time.monotonic()
                latency = round(max(0.0, finished - packet.arrival_monotonic), 4)
                result = FrameProcessingResult(
                    camera_id=self.camera_id,
                    frame_index=packet.frame_index,
                    capture_timestamp=packet.capture_timestamp,
                    arrival_monotonic=packet.arrival_monotonic,
                    stream_epoch=packet.stream_epoch,
                    media_timestamp=packet.media_timestamp,
                    selected_for_processing=selected,
                    observations=payload.get("observations", []) if selected else [],
                    error_count=errors,
                    last_error=error,
                    clear_error=bool(payload.get("clear_error", False)),
                    processing_latency_seconds=latency,
                    processing_finished_monotonic=finished,
                    detector_metrics=payload.get("detector_metrics"),
                    queue_delay_seconds=queue_delay,
                    timestamp_source=getattr(packet, "timestamp_source", "host_wall_clock"),
                )
                with self._lock:
                    if selected:
                        self._health["frames_completed"] += 1
                        self._health["errors"] += errors
                        self._health["last_processing_latency_seconds"] = latency
                        self._health["last_queue_delay_seconds"] = queue_delay
                    if error:
                        self._health["last_error"] = error
                    elif payload.get("clear_error"):
                        self._health["last_error"] = None
                self._publish_result(result)
        except Exception as exc:
            status = "error"
            with self._lock:
                self._health["errors"] += 1
                self._health["last_error"] = f"worker failed: {type(exc).__name__}"
        finally:
            if self._stop.is_set() and status == "finished":
                status = "stopped"
            with self._lock:
                self._health["status"] = status
                self._health["result_queue_blocked"] = False

    def health(self) -> dict:
        with self._lock:
            snapshot = dict(self._health)
        snapshot.update({
            "camera_id": self.camera_id,
            "thread_alive": self.is_alive(),
            "stop_requested": self._stop.is_set(),
            "result_queue_size": self.result_queue.qsize(),
            "result_queue_capacity": self.result_queue_capacity,
        })
        return snapshot
