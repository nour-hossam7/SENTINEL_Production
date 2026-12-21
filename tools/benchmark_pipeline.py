"""Reproducible Person 1 + Person 2 Performance & Reliability Benchmark.

Measures operational pipeline metrics across increasing camera counts (default: 1, 2, 4):
  - Detection latency (using local models/yolo11n.pt if staged, otherwise deterministic synthetic detections)
  - Real Ultralytics BYTETracker + lap update latency
  - Per-camera FPS and end-to-end multi-camera throughput
  - Frame queue delay and processing latency
  - Dropped-frame rate
  - Camera disconnect/reconnect recovery time
  - Process RSS memory usage (and PyTorch GPU memory when CUDA is available)
  - Event-generation latency (Person 2 RuleEngine)

Never fabricates production capacity claims beyond measured hardware results.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import statistics
import sys
import tempfile
import time
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np
import psutil
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from citic_core import Settings, YoloTracker, summarize_tracklets
from live_bridge import run_bridge
from multi_camera_intelligence import (
    AggregateOccupancyRule,
    AssociationConfig,
    RuleEngine,
    ZoneDwellRule,
    associate_track_segments,
)
from video_processing import CameraCaptureWorker


OUTPUT_DIR = ROOT / "outputs" / "benchmarks"
MODEL_PATH = ROOT / "models" / "yolo11n.pt"
BYTETRACK_YAML = ROOT / "configs" / "custom_bytetrack.yaml"


def _write_synthetic_video(path: Path, *, num_frames: int = 60, fps: float = 25.0, width: int = 320, height: int = 240) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Could not create synthetic benchmark video: {path}")
    try:
        for i in range(num_frames):
            frame = np.full((height, width, 3), 24, dtype=np.uint8)
            x0 = 20 + (i * 3) % (width - 90)
            cv2.rectangle(frame, (x0, 40), (x0 + 50, 200), (50, 170, 210), -1)
            writer.write(frame)
    finally:
        writer.release()


def _make_bytetrack_benchmark_tracker(use_real_yolo: bool, device: str):
    """Build a per-camera tracker using real BYTETracker (with real YOLO if staged, else synthetic boxes)."""
    if use_real_yolo and MODEL_PATH.is_file():
        cfg = Settings(model=str(MODEL_PATH), device=device, conf=0.25, iou=0.7, imgsz=640, stride=1)
        return YoloTracker(cfg)

    from ultralytics.engine.results import Results
    from ultralytics.trackers.byte_tracker import BYTETracker

    tracker_cfg = yaml.safe_load(BYTETRACK_YAML.read_text(encoding="utf-8"))
    args = SimpleNamespace(**tracker_cfg)
    step = {"i": 0}

    class SyntheticDetector:
        def predict(self, **kwargs):
            frame = kwargs["source"]
            h, w = frame.shape[:2]
            i = step["i"]
            step["i"] += 1
            x0 = float(20 + (i * 3) % max(10, w - 90))
            rows = [[x0, 40.0, min(float(w - 1), x0 + 50.0), min(float(h - 1), 200.0), 0.90, 0.0]]
            boxes = torch.tensor(rows, dtype=torch.float32)
            return [Results(orig_img=frame, path="bench.jpg", names={0: "person"}, boxes=boxes)]

    tracker = YoloTracker.__new__(YoloTracker)
    tracker.cfg = Settings(conf=0.25, iou=0.7, imgsz=640, stride=1, classes=[0])
    tracker.conf = 0.25
    tracker.iou = 0.7
    tracker.device = "cpu"
    tracker.model = SyntheticDetector()
    tracker.model_version = "synthetic_detector+real_bytetrack"
    tracker.model_sha256 = None
    tracker.tracker_config_path = str(BYTETRACK_YAML)
    tracker.track_buffer_updates = int(tracker_cfg.get("track_buffer", 90))
    tracker._byte_tracker_class = BYTETracker
    tracker._tracker_args = args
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


def measure_camera_recovery_time() -> dict[str, Any]:
    """Measure deterministic reconnect recovery time after a simulated live-source disconnect."""
    state = {"attempt": 0}

    class FlakyLiveCapture:
        def __init__(self, fail_after: int | None):
            self.fail_after = fail_after
            self.reads = 0
            self.released = False

        def isOpened(self):
            return self.fail_after != 0

        def get(self, prop):
            return 25.0 if prop == cv2.CAP_PROP_FPS else self.reads * 40.0

        def read(self):
            if self.released:
                return False, None
            if self.fail_after is not None and self.reads >= self.fail_after:
                return False, None
            self.reads += 1
            return True, np.zeros((48, 64, 3), dtype=np.uint8)

        def release(self):
            self.released = True

    def factory(_src):
        state["attempt"] += 1
        if state["attempt"] == 1:
            return FlakyLiveCapture(fail_after=2)
        if state["attempt"] == 2:
            return FlakyLiveCapture(fail_after=0)  # one failed open retry
        return FlakyLiveCapture(fail_after=None)

    worker = CameraCaptureWorker(
        "RECOVER_CAM",
        "rtsp://127.0.0.1:8554/bench",
        queue_capacity=4,
        retry_interval=0.05,
        max_retry_interval=0.1,
        capture_factory=factory,
    ).start()
    try:
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            h = worker.health()
            if h["successful_reconnections"] >= 1 and h["status"] == "online":
                break
            time.sleep(0.01)
        health = worker.health()
    finally:
        worker.stop()

    outages = [g for g in health["coverage_gaps"] if g.get("type") == "capture_outage"]
    return {
        "successful_reconnections": health["successful_reconnections"],
        "stream_epoch": health["stream_epoch"],
        "failed_reads": health["failed_reads"],
        "failed_open_attempts": health["failed_open_attempts"],
        "recovery_duration_seconds": outages[0]["duration_seconds"] if outages else None,
        "downtime_seconds": health["downtime_seconds"],
    }


def benchmark_camera_count(
    num_cameras: int,
    *,
    frames_per_camera: int = 40,
    use_real_yolo: bool = False,
    device: str = "cpu",
) -> dict[str, Any]:
    """Run live_bridge across `num_cameras` simultaneous cameras and measure all Section 7 metrics."""
    process = psutil.Process()
    rss_before = process.memory_info().rss
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    with tempfile.TemporaryDirectory(prefix=f"sentinel_bench_{num_cameras}cam_") as tmp:
        tmp_path = Path(tmp)
        vdir = tmp_path / "videos"
        vdir.mkdir()
        sources = []
        for idx in range(1, num_cameras + 1):
            cam = f"CAM_{idx:02d}"
            vid = vdir / f"{cam}.mp4"
            _write_synthetic_video(vid, num_frames=frames_per_camera)
            sources.append({"name": cam, "path": str(vid)})

        cfg_path = tmp_path / "bench_live.json"
        cfg_path.write_text(
            json.dumps({
                "version": 1,
                "sources": sources,
                "analysis": {
                    "stride": 1,
                    "appearance_backend": "hsv",
                    "min_track_samples": 2,
                    "crowd_threshold": 1,
                    "zones": [
                        {"name": "MainZone", "camera": "CAM_01", "xyxy": [0.0, 0.0, 1.0, 1.0], "dwell_sec": 0.2}
                    ],
                },
                "ingestion": {
                    "queue_capacity": 8,
                    "overflow_policy": "drop_oldest",
                    "pace_file_sources": False,
                    "clock_alignment_method": "source_pts",
                    "clock_uncertainty_ms": 40.0,
                },
                "save_previews": False,
                "report_every_frames": max(10, frames_per_camera),
            }),
            encoding="utf-8",
        )

        trackers: dict[str, YoloTracker] = {}

        def tracker_factory(cam_id, _settings):
            trk = _make_bytetrack_benchmark_tracker(use_real_yolo=use_real_yolo, device=device)
            trackers[cam_id] = trk
            return trk

        wall_start = time.perf_counter()
        out_dir = run_bridge(
            cfg_path,
            max_frames=0,
            tracker_factory=tracker_factory,
            output_dir=tmp_path / "out",
        )
        wall_elapsed = time.perf_counter() - wall_start
        status = json.loads((out_dir / "bridge_status.json").read_text(encoding="utf-8"))

    rss_after = process.memory_info().rss
    gpu_peak = int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else None

    total_captured = sum(c["total_captured_frames"] for c in status["cameras"].values())
    total_processed = sum(c["total_processed_frames"] for c in status["cameras"].values())
    total_dropped = sum(c["dropped_frames"] for c in status["cameras"].values())
    inf_calls = sum(t.inference_calls for t in trackers.values())
    inf_sec = sum(t.inference_seconds_total for t in trackers.values())
    trk_calls = sum(t.tracking_calls for t in trackers.values())
    trk_sec = sum(t.tracking_seconds_total for t in trackers.values())
    queue_delays = [
        c["queue_delay_seconds"]
        for c in status["cameras"].values()
        if c.get("queue_delay_seconds") is not None
    ]
    proc_latencies = [
        c["processing_latency_seconds"]
        for c in status["cameras"].values()
        if c.get("processing_latency_seconds") is not None
    ]

    # Measure Person 2 event-generation latency on synthetic observations matching this scale.
    sample_obs = []
    for idx in range(1, num_cameras + 1):
        cam = f"CAM_{idx:02d}"
        for f in range(1, frames_per_camera + 1):
            sample_obs.append({
                "camera": cam,
                "key": f"{cam}:E1:L1",
                "frame": f,
                "time": round((f - 1) / 25.0, 3),
                "box": [80, 40, 140, 200],
                "frame_size": [320, 240],
                "conf": 0.9,
            })
    engine = RuleEngine(
        site_id="benchmark",
        zone_rules=[
            ZoneDwellRule(f"z_{i}", "Zone1", f"CAM_{i:02d}", (0.0, 0.0, 1.0, 1.0), dwell_seconds=0.5)
            for i in range(1, num_cameras + 1)
        ],
        occupancy_rules=[
            AggregateOccupancyRule(f"occ_{i}", f"CAM_{i:02d}", threshold=1)
            for i in range(1, num_cameras + 1)
        ],
    )
    ev_t0 = time.perf_counter()
    ev_out = engine.evaluate(sample_obs, now_unix=time.time())
    event_gen_ms = round((time.perf_counter() - ev_t0) * 1000.0, 3)

    return {
        "camera_count": num_cameras,
        "detector_mode": "real_yolo11n" if (use_real_yolo and MODEL_PATH.is_file()) else "synthetic_detector+real_bytetrack",
        "frames_per_camera_target": frames_per_camera,
        "total_captured_frames": total_captured,
        "total_processed_frames": total_processed,
        "total_dropped_frames": total_dropped,
        "dropped_frame_rate": round(total_dropped / total_captured, 4) if total_captured > 0 else 0.0,
        "wall_seconds": round(wall_elapsed, 4),
        "end_to_end_aggregate_fps": round(total_processed / wall_elapsed, 3) if wall_elapsed > 0 else None,
        "per_camera_effective_fps": round((total_processed / num_cameras) / wall_elapsed, 3) if wall_elapsed > 0 else None,
        "mean_detection_latency_ms": round((inf_sec / inf_calls) * 1000.0, 3) if inf_calls > 0 else None,
        "mean_tracking_latency_ms": round((trk_sec / trk_calls) * 1000.0, 3) if trk_calls > 0 else None,
        "mean_queue_delay_ms": round(statistics.mean(queue_delays) * 1000.0, 3) if queue_delays else None,
        "mean_processing_latency_ms": round(statistics.mean(proc_latencies) * 1000.0, 3) if proc_latencies else None,
        "event_generation_latency_ms": event_gen_ms,
        "events_generated": ev_out["summary"]["total_events"],
        "rss_before_mb": round(rss_before / (1024 * 1024), 2),
        "rss_after_mb": round(rss_after / (1024 * 1024), 2),
        "gpu_peak_allocated_mb": round(gpu_peak / (1024 * 1024), 2) if gpu_peak is not None else None,
    }


def run_benchmark(
    camera_counts: tuple[int, ...] = (1, 2, 4),
    *,
    frames_per_camera: int = 40,
    use_real_yolo: bool = False,
    device: str = "cpu",
    output_dir: Path = OUTPUT_DIR,
) -> Path:
    scaling = [
        benchmark_camera_count(
            n,
            frames_per_camera=frames_per_camera,
            use_real_yolo=use_real_yolo,
            device=device,
        )
        for n in camera_counts
    ]
    recovery = measure_camera_recovery_time()
    payload = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "host": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "cpu_count_logical": psutil.cpu_count(logical=True),
            "ram_total_gb": round(psutil.virtual_memory().total / (1024 ** 3), 2),
            "cuda_available": torch.cuda.is_available(),
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "local_yolo_weights_present": MODEL_PATH.is_file(),
        },
        "scaling_results": scaling,
        "camera_recovery": recovery,
        "note": (
            "Measured on the current host only. When local models/yolo11n.pt is absent, "
            "detector calls use a synthetic predictor feeding the real installed Ultralytics BYTETracker + lap; "
            "throughput therefore reflects ingestion/tracking/HSV/bridge overhead rather than YOLO neural inference."
        ),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_path = output_dir / f"pipeline_benchmark_{stamp}.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    print(f"Benchmark saved: {out_path}")
    return out_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cameras", type=int, nargs="+", default=[1, 2, 4])
    parser.add_argument("--frames", type=int, default=40)
    parser.add_argument("--real-yolo", action="store_true", help="Use local models/yolo11n.pt when available.")
    parser.add_argument("--device", choices=("auto", "cpu", "0"), default="cpu")
    args = parser.parse_args()
    run_benchmark(
        tuple(args.cameras),
        frames_per_camera=args.frames,
        use_real_yolo=args.real_yolo,
        device=args.device,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
