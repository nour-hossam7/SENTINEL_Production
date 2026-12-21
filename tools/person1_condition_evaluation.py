"""Controlled challenging-condition stress evaluation for Person 1 YOLO11n + ByteTrack.

Evaluates real local YOLO11n + ByteTrack on approved local video footage under
repeatable visual degradations (low light, bright glare, blur/low-JPEG quality,
small/distant scale, and temporary partial occlusion).

Operational metrics only: because CITIC MOT15 files contain world positions
rather than camera image bounding boxes or identity labels, this script reports
relative retention vs. the unmodified baseline, confidence distributions, track
ID continuity, and runtime throughput — never fabricated precision/recall/IDF1.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2
import numpy as np

from citic_core import Settings, YoloTracker


MODEL_PATH = ROOT / "models" / "yolo11n.pt"
DEFAULT_VIDEO = ROOT / "data" / "CITIC" / "capture1" / "HallWide.mp4"
OUTPUT_DIR = ROOT / "outputs" / "person1" / "conditions"


def transform_frame(frame: np.ndarray, condition: str, local_index: int) -> np.ndarray:
    """Apply a deterministic visual degradation to test detector/tracker resilience."""
    if condition == "baseline":
        return frame
    if condition == "low_light":
        return cv2.convertScaleAbs(frame, alpha=0.45, beta=-15)
    if condition == "bright_glare":
        return cv2.convertScaleAbs(frame, alpha=1.45, beta=35)
    if condition == "low_quality_blur_jpeg":
        blurred = cv2.GaussianBlur(frame, (5, 5), 1.2)
        ok, encoded = cv2.imencode(".jpg", blurred, [int(cv2.IMWRITE_JPEG_QUALITY), 25])
        if ok:
            decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
            if decoded is not None:
                return decoded
        return blurred
    if condition == "small_distant_scale":
        h, w = frame.shape[:2]
        small = cv2.resize(frame, (max(1, w // 2), max(1, h // 2)), interpolation=cv2.INTER_AREA)
        canvas = np.zeros_like(frame)
        y0 = (h - small.shape[0]) // 2
        x0 = (w - small.shape[1]) // 2
        canvas[y0:y0 + small.shape[0], x0:x0 + small.shape[1]] = small
        return canvas
    if condition == "partial_occlusion":
        out = frame.copy()
        h, w = out.shape[:2]
        # Occlude the central vertical strip during frames 35..54 of the window.
        if 35 <= local_index < 55:
            cv2.rectangle(out, (int(w * 0.35), int(h * 0.15)), (int(w * 0.65), int(h * 0.90)), (25, 25, 25), -1)
        return out
    raise ValueError(f"Unknown condition: {condition}")


CONDITIONS = (
    "baseline",
    "low_light",
    "bright_glare",
    "low_quality_blur_jpeg",
    "small_distant_scale",
    "partial_occlusion",
)


def run_condition_evaluation(
    video: Path = DEFAULT_VIDEO,
    *,
    start_frame: int = 171,
    num_frames: int = 120,
    conf: float = 0.25,
    device: str = "auto",
    conditions: tuple[str, ...] = CONDITIONS,
    output_dir: Path = OUTPUT_DIR,
) -> Path:
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Local YOLO weights not found: {MODEL_PATH}")
    if not video.is_file():
        raise FileNotFoundError(f"Input video not found: {video}")
    if start_frame < 1 or num_frames < 1:
        raise ValueError("start_frame and num_frames must be positive integers.")

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"Could not open input video: {video}")
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame - 1)
        frames = []
        for _ in range(num_frames):
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            frames.append(frame)
    finally:
        cap.release()

    if not frames:
        raise RuntimeError(f"No frames decoded from {video} starting at frame {start_frame}")

    shared_model = None
    results_by_condition = {}
    baseline_dets = None

    for condition in conditions:
        cfg = Settings(model=str(MODEL_PATH), conf=conf, imgsz=640, stride=1, device=device, classes=[0])
        tracker = YoloTracker(cfg, shared_model=shared_model)
        if shared_model is None:
            shared_model = tracker.model

        confs: list[float] = []
        id_frames: dict[int, list[int]] = {}
        frames_with_tracks = 0
        total_tracked = 0
        started = time.perf_counter()

        for local_idx, raw_frame in enumerate(frames):
            degraded = transform_frame(raw_frame, condition, local_idx)
            dets = tracker(degraded)
            if dets:
                frames_with_tracks += 1
            total_tracked += len(dets)
            for det in dets:
                confs.append(float(det["conf"]))
                id_frames.setdefault(int(det["id"]), []).append(start_frame + local_idx)

        elapsed = time.perf_counter() - started
        perf = tracker.get_performance_statistics()
        if condition == "baseline":
            baseline_dets = total_tracked

        longest_span = max((len(v) for v in id_frames.values()), default=0)
        max_bridged_gap = 0
        for seen in id_frames.values():
            gaps = [b - a - 1 for a, b in zip(seen, seen[1:])]
            if gaps:
                max_bridged_gap = max(max_bridged_gap, max(gaps))

        retention = (
            round(total_tracked / baseline_dets, 4)
            if baseline_dets and baseline_dets > 0
            else None
        )
        results_by_condition[condition] = {
            "frames_evaluated": len(frames),
            "frames_with_tracks": frames_with_tracks,
            "total_tracked_detections": total_tracked,
            "retention_vs_baseline": retention,
            "unique_local_track_ids": len(id_frames),
            "track_ids": sorted(id_frames.keys()),
            "longest_track_frames": longest_span,
            "max_bridged_gap_frames": max_bridged_gap,
            "confidence_min": round(min(confs), 4) if confs else None,
            "confidence_median": round(statistics.median(confs), 4) if confs else None,
            "confidence_mean": round(statistics.mean(confs), 4) if confs else None,
            "confidence_max": round(max(confs), 4) if confs else None,
            "raw_detections": perf["raw_detections"],
            "duplicate_filter_removed": perf["removed_detections"],
            "inference_fps": perf["inference_fps"],
            "end_to_end_fps": round(len(frames) / elapsed, 3) if elapsed > 0 else None,
            "inference_failures": perf["inference_failures"],
            "tracking_failures": perf["tracking_failures"],
        }

    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    report_path = output_dir / f"condition_eval_{stamp}.json"
    payload = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "video": str(video),
        "model": str(MODEL_PATH),
        "device": device,
        "confidence_threshold": conf,
        "start_frame": start_frame,
        "frames_evaluated": len(frames),
        "conditions": results_by_condition,
        "limitation": (
            "Synthetic visual stress transforms on real CITIC video. Reports relative detection/tracking "
            "retention and confidence stability; does not replace image-space labeled mAP/IDF1/HOTA."
        ),
    }
    report_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    print(f"Condition evaluation saved: {report_path}")
    return report_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, default=DEFAULT_VIDEO)
    parser.add_argument("--start-frame", type=int, default=171)
    parser.add_argument("--frames", type=int, default=120)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--device", choices=("auto", "cpu", "0"), default="auto")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    video = args.video if args.video.is_absolute() else (Path.cwd() / args.video).resolve()
    run_condition_evaluation(
        video=video,
        start_frame=args.start_frame,
        num_frames=args.frames,
        conf=args.conf,
        device=args.device,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
