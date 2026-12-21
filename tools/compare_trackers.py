"""Compare ByteTrack and BoT-SORT on identical YOLO detections and frames.

This reports operational/observable track behavior only. It cannot score
identity continuity without labeled image-space identity ground truth.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import cv2
import torch
import yaml


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from video_processing.evaluation import (
    compute_file_sha256,
    evaluate_single_camera_tracking,
    load_mot2d_annotations,
)

MODEL_PATH = ROOT / "models" / "yolo11n.pt"
BYTE_CONFIG = ROOT / "configs" / "custom_bytetrack.yaml"
BOT_CONFIG = ROOT / "configs" / "custom_botsort.yaml"
DEFAULT_VIDEO = ROOT / "data" / "CITIC" / "capture1" / "HallWide.mp4"
OUTPUT_DIR = ROOT / "outputs" / "person1" / "tracking"


def _read_tracker_config(path: Path) -> dict:
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError(f"Invalid tracker YAML: {path}")
    return config


def _track_ids(rows) -> list[int]:
    return sorted({int(row[4]) for row in rows}) if len(rows) else []


def _rows_to_frame_preds(rows) -> list[dict]:
    if rows is None or len(rows) == 0:
        return []
    return [
        {"id": int(r[4]), "box": [float(r[0]), float(r[1]), float(r[2]), float(r[3])]}
        for r in rows
    ]


def _id_summary(per_id: dict[int, list[int]]) -> list[dict]:
    result = []
    for track_id, frames in sorted(per_id.items()):
        gaps = [b - a - 1 for a, b in zip(frames, frames[1:])]
        result.append({
            "track_id": track_id,
            "first_frame": frames[0],
            "last_frame": frames[-1],
            "frames_detected": len(frames),
            "max_missing_frames_between_observations": max(gaps, default=0),
        })
    return result


def compare(video: Path, max_frames: int, device: str, *, gt_mot_path: Path | None = None) -> Path:
    from ultralytics import YOLO
    from ultralytics.trackers.bot_sort import BOTSORT
    from ultralytics.trackers.byte_tracker import BYTETracker

    try:
        import psutil
        process = psutil.Process()
    except ImportError:
        psutil = None
        process = None

    for path in (video, MODEL_PATH, BYTE_CONFIG, BOT_CONFIG):
        if not path.is_file():
            raise FileNotFoundError(f"Required local file not found: {path}")
    if max_frames < 0:
        raise ValueError("max_frames must be nonnegative; zero means through EOF.")
    if device == "auto":
        detector_device: str | int = 0 if torch.cuda.is_available() else "cpu"
    elif device == "0":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA device 0 was requested but CUDA is unavailable.")
        detector_device = 0
    else:
        detector_device = "cpu"
    encoder_device = torch.device("cuda:0" if detector_device == 0 else "cpu")

    loaded_gt = None
    gt_error = None
    if gt_mot_path is not None:
        try:
            loaded_gt = load_mot2d_annotations(gt_mot_path)
        except ValueError as exc:
            gt_error = str(exc)

    byte_cfg = _read_tracker_config(BYTE_CONFIG)
    bot_cfg = _read_tracker_config(BOT_CONFIG)
    if byte_cfg.get("tracker_type") != "bytetrack" or bot_cfg.get("tracker_type") != "botsort":
        raise ValueError("Tracker YAML files must select bytetrack and botsort respectively.")
    byte_tracker = BYTETracker(args=SimpleNamespace(**byte_cfg))
    bot_cfg["device"] = encoder_device
    bot_cfg["model"] = str(MODEL_PATH)
    bot_tracker = BOTSORT(args=SimpleNamespace(**bot_cfg))
    if bot_tracker.encoder is None:
        raise RuntimeError("BoT-SORT ReID encoder did not initialize; comparison aborted.")

    model_sha256 = compute_file_sha256(MODEL_PATH) if MODEL_PATH.stat().st_size > 0 else None
    model = YOLO(str(MODEL_PATH))
    rss_after_model = process.memory_info().rss if process else None
    rss_peak = rss_after_model
    if detector_device == 0 and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"Could not open video: {video}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    frame_csv = OUTPUT_DIR / f"tracker_comparison_frames_{stamp}.csv"
    summary_path = OUTPUT_DIR / f"tracker_comparison_summary_{stamp}.json"
    byte_history: dict[int, list[int]] = {}
    bot_history: dict[int, list[int]] = {}
    byte_preds_by_frame: dict[int, list[dict]] = {}
    bot_preds_by_frame: dict[int, list[dict]] = {}
    frame_count = detection_total = 0
    inference_seconds = byte_seconds = bot_seconds = decode_seconds = 0.0
    inference_cpu_seconds = byte_cpu_seconds = bot_cpu_seconds = 0.0
    wall_start = time.perf_counter()
    cpu_start = process.cpu_times() if process else None
    source_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)

    try:
        with frame_csv.open("w", newline="", encoding="utf-8") as csv_file:
            writer = csv.DictWriter(
                csv_file,
                fieldnames=("frame", "nominal_video_time_sec", "detections", "bytetrack_ids", "botsort_ids"),
            )
            writer.writeheader()
            while max_frames == 0 or frame_count < max_frames:
                started = time.perf_counter()
                ok, frame = cap.read()
                decode_seconds += time.perf_counter() - started
                if not ok:
                    break
                frame_number = frame_count + 1
                started = time.perf_counter()
                cpu_before = process.cpu_times() if process else None
                detections = model.predict(
                    source=frame, classes=[0], conf=0.25, imgsz=640,
                    device=detector_device, verbose=False,
                )[0].boxes
                # Ultralytics 8.4.235 trackers use NumPy association masks;
                # pass the same CPU Boxes object to both tracker instances.
                if detections is not None:
                    detections = detections.cpu()
                inference_seconds += time.perf_counter() - started
                if process:
                    cpu_after = process.cpu_times()
                    inference_cpu_seconds += (cpu_after.user + cpu_after.system) - (cpu_before.user + cpu_before.system)
                detection_total += len(detections) if detections is not None else 0

                started = time.perf_counter()
                cpu_before = process.cpu_times() if process else None
                byte_rows = byte_tracker.update(detections, frame)
                byte_seconds += time.perf_counter() - started
                if process:
                    cpu_after = process.cpu_times()
                    byte_cpu_seconds += (cpu_after.user + cpu_after.system) - (cpu_before.user + cpu_before.system)
                started = time.perf_counter()
                cpu_before = process.cpu_times() if process else None
                bot_rows = bot_tracker.update(detections, frame)
                bot_seconds += time.perf_counter() - started
                if process:
                    cpu_after = process.cpu_times()
                    bot_cpu_seconds += (cpu_after.user + cpu_after.system) - (cpu_before.user + cpu_before.system)

                byte_ids = _track_ids(byte_rows)
                bot_ids = _track_ids(bot_rows)
                if loaded_gt is not None:
                    byte_preds_by_frame[frame_number] = _rows_to_frame_preds(byte_rows)
                    bot_preds_by_frame[frame_number] = _rows_to_frame_preds(bot_rows)
                for track_id in byte_ids:
                    byte_history.setdefault(track_id, []).append(frame_number)
                for track_id in bot_ids:
                    bot_history.setdefault(track_id, []).append(frame_number)
                writer.writerow({
                    "frame": frame_number,
                    "nominal_video_time_sec": round((frame_number - 1) / source_fps, 4) if source_fps > 0 else None,
                    "detections": len(detections) if detections is not None else 0,
                    "bytetrack_ids": ";".join(map(str, byte_ids)),
                    "botsort_ids": ";".join(map(str, bot_ids)),
                })
                frame_count += 1
                if process:
                    rss_peak = max(rss_peak or 0, process.memory_info().rss)
            csv_file.flush()
    finally:
        cap.release()

    elapsed = time.perf_counter() - wall_start
    cpu_end = process.cpu_times() if process else None
    process_cpu_seconds = (
        (cpu_end.user + cpu_end.system) - (cpu_start.user + cpu_start.system)
        if process and cpu_start and cpu_end else None
    )
    accuracy_metrics = None
    if loaded_gt is not None:
        scoped_gt = {
            fid: loaded_gt["frames"].get(fid, [])
            for fid in range(1, frame_count + 1)
        }
        accuracy_metrics = {
            "gt_path": str(gt_mot_path),
            "bytetrack": evaluate_single_camera_tracking(byte_preds_by_frame, scoped_gt),
            "botsort": evaluate_single_camera_tracking(bot_preds_by_frame, scoped_gt),
        }

    summary = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "video": str(video),
        "weights": str(MODEL_PATH),
        "model_sha256": model_sha256,
        "device": str(detector_device),
        "classes": [0],
        "confidence": 0.25,
        "frames_processed": frame_count,
        "detections": detection_total,
        "shared_detector_inference_seconds": round(inference_seconds, 4),
        "video_decode_seconds": round(decode_seconds, 4),
        "wall_seconds_for_both_trackers": round(elapsed, 4),
        "byte_tracker_update_seconds": round(byte_seconds, 4),
        "botsort_update_seconds_including_explicit_encoder": round(bot_seconds, 4),
        "process_cpu_seconds_total": round(process_cpu_seconds, 4) if process_cpu_seconds is not None else None,
        "average_cpu_cores_used": round(process_cpu_seconds / elapsed, 3)
        if process_cpu_seconds is not None and elapsed > 0 else None,
        "inference_process_cpu_seconds": round(inference_cpu_seconds, 4) if process else None,
        "byte_tracker_process_cpu_seconds": round(byte_cpu_seconds, 4) if process else None,
        "botsort_process_cpu_seconds_including_encoder": round(bot_cpu_seconds, 4) if process else None,
        "rss_after_tracker_and_detector_load_bytes": rss_after_model,
        "rss_peak_sampled_bytes": rss_peak,
        "gpu_peak_allocated_bytes": int(torch.cuda.max_memory_allocated())
        if detector_device == 0 and torch.cuda.is_available() else None,
        "estimated_bytetrack_pipeline_fps": round(
            frame_count / (decode_seconds + inference_seconds + byte_seconds), 3
        ) if decode_seconds + inference_seconds + byte_seconds else None,
        "estimated_botsort_pipeline_fps": round(
            frame_count / (decode_seconds + inference_seconds + bot_seconds), 3
        ) if decode_seconds + inference_seconds + bot_seconds else None,
        "bytetrack_unique_local_ids": len(byte_history),
        "botsort_unique_local_ids": len(bot_history),
        "bytetrack_track_observations": _id_summary(byte_history),
        "botsort_track_observations": _id_summary(bot_history),
        "appearance_encoder": "YOLO11n generic detector embeddings; not person-ReID-trained",
        "accuracy_metrics": accuracy_metrics,
        "accuracy_metric_limitation": (
            None
            if accuracy_metrics is not None
            else (
                gt_error
                or "No image-space identity labels are available. ID switches, IDF1, HOTA, MOTA, false associations, "
                "and missed identities cannot be calculated from world-position-only CITIC ground truth."
            )
        ),
        "resource_measurement_note": (
            "Process CPU time is measured for the combined runner and separately around detector/tracker calls. "
            "RSS peak is sampled after frames, so brief between-frame peaks may be missed. GPU peak is PyTorch "
            "allocated memory and excludes some CUDA context/driver allocations."
        ),
        "frames_csv": str(frame_csv),
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Summary: {summary_path}")
    return summary_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, default=DEFAULT_VIDEO)
    parser.add_argument("--gt-mot", type=Path, default=None, help="Optional 2D image-space MOTChallenge GT file.")
    parser.add_argument("--max-frames", type=int, default=300, help="0 processes to EOF.")
    parser.add_argument("--device", choices=("auto", "cpu", "0"), default="auto")
    args = parser.parse_args()
    video = args.video if args.video.is_absolute() else (Path.cwd() / args.video).resolve()
    gt_mot = (
        (args.gt_mot if args.gt_mot.is_absolute() else (Path.cwd() / args.gt_mot).resolve())
        if args.gt_mot
        else None
    )
    compare(video, args.max_frames, args.device, gt_mot_path=gt_mot)


if __name__ == "__main__":
    main()
