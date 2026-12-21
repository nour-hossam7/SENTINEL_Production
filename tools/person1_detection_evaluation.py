"""Operational YOLO11 person-detection evaluation on local approved videos.

The bundled CITIC MOT files contain world positions rather than image boxes,
so this tool reports runtime and confidence distributions, not precision/recall.
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from video_processing.evaluation import (
    compute_file_sha256,
    evaluate_detections,
    load_annotations_auto,
)

MODEL = ROOT / "models" / "yolo11n.pt"
DEFAULT_VIDEOS = sorted((ROOT / "data" / "CITIC" / "capture1").glob("*.mp4"))
OUTPUT_DIR = ROOT / "outputs" / "person1" / "detection"


def choose_device(requested: str) -> str | int:
    import torch

    if requested == "auto":
        return 0 if torch.cuda.is_available() else "cpu"
    if requested == "0":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA device 0 was requested but CUDA is unavailable.")
        return 0
    return "cpu"


def percentile(values: list[float], fraction: float) -> float | None:
    return float(np.percentile(values, fraction)) if values else None


def evaluate(
    videos: list[Path],
    max_frames: int,
    stride: int,
    device: str,
    start_frame: int = 1,
    *,
    conf: float = 0.25,
    iou: float = 0.7,
    imgsz: int = 640,
    annotations_path: Path | None = None,
) -> Path:
    from ultralytics import YOLO

    if not MODEL.is_file():
        raise FileNotFoundError(f"Local YOLO weights not found: {MODEL}")
    for video in videos:
        if not video.is_file():
            raise FileNotFoundError(f"Input video not found: {video}")
    if max_frames < 0 or stride < 1:
        raise ValueError("max_frames must be nonnegative and stride must be positive.")
    if start_frame < 1:
        raise ValueError("start_frame must be a 1-based positive frame number.")

    loaded_gt = None
    gt_error = None
    if annotations_path is not None:
        try:
            loaded_gt = load_annotations_auto(annotations_path)
        except ValueError as exc:
            gt_error = str(exc)

    selected_device = choose_device(device)
    model_sha256 = compute_file_sha256(MODEL) if MODEL.stat().st_size > 0 else None
    model = YOLO(str(MODEL))  # A local file is checked first; no implicit model download.
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    run_stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    frames_path = OUTPUT_DIR / f"detection_frames_{run_stamp}.csv"
    summary_path = OUTPUT_DIR / f"detection_summary_{run_stamp}.json"
    rows = []
    all_confidences: list[float] = []
    all_latencies: list[float] = []
    predictions_by_frame: dict[int, list[dict]] = {}
    total_frames = 0
    total_inference = 0.0
    wall_start = time.perf_counter()

    with frames_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=("video", "frame", "nominal_video_time_sec", "persons", "mean_confidence", "inference_sec"),
        )
        writer.writeheader()
        for video in videos:
            cap = cv2.VideoCapture(str(video))
            if not cap.isOpened():
                cap.release()
                raise RuntimeError(f"Could not open input video: {video}")
            source_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            source_frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if start_frame > source_frame_count:
                cap.release()
                raise ValueError(
                    f"start_frame {start_frame} exceeds video frame count "
                    f"{source_frame_count}: {video}"
                )
            cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame - 1)
            frame_index = start_frame - 1
            video_frames = 0
            video_detections = 0
            video_inference = 0.0
            confidences: list[float] = []
            first_processed_frame: int | None = None
            last_processed_frame: int | None = None
            try:
                while max_frames == 0 or video_frames < max_frames:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    current_index = frame_index
                    frame_index += 1
                    if (current_index - (start_frame - 1)) % stride:
                        continue
                    started = time.perf_counter()
                    result = model.predict(
                        source=frame, classes=[0], conf=conf, iou=iou, imgsz=imgsz,
                        device=selected_device, verbose=False,
                    )[0]
                    elapsed = time.perf_counter() - started
                    boxes = result.boxes
                    scores = boxes.conf.float().cpu().tolist() if boxes is not None and len(boxes) else []
                    xyxy_rows = (
                        boxes.xyxy.float().cpu().tolist()
                        if (boxes is not None and len(boxes) and hasattr(boxes, "xyxy"))
                        else []
                    )
                    count = len(scores)
                    timestamp = current_index / source_fps if source_fps > 0 else None
                    actual_frame_number = current_index + 1
                    if loaded_gt is not None and len(videos) == 1:
                        predictions_by_frame[actual_frame_number] = [
                            {"box": box, "conf": float(sc)}
                            for box, sc in zip(xyxy_rows, scores)
                        ]
                    writer.writerow({
                        "video": str(video.relative_to(ROOT)) if video.is_relative_to(ROOT) else str(video),
                        "frame": actual_frame_number,
                        "nominal_video_time_sec": None if timestamp is None else round(timestamp, 4),
                        "persons": count,
                        "mean_confidence": round(statistics.mean(scores), 5) if scores else None,
                        "inference_sec": round(elapsed, 6),
                    })
                    if first_processed_frame is None:
                        first_processed_frame = actual_frame_number
                    last_processed_frame = actual_frame_number
                    confidences.extend(float(score) for score in scores)
                    all_latencies.append(elapsed)
                    video_frames += 1
                    video_detections += count
                    video_inference += elapsed
                    total_frames += 1
                    total_inference += elapsed
                file.flush()
            finally:
                cap.release()
            rows.append({
                "video": str(video.relative_to(ROOT)) if video.is_relative_to(ROOT) else str(video),
                "start_frame": start_frame,
                "first_processed_frame": first_processed_frame,
                "last_processed_frame": last_processed_frame,
                "processed_frames": video_frames,
                "person_detections": video_detections,
                "detections_per_frame": video_detections / video_frames if video_frames else None,
                "inference_seconds": round(video_inference, 4),
                "inference_fps": round(video_frames / video_inference, 3) if video_inference else None,
                "confidence_min": min(confidences) if confidences else None,
                "confidence_median": percentile(confidences, 50),
                "confidence_p90": percentile(confidences, 90),
                "confidence_max": max(confidences) if confidences else None,
            })
            all_confidences.extend(confidences)

    elapsed_all = time.perf_counter() - wall_start
    accuracy_metrics = None
    if loaded_gt is not None and len(videos) == 1:
        scoped_gt = {
            fid: loaded_gt["frames"].get(fid, [])
            for fid in predictions_by_frame
        }
        accuracy_metrics = evaluate_detections(
            predictions_by_frame,
            scoped_gt,
            latencies_sec=all_latencies,
        )

    summary = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "model": str(MODEL),
        "model_sha256": model_sha256,
        "device": str(selected_device),
        "class_ids": [0],
        "confidence_threshold": conf,
        "iou_threshold": iou,
        "image_size": imgsz,
        "dataset_info": {
            "videos": [str(v) for v in videos],
            "annotations_path": str(annotations_path) if annotations_path else None,
            "annotations_format": loaded_gt["format"] if loaded_gt else None,
            "annotations_boxes": loaded_gt["num_boxes"] if loaded_gt else 0,
        },
        "start_frame": start_frame,
        "first_processed_frame": min(
            (row["first_processed_frame"] for row in rows if row["first_processed_frame"] is not None),
            default=None,
        ),
        "last_processed_frame": max(
            (row["last_processed_frame"] for row in rows if row["last_processed_frame"] is not None),
            default=None,
        ),
        "stride": stride,
        "max_frames_per_video": max_frames,
        "processed_frames": total_frames,
        "person_detections": sum(row["person_detections"] for row in rows),
        "inference_seconds": round(total_inference, 4),
        "inference_fps": round(total_frames / total_inference, 3) if total_inference else None,
        "inference_latency_ms": {
            "mean": round(statistics.mean(all_latencies) * 1000.0, 3) if all_latencies else None,
            "median": round(percentile(all_latencies, 50) * 1000.0, 3) if all_latencies else None,
            "p95": round(percentile(all_latencies, 95) * 1000.0, 3) if all_latencies else None,
        },
        "end_to_end_processing_fps": round(total_frames / elapsed_all, 3) if elapsed_all else None,
        "confidence_min": min(all_confidences) if all_confidences else None,
        "confidence_median": percentile(all_confidences, 50),
        "confidence_p90": percentile(all_confidences, 90),
        "confidence_max": max(all_confidences) if all_confidences else None,
        "accuracy_metrics": accuracy_metrics,
        "precision_recall_f1": (
            {
                "precision": accuracy_metrics["precision"],
                "recall": accuracy_metrics["recall"],
                "f1": accuracy_metrics["f1"],
                "map_50": accuracy_metrics["map_50"],
                "map_50_95": accuracy_metrics["map_50_95"],
            }
            if accuracy_metrics is not None else None
        ),
        "false_positives_false_negatives": (
            {
                "tp": accuracy_metrics["tp"],
                "fp": accuracy_metrics["fp"],
                "fn": accuracy_metrics["fn"],
                "fpr_per_frame": accuracy_metrics["false_positive_rate_per_frame"],
                "fnr": accuracy_metrics["false_negative_rate"],
            }
            if accuracy_metrics is not None else None
        ),
        "accuracy_metric_limitation": (
            None
            if accuracy_metrics is not None
            else (
                gt_error
                or "Bundled CITIC annotations provide world positions, not image bounding boxes/person detection labels. "
                "No precision, recall, F1, mAP, false-positive or false-negative values can be calculated without 2D image-space GT."
            )
        ),
        "per_video": rows,
        "frames_csv": str(frames_path),
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Summary: {summary_path}")
    return summary_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", action="append", type=Path, help="Approved local video; repeat to add sources.")
    parser.add_argument("--annotations", type=Path, default=None, help="Optional 2D image-space COCO JSON or MOT2D GT file (single-video mode).")
    parser.add_argument("--max-frames", type=int, default=300, help="Sampled frames per video; 0 processes to EOF.")
    parser.add_argument("--stride", type=int, default=1, help="Process every Nth decoded frame.")
    parser.add_argument("--start-frame", type=int, default=1, help="1-based first video frame to sample from.")
    parser.add_argument("--conf", type=float, default=0.25, help="Detection confidence threshold.")
    parser.add_argument("--iou", type=float, default=0.7, help="NMS IoU threshold.")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size.")
    parser.add_argument("--device", choices=("auto", "cpu", "0"), default="auto")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    inputs = [p if p.is_absolute() else (Path.cwd() / p).resolve() for p in args.video] if args.video else DEFAULT_VIDEOS
    if not inputs:
        raise FileNotFoundError("No default capture1 MP4 videos were found; pass --video.")
    ann = (
        (args.annotations if args.annotations.is_absolute() else (Path.cwd() / args.annotations).resolve())
        if args.annotations
        else None
    )
    evaluate(
        inputs,
        args.max_frames,
        args.stride,
        args.device,
        args.start_frame,
        conf=args.conf,
        iou=args.iou,
        imgsz=args.imgsz,
        annotations_path=ann,
    )


if __name__ == "__main__":
    main()
