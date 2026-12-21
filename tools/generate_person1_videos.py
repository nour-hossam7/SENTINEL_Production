"""Generate annotated, sequential YOLO11n + ByteTrack videos for CITIC.

Track IDs are local ByteTrack labels, not verified real-world identities.
"""
from __future__ import annotations

import argparse
import importlib
import json
import math
import os
from pathlib import Path
import sys
import time
import uuid

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2


CAPTURES = ("capture1", "capture2", "capture3")
VIDEO_NAMES = ("HallSeg.mp4", "HallWide.mp4", "PC.mp4", "PF.mp4", "Showroom.mp4")
MODEL_PATH = ROOT / "models" / "yolo11n.pt"
TRACKER_PATH = ROOT / "configs" / "custom_bytetrack.yaml"


def _startup_smoke_check() -> None:
    """Import required project/runtime modules before starting a long batch."""
    for module_name in ("citic_core", "ultralytics", "yaml"):
        try:
            importlib.import_module(module_name)
        except ImportError as exc:
            raise RuntimeError(
                f"Required import '{module_name}' is unavailable. "
                f"Run the generator from the SENTINEL_Production checkout and "
                f"install its requirements. Details: {exc}"
            ) from exc


def expected_inputs(dataset_root: str | Path) -> list[tuple[str, Path]]:
    root = Path(dataset_root).expanduser().resolve()
    return [
        (f"{capture}/{name}", root / capture / name)
        for capture in CAPTURES
        for name in VIDEO_NAMES
    ]


def _load_detector(model_path: Path):
    from ultralytics import YOLO

    return YOLO(str(model_path))


def _make_tracker(detector, model_path: Path):
    from citic_core import Settings, YoloTracker

    settings = Settings(model=str(model_path), conf=0.25, imgsz=640, device="cpu", classes=[0])
    return YoloTracker(settings, shared_model=detector)


def _draw_annotation(frame, detections, *, source_id: str, frame_number: int,
                     fps: float, cv_module=cv2) -> None:
    height, width = frame.shape[:2]
    for detection in detections:
        x1, y1, x2, y2 = (int(round(value)) for value in detection["box"])
        x1, x2 = max(0, min(width - 1, x1)), max(0, min(width - 1, x2))
        y1, y2 = max(0, min(height - 1, y1)), max(0, min(height - 1, y2))
        if x2 <= x1 or y2 <= y1:
            continue
        confidence = float(detection.get("conf", 0.0))
        track_id = int(detection["id"])
        cv_module.rectangle(frame, (x1, y1), (x2, y2), (40, 220, 80), 2)
        cv_module.putText(
            frame, f"ID {track_id}  conf {confidence:.2f}",
            (x1, max(18, y1 - 6)), cv_module.FONT_HERSHEY_SIMPLEX,
            0.55, (40, 220, 80), 2,
        )
    label = f"{source_id} | frame {frame_number} | FPS {fps:.1f}"
    cv_module.putText(
        frame, label, (12, 26), cv_module.FONT_HERSHEY_SIMPLEX,
        0.65, (255, 255, 255), 2,
    )


def _verify_video(path: Path, *, expected_fps: float, expected_size: tuple[int, int],
                  expected_frames: int, capture_factory=None) -> dict:
    capture_factory = capture_factory or cv2.VideoCapture
    cap = capture_factory(str(path))
    try:
        if not cap.isOpened():
            raise RuntimeError("encoded output could not be reopened")
        actual_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        actual_width = int(round(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0))
        actual_height = int(round(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0))
        decoded_frames = 0
        while True:
            ok, _ = cap.read()
            if not ok:
                break
            decoded_frames += 1
        if decoded_frames != expected_frames:
            raise RuntimeError(
                f"decoded {decoded_frames} output frames; expected {expected_frames}"
            )
        if (actual_width, actual_height) != expected_size:
            raise RuntimeError(
                f"output resolution {(actual_width, actual_height)} differs from {expected_size}"
            )
        if not math.isclose(actual_fps, expected_fps, rel_tol=0.005, abs_tol=0.05):
            raise RuntimeError(
                f"output FPS {actual_fps:g} differs from source FPS {expected_fps:g}"
            )
        return {
            "decoded_frames": decoded_frames,
            "output_fps": actual_fps,
            "output_resolution": {"width": actual_width, "height": actual_height},
        }
    finally:
        cap.release()


def _process_video(source_id: str, input_path: Path, output_path: Path, tracker,
                   *, capture_factory=None, writer_factory=None,
                   progress_interval: int = 100, overwrite: bool = False,
                   progress_callback=None, transcode_h264: bool = False) -> dict:
    capture_factory = capture_factory or cv2.VideoCapture
    writer_factory = writer_factory or cv2.VideoWriter
    if progress_interval < 1:
        raise ValueError("progress_interval must be a positive integer")
    started = time.perf_counter()
    record = {
        "input_path": str(input_path), "output_path": str(output_path),
        "status": "processing", "original_fps": None, "original_resolution": None,
        "source_frame_count": None, "frames_processed": 0,
        "total_person_detections": 0, "unique_local_track_ids": [],
        "processing_seconds": None, "effective_fps": None,
        "errors": [], "warnings": [],
    }
    cap = writer = None
    partial_path = output_path.with_name(f".{output_path.stem}.{uuid.uuid4().hex}.partial.mp4")
    track_ids: set[int] = set()
    try:
        if not input_path.is_file():
            raise FileNotFoundError(f"input video is missing: {input_path}")
        if output_path.exists() and not overwrite:
            raise FileExistsError(f"refusing to overwrite existing generated video: {output_path}")
        cap = capture_factory(str(input_path))
        if not cap.isOpened():
            raise RuntimeError("input video could not be opened")
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        width = int(round(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0))
        height = int(round(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0))
        source_frames = int(round(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0))
        record["original_fps"] = fps if math.isfinite(fps) else None
        record["original_resolution"] = {"width": width, "height": height}
        record["source_frame_count"] = source_frames
        print(
            f"Source: {source_frames} frames | {fps:g} FPS | {width}x{height}",
            flush=True,
        )
        if progress_callback:
            progress_callback(record)
        if not math.isfinite(fps) or fps <= 0 or width <= 0 or height <= 0 or source_frames <= 0:
            raise ValueError("input video has invalid frame-count, FPS, or resolution metadata")
        ok, frame = cap.read()
        if not ok or frame is None or frame.size == 0:
            raise ValueError("input video is empty or its first frame cannot be decoded")
        if frame.shape[1] != width or frame.shape[0] != height:
            raise ValueError("decoded frame resolution differs from input metadata")

        output_path.parent.mkdir(parents=True, exist_ok=True)
        codec = cv2.VideoWriter_fourcc(*"mp4v")
        writer = writer_factory(str(partial_path), codec, fps, (width, height))
        if not writer.isOpened():
            raise RuntimeError("OpenCV could not initialize the MP4V output writer")

        previous_frame_start = None
        frame_number = 0
        while True:
            now = time.perf_counter()
            current_fps = 1.0 / (now - previous_frame_start) if previous_frame_start and now > previous_frame_start else 0.0
            frame_number += 1
            detections = tracker(frame)
            if detections is None:
                detections = []
            record["total_person_detections"] += len(detections)
            for detection in detections:
                track_ids.add(int(detection["id"]))
            _draw_annotation(
                frame, detections, source_id=source_id,
                frame_number=frame_number, fps=current_fps,
            )
            writer.write(frame)
            record["frames_processed"] = frame_number
            previous_frame_start = now
            if frame_number % progress_interval == 0:
                elapsed = time.perf_counter() - started
                percent = min(100.0, frame_number * 100.0 / source_frames)
                effective_fps = frame_number / elapsed if elapsed > 0 else 0.0
                print(
                    f"Progress {source_id}: {frame_number}/{source_frames} "
                    f"({percent:.1f}%) | elapsed {elapsed:.1f}s | "
                    f"effective {effective_fps:.2f} FPS",
                    flush=True,
                )
                if progress_callback:
                    progress_callback(record)
            ok, frame = cap.read()
            if not ok:
                break
            if frame is None or frame.size == 0:
                raise RuntimeError(f"decoded frame {frame_number + 1} is empty")
            if frame.shape[1] != width or frame.shape[0] != height:
                raise RuntimeError(f"frame {frame_number + 1} changes resolution mid-video")

        writer.release()
        writer = None
        cap.release()
        cap = None
        verification = _verify_video(
            partial_path, expected_fps=fps, expected_size=(width, height),
            expected_frames=record["frames_processed"], capture_factory=capture_factory,
        )
        if not partial_path.is_file() or partial_path.stat().st_size <= 0:
            raise RuntimeError("encoded output is missing or has zero size")
        if transcode_h264:
            from citic_core import _h264_if_possible
            record["h264_transcoded"] = _h264_if_possible(partial_path)
        os.replace(partial_path, output_path)
        record.update(verification)
        record["status"] = "success"
        if source_frames > 0 and source_frames != record["frames_processed"]:
            record["warnings"].append(
                f"source metadata reports {source_frames} frames; decoded {record['frames_processed']}"
            )
    except Exception as exc:
        record["status"] = "error"
        record["errors"].append(f"{type(exc).__name__}: {exc}")
    finally:
        if writer is not None:
            writer.release()
        if cap is not None:
            cap.release()
        if partial_path.exists():
            partial_path.unlink()
        record["unique_local_track_ids"] = sorted(track_ids)
        elapsed = time.perf_counter() - started
        record["processing_seconds"] = round(elapsed, 4)
        record["effective_fps"] = round(record["frames_processed"] / elapsed, 4) if elapsed > 0 else 0.0
        if progress_callback:
            progress_callback(record)
    return record


def _empty_video_record(source_id: str, input_path: Path, output_path: Path,
                        status: str = "pending") -> dict:
    return {
        "source_id": source_id,
        "input_path": str(input_path), "output_path": str(output_path),
        "status": status, "original_fps": None, "original_resolution": None,
        "source_frame_count": None, "frames_processed": 0,
        "total_person_detections": 0, "unique_local_track_ids": [],
        "processing_seconds": 0.0, "effective_fps": 0.0,
        "errors": [], "warnings": [],
    }


def _write_summary(output_root: Path, summary: dict) -> None:
    summary_path = output_root / "summary.json"
    temp_summary = output_root / f".summary.{uuid.uuid4().hex}.tmp"
    try:
        temp_summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        os.replace(temp_summary, summary_path)
    finally:
        temp_summary.unlink(missing_ok=True)


def _refresh_summary_counts(summary: dict) -> None:
    statuses = [item["status"] for item in summary["videos"]]
    summary["successful_videos"] = statuses.count("success")
    summary["failed_videos"] = sum(status in {"error", "interrupted"} for status in statuses)
    summary["pending_videos"] = statuses.count("pending")
    summary["processing_videos"] = statuses.count("processing")


def generate_all(dataset_root: str | Path = ROOT / "data" / "CITIC",
                 output_root: str | Path = ROOT / "outputs" / "videos",
                 model_path: str | Path = MODEL_PATH, *,
                 detector_factory=None, tracker_factory=None,
                 capture_factory=None, writer_factory=None,
                 progress_interval: int = 100, overwrite: bool = False,
                 transcode_h264: bool = False) -> dict:
    if progress_interval < 1:
        raise ValueError("progress_interval must be a positive integer")
    dataset_root = Path(dataset_root).expanduser().resolve()
    output_root = Path(output_root).expanduser().resolve()
    model_path = Path(model_path).expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    for capture in CAPTURES:
        (output_root / capture).mkdir(parents=True, exist_ok=True)

    expected = expected_inputs(dataset_root)
    records = [
        _empty_video_record(source_id, input_path, output_root / source_id)
        for source_id, input_path in expected
    ]
    summary = {
        "model_path": str(model_path),
        "tracker": "ByteTrack (configs/custom_bytetrack.yaml)",
        "device": "cpu",
        "confidence": 0.25,
        "classes": [0],
        "track_id_note": "Track IDs are local to each video/tracker and are not verified person identities.",
        "expected_videos": len(expected),
        "successful_videos": 0,
        "failed_videos": 0,
        "pending_videos": len(expected),
        "processing_videos": 0,
        "batch_status": "pending",
        "interrupted_video": None,
        "videos": records,
    }
    _write_summary(output_root, summary)

    model_error = None
    detector = None
    try:
        if detector_factory is None or tracker_factory is None:
            _startup_smoke_check()
        if not model_path.is_file():
            model_error = f"local YOLO weights not found: {model_path}"
        elif not TRACKER_PATH.is_file():
            model_error = f"ByteTrack configuration not found: {TRACKER_PATH}"
        elif detector_factory is None:
            detector = _load_detector(model_path)
        else:
            detector = detector_factory(model_path)
    except KeyboardInterrupt:
        summary["batch_status"] = "interrupted"
        summary["interruption_message"] = "Interrupted during startup before video processing."
        _write_summary(output_root, summary)
        print("Batch interrupted during startup; all videos remain pending.", flush=True)
        return summary
    except Exception as exc:
        model_error = f"startup or detector initialization failed: {type(exc).__name__}: {exc}"
        print(model_error, flush=True)

    summary["batch_status"] = "processing"
    _write_summary(output_root, summary)
    for index, (source_id, input_path) in enumerate(expected):
        record = records[index]
        output_path = output_root / source_id
        record["status"] = "processing"
        print(f"\nStarting [{index + 1}/15] {source_id}", flush=True)
        _refresh_summary_counts(summary)
        _write_summary(output_root, summary)

        def update_progress(snapshot):
            record.update(snapshot)

        try:
            if not input_path.is_file():
                raise FileNotFoundError(f"input video is missing: {input_path}")
            if model_error:
                raise RuntimeError(model_error)
            try:
                tracker = (
                    tracker_factory(detector, model_path)
                    if tracker_factory is not None
                    else _make_tracker(detector, model_path)
                )
            except Exception as exc:
                raise RuntimeError(f"tracker initialization failed: {type(exc).__name__}: {exc}") from exc
            result = _process_video(
                source_id, input_path, output_path, tracker,
                capture_factory=capture_factory, writer_factory=writer_factory,
                progress_interval=progress_interval, overwrite=overwrite,
                progress_callback=update_progress, transcode_h264=transcode_h264,
            )
            record.update(result)
        except KeyboardInterrupt:
            if record["status"] != "success":
                record["status"] = "interrupted"
                record["errors"].append("KeyboardInterrupt: interrupted by user")
            summary["batch_status"] = "interrupted"
            summary["interrupted_video"] = source_id
            _refresh_summary_counts(summary)
            _write_summary(output_root, summary)
            print(
                f"Interrupted during {source_id}; completed outputs are preserved and "
                "remaining videos are pending.", flush=True,
            )
            break
        except Exception as exc:
            record["status"] = "error"
            record["errors"].append(f"{type(exc).__name__}: {exc}")

        _refresh_summary_counts(summary)
        _write_summary(output_root, summary)
        print(
            f"Finished [{index + 1}/15] {source_id}: {record['status']} | "
            f"{record['frames_processed']}/{record.get('source_frame_count') or 0} frames | "
            f"elapsed {record['processing_seconds']}s | "
            f"effective {record['effective_fps']} FPS",
            flush=True,
        )

    if summary["batch_status"] != "interrupted":
        summary["batch_status"] = "success" if summary["failed_videos"] == 0 else "completed_with_errors"
    _refresh_summary_counts(summary)
    _write_summary(output_root, summary)
    print(
        f"Batch {summary['batch_status']}: {summary['successful_videos']}/15 succeeded; "
        f"summary: {output_root / 'summary.json'}",
        flush=True,
    )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=ROOT / "data" / "CITIC")
    parser.add_argument("--output-root", type=Path, default=ROOT / "outputs" / "videos")
    parser.add_argument("--model", type=Path, default=MODEL_PATH)
    parser.add_argument("--progress-interval", type=int, default=100)
    parser.add_argument("--overwrite", action="store_true", help="Replace existing outputs after successful validation")
    parser.add_argument("--h264", action="store_true", help="Transcode finished videos to browser-compatible H.264 using imageio-ffmpeg")
    args = parser.parse_args()
    summary = generate_all(
        args.dataset_root, args.output_root, args.model,
        progress_interval=args.progress_interval, overwrite=args.overwrite,
        transcode_h264=args.h264,
    )
    return 0 if summary["failed_videos"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
