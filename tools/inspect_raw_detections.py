"""Save raw YOLO person detections for selected frames of a local video."""

from __future__ import annotations

import argparse
import csv
import hashlib
import re
from pathlib import Path
from typing import Callable

import cv2
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models" / "yolo11n.pt"
OUTPUT_ROOT = ROOT / "outputs" / "raw_detection_inspection"
DEFAULT_FRAMES = [1, 100, 300, 500]
CSV_FIELDS = ["frame", "detection_number", "x1", "y1", "x2", "y2", "confidence"]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Inspect raw YOLO person detections on selected video frames."
    )
    parser.add_argument("--video", required=True, type=Path, help="Input video path")
    parser.add_argument(
        "--frames", nargs="+", type=int, default=DEFAULT_FRAMES.copy(),
        help="1-based frame numbers to inspect (default: 1 100 300 500)",
    )
    parser.add_argument("--conf", type=float, default=0.25, help="Detection confidence threshold")
    parser.add_argument(
        "--device", choices=("auto", "cpu", "0"), default="cpu",
        help="Inference device; auto selects CUDA when available",
    )
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size")
    return parser


def _inference_device(selected: str) -> str | int:
    if selected == "auto":
        try:
            import torch

            return 0 if torch.cuda.is_available() else "cpu"
        except ImportError:
            return "cpu"
    return 0 if selected == "0" else selected


def _output_directory(video: Path) -> Path:
    resolved = video.resolve()
    safe_stem = re.sub(r"[^A-Za-z0-9._-]+", "_", resolved.stem).strip("._") or "video"
    path_hash = hashlib.sha256(str(resolved).casefold().encode("utf-8")).hexdigest()[:10]
    return OUTPUT_ROOT / f"{safe_stem}_{path_hash}"


def inspect_video(
    video: Path,
    frames: list[int],
    confidence: float = 0.25,
    device: str = "cpu",
    image_size: int = 640,
    *,
    model_factory: Callable[[str], object] | None = None,
    capture_factory: Callable[[str], object] | None = None,
    image_writer: Callable[[str, object], bool] | None = None,
) -> tuple[Path, dict[int, int], int]:
    video = video.expanduser().resolve()
    if not video.is_file():
        raise FileNotFoundError(f"Input video not found: {video}")
    if not MODEL.is_file():
        raise FileNotFoundError(f"Local YOLO weights not found: {MODEL.resolve()}")
    if not frames:
        raise ValueError("At least one frame number must be provided")
    if any(frame < 1 for frame in frames):
        raise ValueError("Frame numbers are 1-based and must be positive")
    if not 0.0 <= confidence <= 1.0:
        raise ValueError("Confidence must be between 0 and 1")
    if image_size < 1:
        raise ValueError("Image size must be positive")

    capture = (capture_factory or cv2.VideoCapture)(str(video))
    try:
        if not capture.isOpened():
            raise RuntimeError(f"Cannot open video: {video}")
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        invalid = [frame for frame in frames if frame > frame_count]
        if invalid:
            raise ValueError(
                f"Requested frame(s) {invalid} exceed video frame count {frame_count}: {video}"
            )

        model = (model_factory or YOLO)(str(MODEL))
        output_dir = _output_directory(video)
        output_dir.mkdir(parents=True, exist_ok=True)
        write_image = image_writer or cv2.imwrite
        rows: list[dict[str, int | float]] = []
        counts: dict[int, int] = {}

        for frame_number in frames:
            capture.set(cv2.CAP_PROP_POS_FRAMES, frame_number - 1)
            success, frame = capture.read()
            if not success:
                raise RuntimeError(f"Could not decode requested frame {frame_number} from {video}")
            result = model.predict(
                source=frame,
                classes=[0],
                conf=confidence,
                imgsz=image_size,
                device=_inference_device(device),
                verbose=False,
            )[0]
            boxes = result.boxes
            coordinates = boxes.xyxy.cpu().tolist() if boxes is not None else []
            scores = boxes.conf.cpu().tolist() if boxes is not None else []
            counts[frame_number] = len(coordinates)

            for detection_number, (box, score) in enumerate(zip(coordinates, scores), start=1):
                x1, y1, x2, y2 = box
                rows.append({
                    "frame": frame_number,
                    "detection_number": detection_number,
                    "x1": round(x1, 2),
                    "y1": round(y1, 2),
                    "x2": round(x2, 2),
                    "y2": round(y2, 2),
                    "confidence": round(score, 4),
                })

            annotated = result.plot()
            image_path = output_dir / f"raw_frame_{frame_number:04d}.jpg"
            if not write_image(str(image_path), annotated):
                raise OSError(f"Could not write annotated frame: {image_path}")

        csv_path = output_dir / "raw_detections.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=CSV_FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        return output_dir, counts, sum(counts.values())
    finally:
        capture.release()


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        output_dir, counts, total = inspect_video(
            args.video,
            args.frames,
            confidence=args.conf,
            device=args.device,
            image_size=args.imgsz,
        )
    except (FileNotFoundError, RuntimeError, ValueError, OSError) as exc:
        parser.error(str(exc))

    print(f"Video: {args.video.expanduser().resolve()}")
    print("Frames inspected:", ", ".join(map(str, counts)))
    for frame_number, count in counts.items():
        print(f"Frame {frame_number}: {count} detections")
    print("Total detections:", total)
    print("Output directory:", output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
