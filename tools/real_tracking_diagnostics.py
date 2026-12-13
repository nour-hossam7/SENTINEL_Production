
from pathlib import Path
from collections import defaultdict
import csv
import time

import cv2
import torch
from ultralytics import YOLO


# =====================================================
# 1. CONFIGURATION
# =====================================================

VIDEO = Path("data/CITIC/capture1/HallWide.mp4")
MODEL = Path("models/yolo11n.pt")
TRACKER = Path("configs/custom_bytetrack.yaml")

OUTPUT_DIR = Path("outputs")
DEBUG_DIR = OUTPUT_DIR / "debug_frames"

OUTPUT_VIDEO = OUTPUT_DIR / "HallWide_tracking_preview.mp4"
DETECTIONS_CSV = OUTPUT_DIR / "tracking_diagnostics.csv"
FRAMES_CSV = OUTPUT_DIR / "frame_diagnostics.csv"
SUMMARY_CSV = OUTPUT_DIR / "track_summary.csv"

MAX_FRAMES = 1500
CONFIDENCE = 0.25
IMAGE_SIZE = 640

DEBUG_FRAMES = {
    57, 59, 61,
    94, 95, 98,
    165, 174, 178
}


# =====================================================
# 2. MAIN TRACKING FUNCTION
# =====================================================

def main():

    # -------------------------------------------------
    # Validate input files
    # -------------------------------------------------

    for path in (VIDEO, MODEL, TRACKER):
        if not path.is_file():
            raise FileNotFoundError(
                f"File not found: {path.resolve()}"
            )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    DEBUG_DIR.mkdir(parents=True, exist_ok=True)

    # -------------------------------------------------
    # Select device
    # -------------------------------------------------

    cuda_available = (
        torch.cuda.is_available()
        and torch.cuda.device_count() > 0
    )

    device = 0 if cuda_available else "cpu"
    cuda_device = None

    if cuda_available:
        try:
            cuda_device = torch.device("cuda:0")
            torch.cuda.set_device(cuda_device)

            try:
                torch.cuda.reset_peak_memory_stats(cuda_device)
            except RuntimeError as error:
                print(
                    "GPU memory statistics reset skipped:",
                    error
                )

        except RuntimeError as error:
            print("CUDA initialization failed:", error)
            cuda_available = False
            device = "cpu"
            cuda_device = None

    print("CUDA available:", cuda_available)
    print("Device:", device)

    if cuda_available:
        print("GPU:", torch.cuda.get_device_name(cuda_device))

    # -------------------------------------------------
    # Load YOLO model
    # -------------------------------------------------

    print("\nLoading YOLO11n...")

    model = YOLO(str(MODEL))

    print("YOLO11n loaded successfully!")

    # -------------------------------------------------
    # Open input video
    # -------------------------------------------------

    cap = cv2.VideoCapture(str(VIDEO))

    if not cap.isOpened():
        raise RuntimeError(
            f"Cannot open video: {VIDEO.resolve()}"
        )

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    if fps <= 0:
        cap.release()
        raise RuntimeError("Invalid video FPS.")

    print("\nVideo:", VIDEO)
    print("Video FPS:", fps)
    print("Resolution:", width, "x", height)

    # -------------------------------------------------
    # Create output video writer
    # -------------------------------------------------

    writer = cv2.VideoWriter(
        str(OUTPUT_VIDEO),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height)
    )

    if not writer.isOpened():
        cap.release()
        raise RuntimeError("Cannot create output video.")

    # -------------------------------------------------
    # Tracking statistics
    # -------------------------------------------------

    track_history = defaultdict(list)

    processed_frames = 0
    frames_with_detections = 0
    total_detections = 0

    start_time = time.perf_counter()

    # -------------------------------------------------
    # Process video and write CSV logs
    # -------------------------------------------------

    try:

        with open(
            DETECTIONS_CSV,
            "w",
            newline="",
            encoding="utf-8"
        ) as detection_file, open(
            FRAMES_CSV,
            "w",
            newline="",
            encoding="utf-8"
        ) as frame_file:

            detection_writer = csv.writer(detection_file)
            frame_writer = csv.writer(frame_file)

            # CSV headers

            detection_writer.writerow([
                "frame",
                "timestamp_sec",
                "track_id",
                "x1",
                "y1",
                "x2",
                "y2",
                "confidence"
            ])

            frame_writer.writerow([
                "frame",
                "timestamp_sec",
                "detection_count",
                "tracked_count",
                "track_ids"
            ])

            # =========================================
            # Frame processing loop
            # =========================================

            while processed_frames < MAX_FRAMES:

                ok, frame = cap.read()

                if not ok:
                    break

                frame_number = processed_frames + 1
                timestamp = (frame_number - 1) / fps

                # -------------------------------------
                # YOLO + ByteTrack
                # -------------------------------------

                result = model.track(
                    source=frame,
                    persist=True,
                    tracker=str(TRACKER),
                    classes=[0],
                    conf=CONFIDENCE,
                    imgsz=IMAGE_SIZE,
                    device=device,
                    verbose=False
                )[0]

                boxes = result.boxes

                detection_count = (
                    len(boxes)
                    if boxes is not None
                    else 0
                )

                tracked_count = 0
                frame_ids = []

                # -------------------------------------
                # Extract tracking information
                # -------------------------------------

                if boxes is not None and len(boxes) > 0:

                    total_detections += detection_count
                    frames_with_detections += 1

                    if boxes.id is not None:

                        ids = boxes.id.int().cpu().tolist()
                        coordinates = boxes.xyxy.cpu().tolist()
                        scores = boxes.conf.cpu().tolist()

                        tracked_count = len(ids)
                        frame_ids = ids

                        for track_id, box, score in zip(
                            ids,
                            coordinates,
                            scores
                        ):

                            x1, y1, x2, y2 = box

                            # Save detection information

                            detection_writer.writerow([
                                frame_number,
                                round(timestamp, 3),
                                track_id,
                                round(x1, 2),
                                round(y1, 2),
                                round(x2, 2),
                                round(y2, 2),
                                round(score, 4)
                            ])

                            # Save track history

                            track_history[track_id].append({
                                "frame": frame_number,
                                "timestamp": timestamp,
                                "box": [x1, y1, x2, y2],
                                "confidence": score
                            })

                # -------------------------------------
                # Save frame-level information
                # -------------------------------------

                frame_writer.writerow([
                    frame_number,
                    round(timestamp, 3),
                    detection_count,
                    tracked_count,
                    ";".join(
                        map(str, sorted(frame_ids))
                    )
                ])

                # -------------------------------------
                # Draw tracking results
                # -------------------------------------

                annotated_frame = result.plot()

                # -------------------------------------
                # Save selected annotated frames
                # -------------------------------------

                if frame_number in DEBUG_FRAMES:

                    debug_path = (
                        DEBUG_DIR
                        / f"tracked_{frame_number:04d}.jpg"
                    )

                    saved = cv2.imwrite(
                        str(debug_path),
                        annotated_frame
                    )

                    if saved:
                        print(
                            f"Saved tracked frame: {debug_path.name}"
                        )
                    else:
                        print(
                            f"WARNING: Could not save {debug_path.name}"
                        )

                # -------------------------------------
                # Save annotated video
                # -------------------------------------

                writer.write(annotated_frame)

                processed_frames += 1

                if processed_frames % 50 == 0:
                    print(
                        f"Processed {processed_frames}/{MAX_FRAMES} frames"
                    )

    finally:
        cap.release()
        writer.release()

    # =================================================
    # 3. GENERATE TRACK SUMMARY
    # =================================================

    with open(
        SUMMARY_CSV,
        "w",
        newline="",
        encoding="utf-8"
    ) as summary_file:

        summary_writer = csv.writer(summary_file)

        summary_writer.writerow([
            "track_id",
            "first_frame",
            "last_frame",
            "observed_frames",
            "duration_sec",
            "maximum_gap_frames",
            "average_confidence"
        ])

        for track_id, observations in sorted(
            track_history.items()
        ):

            frames = [
                item["frame"]
                for item in observations
            ]

            confidences = [
                item["confidence"]
                for item in observations
            ]

            first_frame = min(frames)
            last_frame = max(frames)

            gaps = [
                frames[i] - frames[i - 1] - 1
                for i in range(1, len(frames))
            ]

            max_gap = max(gaps, default=0)

            duration = (
                (last_frame - first_frame) / fps
            )

            average_confidence = (
                sum(confidences) / len(confidences)
            )

            summary_writer.writerow([
                track_id,
                first_frame,
                last_frame,
                len(observations),
                round(duration, 3),
                max_gap,
                round(average_confidence, 4)
            ])

    # =================================================
    # 4. FINAL RESULTS
    # =================================================

    elapsed = time.perf_counter() - start_time

    print("\n========== TRACKING DIAGNOSTICS ==========")

    print("Processed frames:", processed_frames)
    print("Frames with detections:", frames_with_detections)
    print("Total detections:", total_detections)

    print("Unique Track IDs:", len(track_history))
    print("Track IDs:", sorted(track_history.keys()))

    print("Elapsed seconds:", round(elapsed, 2))

    if elapsed > 0:
        print(
            "Processing FPS:",
            round(processed_frames / elapsed, 2)
        )

    if track_history:

        longest_track = max(
            len(observations)
            for observations in track_history.values()
        )

        print(
            "Longest track:",
            longest_track,
            "frames"
        )

    if cuda_available and cuda_device is not None:

        try:
            peak_memory = (
                torch.cuda.max_memory_allocated(cuda_device)
                / 1024**2
            )

            print(
                "Peak GPU Memory (MB):",
                round(peak_memory, 2)
            )

        except RuntimeError as error:
            print(
                "GPU memory statistics unavailable:",
                error
            )

    print("\nGenerated files:")

    print("Video:", OUTPUT_VIDEO.resolve())
    print("Detection CSV:", DETECTIONS_CSV.resolve())
    print("Frame CSV:", FRAMES_CSV.resolve())
    print("Summary CSV:", SUMMARY_CSV.resolve())
    print("Debug images:", DEBUG_DIR.resolve())

    print("==========================================")


# =====================================================
# 5. ENTRY POINT
# =====================================================

if __name__ == "__main__":
    main()
