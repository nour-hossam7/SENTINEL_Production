
from pathlib import Path
import csv

import cv2
from ultralytics import YOLO


# =====================================================
# 1. CONFIGURATION
# =====================================================

VIDEO = Path("data/CITIC/capture1/HallWide.mp4")
MODEL = Path("models/yolo11n.pt")

OUTPUT_DIR = Path("outputs/duplicate_filter_full_test")
REMOVED_FRAMES_DIR = OUTPUT_DIR / "removed_frames"

MAX_FRAMES = 1500

CONFIDENCE = 0.25
IMAGE_SIZE = 640
DEVICE = 0

CONTAINMENT_THRESHOLD = 0.90
CENTER_X_THRESHOLD = 0.25
BOTTOM_ALIGNMENT_THRESHOLD = 0.08


# =====================================================
# 2. FILTER FUNCTIONS
# =====================================================

def calculate_containment(small_box, large_box):
    sx1, sy1, sx2, sy2 = small_box
    lx1, ly1, lx2, ly2 = large_box

    ix1 = max(sx1, lx1)
    iy1 = max(sy1, ly1)
    ix2 = min(sx2, lx2)
    iy2 = min(sy2, ly2)

    intersection = (
        max(0, ix2 - ix1) *
        max(0, iy2 - iy1)
    )

    small_area = (
        max(0, sx2 - sx1) *
        max(0, sy2 - sy1)
    )

    if small_area <= 0:
        return 0.0

    return intersection / small_area


def is_duplicate_candidate(small, large):

    if small["class_id"] != large["class_id"]:
        return False, 0.0

    containment = calculate_containment(
        small["box"],
        large["box"]
    )

    if containment < CONTAINMENT_THRESHOLD:
        return False, containment

    sx1, sy1, sx2, sy2 = small["box"]
    lx1, ly1, lx2, ly2 = large["box"]

    small_center_x = (sx1 + sx2) / 2
    large_center_x = (lx1 + lx2) / 2

    large_width = max(lx2 - lx1, 1)
    large_height = max(ly2 - ly1, 1)

    center_difference = (
        abs(small_center_x - large_center_x)
        / large_width
    )

    bottom_difference = (
        abs(sy2 - ly2)
        / large_height
    )

    matched = (
        center_difference <= CENTER_X_THRESHOLD
        and bottom_difference <= BOTTOM_ALIGNMENT_THRESHOLD
    )

    return matched, containment


def filter_duplicate_detections(detections):

    sorted_detections = sorted(
        detections,
        key=lambda item: item["confidence"],
        reverse=True
    )

    kept = []
    removed = []

    for candidate in sorted_detections:

        matched_detection = None
        matched_containment = 0.0

        for accepted in kept:

            duplicate, containment = is_duplicate_candidate(
                candidate,
                accepted
            )

            if duplicate:
                matched_detection = accepted
                matched_containment = containment
                break

        if matched_detection is not None:

            removed.append({
                "detection": candidate,
                "matched_detection": matched_detection,
                "containment": matched_containment
            })

        else:
            kept.append(candidate)

    return kept, removed


# =====================================================
# 3. DRAW FILTER RESULTS
# =====================================================

def draw_results(frame, kept, removed):

    output = frame.copy()

    # Green: detections kept
    for item in kept:

        x1, y1, x2, y2 = map(int, item["box"])

        cv2.rectangle(
            output,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2
        )

        cv2.putText(
            output,
            f"KEPT {item['confidence']:.2f}",
            (max(0, x1), max(20, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 0),
            2
        )

    # Orange: detections removed by the filter
    for item in removed:

        detection = item["detection"]

        x1, y1, x2, y2 = map(int, detection["box"])

        cv2.rectangle(
            output,
            (x1, y1),
            (x2, y2),
            (0, 165, 255),
            2
        )

        cv2.putText(
            output,
            f"REMOVED {detection['confidence']:.2f}",
            (max(0, x1), min(output.shape[0] - 10, y2 + 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 165, 255),
            2
        )

    return output


# =====================================================
# 4. MAIN
# =====================================================

def main():

    for path in (VIDEO, MODEL):

        if not path.is_file():
            raise FileNotFoundError(
                f"File not found: {path.resolve()}"
            )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    REMOVED_FRAMES_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading YOLO11n...")
    model = YOLO(str(MODEL))

    cap = cv2.VideoCapture(str(VIDEO))

    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {VIDEO}")

    total_video_frames = int(
        cap.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    frames_to_process = min(
        MAX_FRAMES,
        total_video_frames
    )

    summary_path = OUTPUT_DIR / "frame_comparison.csv"
    removal_path = OUTPUT_DIR / "removed_detections.csv"

    total_raw = 0
    total_kept = 0
    total_removed = 0
    frames_with_removals = 0
    processed_frames = 0

    try:

        with open(
            summary_path,
            "w",
            newline="",
            encoding="utf-8"
        ) as summary_file, open(
            removal_path,
            "w",
            newline="",
            encoding="utf-8"
        ) as removal_file:

            summary_writer = csv.DictWriter(
                summary_file,
                fieldnames=[
                    "frame",
                    "raw_count",
                    "kept_count",
                    "removed_count"
                ]
            )

            removal_writer = csv.DictWriter(
                removal_file,
                fieldnames=[
                    "frame",
                    "removed_confidence",
                    "matched_confidence",
                    "containment",
                    "removed_x1",
                    "removed_y1",
                    "removed_x2",
                    "removed_y2",
                    "matched_x1",
                    "matched_y1",
                    "matched_x2",
                    "matched_y2"
                ]
            )

            summary_writer.writeheader()
            removal_writer.writeheader()

            print("\n========== FULL VIDEO FILTER TEST ==========")

            for frame_number in range(
                1,
                frames_to_process + 1
            ):

                success, frame = cap.read()

                if not success:
                    print(
                        f"Could not read frame {frame_number}"
                    )
                    break

                result = model.predict(
                    source=frame,
                    classes=[0],
                    conf=CONFIDENCE,
                    imgsz=IMAGE_SIZE,
                    device=DEVICE,
                    verbose=False
                )[0]

                detections = []
                boxes = result.boxes

                if boxes is not None and len(boxes) > 0:

                    coordinates = boxes.xyxy.cpu().tolist()
                    scores = boxes.conf.cpu().tolist()
                    classes = boxes.cls.int().cpu().tolist()

                    for box, score, class_id in zip(
                        coordinates,
                        scores,
                        classes
                    ):

                        detections.append({
                            "box": box,
                            "confidence": float(score),
                            "class_id": int(class_id)
                        })

                kept, removed = filter_duplicate_detections(
                    detections
                )

                raw_count = len(detections)
                kept_count = len(kept)
                removed_count = len(removed)

                total_raw += raw_count
                total_kept += kept_count
                total_removed += removed_count

                if removed_count > 0:

                    frames_with_removals += 1

                    annotated = draw_results(
                        frame,
                        kept,
                        removed
                    )

                    image_path = (
                        REMOVED_FRAMES_DIR
                        / f"frame_{frame_number:04d}.jpg"
                    )

                    cv2.imwrite(
                        str(image_path),
                        annotated
                    )

                summary_writer.writerow({
                    "frame": frame_number,
                    "raw_count": raw_count,
                    "kept_count": kept_count,
                    "removed_count": removed_count
                })

                for item in removed:

                    detection = item["detection"]
                    matched = item["matched_detection"]

                    rx1, ry1, rx2, ry2 = detection["box"]
                    mx1, my1, mx2, my2 = matched["box"]

                    removal_writer.writerow({
                        "frame": frame_number,
                        "removed_confidence": round(
                            detection["confidence"], 4
                        ),
                        "matched_confidence": round(
                            matched["confidence"], 4
                        ),
                        "containment": round(
                            item["containment"], 4
                        ),
                        "removed_x1": round(rx1, 2),
                        "removed_y1": round(ry1, 2),
                        "removed_x2": round(rx2, 2),
                        "removed_y2": round(ry2, 2),
                        "matched_x1": round(mx1, 2),
                        "matched_y1": round(my1, 2),
                        "matched_x2": round(mx2, 2),
                        "matched_y2": round(my2, 2)
                    })

                processed_frames += 1

                if frame_number % 100 == 0:

                    print(
                        f"Processed {frame_number}/"
                        f"{frames_to_process} | "
                        f"Raw={total_raw} | "
                        f"Kept={total_kept} | "
                        f"Removed={total_removed}"
                    )

    finally:
        cap.release()

    # =================================================
    # 5. FINAL REPORT
    # =================================================

    print("\n========== FINAL RESULTS ==========")

    print("Processed frames:", processed_frames)
    print("Total raw detections:", total_raw)
    print("Total kept detections:", total_kept)
    print("Total removed candidates:", total_removed)
    print("Frames with removals:", frames_with_removals)

    if total_raw > 0:

        removal_rate = total_removed / total_raw * 100

        print(
            "Removal rate:",
            round(removal_rate, 2),
            "%"
        )

    print("\nGenerated files:")
    print("Frame comparison:", summary_path.resolve())
    print("Removed detections:", removal_path.resolve())
    print("Review images:", REMOVED_FRAMES_DIR.resolve())

    print("===================================")


if __name__ == "__main__":
    main()
