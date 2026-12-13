
from pathlib import Path
import csv

import cv2
from ultralytics import YOLO


# =====================================================
# 1. CONFIGURATION
# =====================================================

VIDEO = Path("data/CITIC/capture1/HallWide.mp4")
MODEL = Path("models/yolo11n.pt")

OUTPUT_DIR = Path("outputs/duplicate_filter_test")

TARGET_FRAMES = [704, 706, 707, 708, 709, 710, 711]

CONFIDENCE = 0.25
IMAGE_SIZE = 640
DEVICE = 0

CONTAINMENT_THRESHOLD = 0.90
CENTER_X_THRESHOLD = 0.25
BOTTOM_ALIGNMENT_THRESHOLD = 0.08


# =====================================================
# 2. DUPLICATE DETECTION FILTER
# =====================================================

def calculate_containment(small_box, large_box):
    """
    Calculate how much of the smaller box is inside
    the larger box.

    Result range: 0.0 to 1.0
    """

    sx1, sy1, sx2, sy2 = small_box
    lx1, ly1, lx2, ly2 = large_box

    ix1 = max(sx1, lx1)
    iy1 = max(sy1, ly1)
    ix2 = min(sx2, lx2)
    iy2 = min(sy2, ly2)

    intersection_width = max(0, ix2 - ix1)
    intersection_height = max(0, iy2 - iy1)

    intersection = (
        intersection_width * intersection_height
    )

    small_area = max(0, sx2 - sx1) * max(0, sy2 - sy1)

    if small_area <= 0:
        return 0.0

    return intersection / small_area


def is_duplicate_candidate(small, large):
    """
    Check whether the smaller box is likely a duplicate
    of the larger box.

    Conditions:
    1. Same class.
    2. Small box is almost fully inside large box.
    3. Horizontal centers are close.
    4. Bottom coordinates are aligned.
    """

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
        abs(small_center_x - large_center_x) / large_width
    )

    bottom_difference = (
        abs(sy2 - ly2) / large_height
    )

    is_candidate = (
        center_difference <= CENTER_X_THRESHOLD
        and bottom_difference <= BOTTOM_ALIGNMENT_THRESHOLD
    )

    return is_candidate, containment


def filter_duplicate_detections(detections):
    """
    Keep the higher-confidence box when two boxes
    satisfy the duplicate candidate conditions.

    Returns:
        kept detections
        removed detections with their matched box
    """

    sorted_detections = sorted(
        detections,
        key=lambda item: item["confidence"],
        reverse=True
    )

    kept = []
    removed = []

    for candidate in sorted_detections:

        duplicate_match = None
        duplicate_containment = 0.0

        for accepted in kept:

            is_duplicate, containment = (
                is_duplicate_candidate(candidate, accepted)
            )

            if is_duplicate:
                duplicate_match = accepted
                duplicate_containment = containment
                break

        if duplicate_match is not None:
            removed.append({
                "detection": candidate,
                "matched_detection": duplicate_match,
                "containment": duplicate_containment
            })
        else:
            kept.append(candidate)

    return kept, removed


# =====================================================
# 3. DRAW RESULTS
# =====================================================

def draw_results(frame, kept, removed):

    output = frame.copy()

    # Green = kept detections
    for item in kept:
        x1, y1, x2, y2 = map(int, item["box"])

        cv2.rectangle(
            output,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2
        )

        label = f"KEPT {item['confidence']:.2f}"

        cv2.putText(
            output,
            label,
            (max(0, x1), max(20, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )

    # Orange = removed duplicate candidates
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

        label = (
            f"REMOVED {detection['confidence']:.2f}"
        )

        cv2.putText(
            output,
            label,
            (max(0, x1), min(output.shape[0] - 10, y2 + 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 165, 255),
            2
        )

    return output


# =====================================================
# 4. MAIN TEST
# =====================================================

def main():

    if not VIDEO.is_file():
        raise FileNotFoundError(VIDEO.resolve())

    if not MODEL.is_file():
        raise FileNotFoundError(MODEL.resolve())

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading YOLO11n...")
    model = YOLO(str(MODEL))

    cap = cv2.VideoCapture(str(VIDEO))

    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {VIDEO}")

    csv_path = OUTPUT_DIR / "filter_comparison.csv"

    with open(
        csv_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as csv_file:

        fieldnames = [
            "frame",
            "raw_count",
            "kept_count",
            "removed_count",
            "removed_confidence",
            "matched_confidence",
            "containment"
        ]

        csv_writer = csv.DictWriter(
            csv_file,
            fieldnames=fieldnames
        )

        csv_writer.writeheader()

        print("\n========== FILTER TEST ==========")

        for frame_number in TARGET_FRAMES:

            cap.set(
                cv2.CAP_PROP_POS_FRAMES,
                frame_number - 1
            )

            success, frame = cap.read()

            if not success:
                print(f"Could not read frame {frame_number}")
                continue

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

            print(
                f"\nFrame {frame_number}: "
                f"Raw={len(detections)}, "
                f"Kept={len(kept)}, "
                f"Removed={len(removed)}"
            )

            for item in removed:

                detection = item["detection"]
                matched = item["matched_detection"]

                print(
                    "  Removed candidate:",
                    f"confidence={detection['confidence']:.4f}",
                    f"matched_with={matched['confidence']:.4f}",
                    f"containment={item['containment']:.4f}"
                )

                csv_writer.writerow({
                    "frame": frame_number,
                    "raw_count": len(detections),
                    "kept_count": len(kept),
                    "removed_count": len(removed),
                    "removed_confidence": round(
                        detection["confidence"], 4
                    ),
                    "matched_confidence": round(
                        matched["confidence"], 4
                    ),
                    "containment": round(
                        item["containment"], 4
                    )
                })

            if not removed:
                csv_writer.writerow({
                    "frame": frame_number,
                    "raw_count": len(detections),
                    "kept_count": len(kept),
                    "removed_count": 0,
                    "removed_confidence": "",
                    "matched_confidence": "",
                    "containment": ""
                })

            annotated = draw_results(
                frame,
                kept,
                removed
            )

            output_path = (
                OUTPUT_DIR / f"filtered_{frame_number:04d}.jpg"
            )

            cv2.imwrite(str(output_path), annotated)

    cap.release()

    print("\n========== TEST COMPLETED ==========")
    print("CSV:", csv_path.resolve())
    print("Images:", OUTPUT_DIR.resolve())


if __name__ == "__main__":
    main()
