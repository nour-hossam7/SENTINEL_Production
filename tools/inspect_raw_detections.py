
from pathlib import Path
import csv
import cv2
from ultralytics import YOLO

VIDEO = Path("data/CITIC/capture1/HallWide.mp4")
MODEL = Path("models/yolo11n.pt")

OUTPUT_DIR = Path("outputs/raw_detection_inspection")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET_FRAMES = [704, 706, 707, 708, 709, 710, 711]

CONFIDENCE = 0.25
IMAGE_SIZE = 640


def main():
    if not MODEL.is_file():
        raise FileNotFoundError(f"Local YOLO weights not found: {MODEL.resolve()}")
    if not VIDEO.is_file():
        raise FileNotFoundError(f"Input video not found: {VIDEO.resolve()}")
    model = YOLO(str(MODEL))

    cap = cv2.VideoCapture(str(VIDEO))

    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {VIDEO}")

    rows = []

    for frame_number in TARGET_FRAMES:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number - 1)

        success, frame = cap.read()

        if not success:
            print(f"Could not read frame {frame_number}")
            continue

        result = model.predict(
            source=frame,
            classes=[0],
            conf=CONFIDENCE,
            imgsz=IMAGE_SIZE,
            device=0,
            verbose=False
        )[0]

        boxes = result.boxes
        count = 0

        if boxes is not None:
            coordinates = boxes.xyxy.cpu().tolist()
            scores = boxes.conf.cpu().tolist()

            count = len(coordinates)

            for index, (box, score) in enumerate(
                zip(coordinates, scores), start=1
            ):
                x1, y1, x2, y2 = box

                rows.append({
                    "frame": frame_number,
                    "detection_number": index,
                    "x1": round(x1, 2),
                    "y1": round(y1, 2),
                    "x2": round(x2, 2),
                    "y2": round(y2, 2),
                    "confidence": round(score, 4)
                })

        annotated = result.plot()

        output_path = (
            OUTPUT_DIR / f"raw_frame_{frame_number:04d}.jpg"
        )

        cv2.imwrite(str(output_path), annotated)

        print(
            f"Frame {frame_number}: "
            f"{count} raw detections"
        )

    cap.release()

    csv_path = OUTPUT_DIR / "raw_detections.csv"

    with open(csv_path, "w", newline="", encoding="utf-8") as file:
        fieldnames = [
            "frame",
            "detection_number",
            "x1", "y1", "x2", "y2",
            "confidence"
        ]

        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print("\nRaw detection inspection completed.")
    print("CSV:", csv_path)


if __name__ == "__main__":
    main()
