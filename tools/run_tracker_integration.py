from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
from citic_core import YoloTracker, Settings


def main():
    video_path = "data/CITIC/capture1/HallWide.mp4"
    cfg = Settings(model="models/yolo11n.pt", conf=0.25, imgsz=640, device="auto")
    tracker = YoloTracker(cfg)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    frame_count = 0
    total_tracks = 0
    unique_ids = set()
    try:
        while frame_count < 1500:
            success, frame = cap.read()
            if not success:
                break
            detections = tracker(frame)
            frame_count += 1
            total_tracks += len(detections)
            unique_ids.update(detection["id"] for detection in detections)
            if frame_count % 10 == 0:
                print(f"Frame: {frame_count} | Detections: {len(detections)} | IDs: {sorted(unique_ids)}")
    finally:
        cap.release()

    print("\n========== TEST RESULTS ==========")
    print("Frames processed:", frame_count)
    print("Total tracked detections:", total_tracks)
    print("Unique local IDs:", sorted(unique_ids))
    print("Filter statistics:", tracker.get_filter_statistics())
    print("Performance statistics:", tracker.get_performance_statistics())
    print("==================================")


if __name__ == "__main__":
    main()
