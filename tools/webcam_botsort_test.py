"""Diagnostic webcam preview using local YOLO weights and BoT-SORT.

Tracker IDs are labels only. The configured YOLO embeddings are generic
detector features, not a person-ReID model, and do not establish identity.
"""
from __future__ import annotations

import csv
import json
import time
from collections import deque
from pathlib import Path


def main():
    import cv2

    cap = None
    records = {}
    active_ids = set()
    fps_samples = deque(maxlen=30)
    frame_number = 0

    try:
        from ultralytics import YOLO

        project_root = Path(__file__).resolve().parents[1]
        output_dir = project_root / "outputs" / "webcam_botsort"
        output_dir.mkdir(parents=True, exist_ok=True)
        csv_path = output_dir / "tracking_frames.csv"
        model_path = project_root / "models" / "yolo11n.pt"
        tracker_path = project_root / "configs" / "custom_botsort.yaml"
        if not model_path.is_file():
            raise FileNotFoundError(f"Local YOLO weights not found: {model_path}")
        if not tracker_path.is_file():
            raise FileNotFoundError(f"BoT-SORT configuration not found: {tracker_path}")

        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            raise RuntimeError("Could not open webcam. Check camera permissions.")

        model = YOLO(str(model_path))
        print("Webcam opened successfully. Press Q to stop tracking.")
        print(f"Per-frame diagnostics: {csv_path}")
        print(
            "BoT-SORT appearance matching uses embeddings from YOLO11n; "
            "these are not person-ReID-trained and do not verify identity."
        )

        with csv_path.open("w", newline="", encoding="utf-8") as csv_file:
            writer = csv.DictWriter(
                csv_file,
                fieldnames=(
                    "frame",
                    "fps",
                    "persons_detected",
                    "track_ids",
                    "disappeared_tracks",
                    "new_track_ids",
                ),
            )
            writer.writeheader()

            previous_frame_time = time.perf_counter()
            while True:
                ret, frame = cap.read()
                if not ret:
                    print("Failed to read frame.")
                    break

                frame_number += 1
                results = model.track(
                    frame,
                    persist=True,
                    tracker=str(tracker_path),
                    classes=[0],
                    conf=0.25,
                    device="cpu",
                    verbose=False,
                )
                result = results[0]
                boxes = result.boxes
                person_count = len(boxes) if boxes is not None else 0

                detected_ids = []
                if boxes is not None and boxes.id is not None:
                    detected_ids = sorted(
                        {int(value) for value in boxes.id.int().cpu().tolist()}
                    )
                current_ids = set(detected_ids)
                disappeared_ids = active_ids - current_ids
                new_ids = current_ids - set(records)
                reappeared_ids = current_ids.intersection(records) - active_ids

                for track_id in disappeared_ids:
                    records[track_id]["last_seen_frame"] = frame_number - 1
                    records[track_id]["currently_visible"] = False

                for track_id in new_ids:
                    records[track_id] = {
                        "first_seen_frame": frame_number,
                        "last_seen_frame": frame_number,
                        "frames_detected": 0,
                        "disappeared_and_reappeared": False,
                        "currently_visible": True,
                    }

                for track_id in reappeared_ids:
                    records[track_id]["disappeared_and_reappeared"] = True
                    records[track_id]["currently_visible"] = True

                for track_id in current_ids:
                    records[track_id]["last_seen_frame"] = frame_number
                    records[track_id]["frames_detected"] += 1
                    records[track_id]["currently_visible"] = True

                now = time.perf_counter()
                elapsed = now - previous_frame_time
                previous_frame_time = now
                if elapsed > 0:
                    fps_samples.append(1.0 / elapsed)
                fps = sum(fps_samples) / len(fps_samples) if fps_samples else 0.0

                # A disappearance row records the final frame where each ID appeared.
                disappeared_details = {
                    str(track_id): frame_number - 1
                    for track_id in sorted(disappeared_ids)
                }
                writer.writerow(
                    {
                        "frame": frame_number,
                        "fps": f"{fps:.2f}",
                        "persons_detected": person_count,
                        "track_ids": ";".join(map(str, detected_ids)),
                        "disappeared_tracks": json.dumps(
                            disappeared_details, sort_keys=True
                        ),
                        "new_track_ids": ";".join(map(str, sorted(new_ids))),
                    }
                )
                csv_file.flush()

                display = result.plot() if boxes is not None else frame.copy()
                cv2.putText(
                    display,
                    f"FPS: {fps:.1f}  Persons: {person_count}",
                    (12, 28),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.75,
                    (0, 255, 255),
                    2,
                    cv2.LINE_AA,
                )
                ids_text = ", ".join(map(str, detected_ids)) if detected_ids else "none"
                cv2.putText(
                    display,
                    f"Track IDs: {ids_text}",
                    (12, 58),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (0, 255, 255),
                    2,
                    cv2.LINE_AA,
                )
                cv2.imshow("SENTINEL - YOLO + BoT-SORT", display)
                active_ids = current_ids

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

        print(f"\nTracking diagnostic stopped at frame {frame_number}.")
        print(f"Frame-by-frame CSV: {csv_path}")
        if records:
            print("Track ID summary (IDs do not establish person identity):")
            for track_id, record in sorted(records.items()):
                print(
                    f"  ID {track_id}: first={record['first_seen_frame']}, "
                    f"last={record['last_seen_frame']}, "
                    f"detected_frames={record['frames_detected']}, "
                    f"disappeared_and_reappeared="
                    f"{record['disappeared_and_reappeared']}"
                )
        else:
            print("No tracked person IDs were assigned.")
    finally:
        try:
            if cap is not None:
                cap.release()
        finally:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
