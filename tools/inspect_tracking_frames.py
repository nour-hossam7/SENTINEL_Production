
import cv2
from pathlib import Path

VIDEO = Path("outputs/HallWide_tracking_preview.mp4")
OUTPUT_DIR = Path("outputs/inspection_frames")

# Frame numbers are one-based, matching frame_diagnostics.csv
FRAME_NUMBERS = [
    587, 600,
    626, 632,
    700, 704, 706, 710, 711, 716,
    775, 778, 785,
    788, 795, 806, 813, 825, 832
]

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(VIDEO))

    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {VIDEO}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"Video frames: {total_frames}")

    for frame_number in FRAME_NUMBERS:
        if frame_number > total_frames:
            print(f"Skipping frame {frame_number}: out of range")
            continue

        # OpenCV uses zero-based frame indexing
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number - 1)

        success, frame = cap.read()

        if not success:
            print(f"Could not read frame {frame_number}")
            continue

        output_path = OUTPUT_DIR / f"frame_{frame_number:04d}.jpg"
        cv2.imwrite(str(output_path), frame)
        print(f"Saved: {output_path}")

    cap.release()
    print("Done.")

if __name__ == "__main__":
    main()
