
import csv

CSV_PATH = "outputs/tracking_diagnostics.csv"

def calculate_iou(box_a, box_b):
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    intersection_width = max(0, ix2 - ix1)
    intersection_height = max(0, iy2 - iy1)
    intersection = intersection_width * intersection_height

    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)

    union = area_a + area_b - intersection

    return intersection / union if union > 0 else 0.0


def main():
    frames = {}

    with open(CSV_PATH, newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)

        for row in reader:
            frame = int(row["frame"])
            track_id = int(row["track_id"])

            if track_id not in (16, 17):
                continue

            box = (
                float(row["x1"]),
                float(row["y1"]),
                float(row["x2"]),
                float(row["y2"]),
            )

            frames.setdefault(frame, {})[track_id] = box

    print("Frame | IoU(ID16, ID17)")
    print("-" * 35)

    for frame in sorted(frames):
        tracks = frames[frame]

        if 16 in tracks and 17 in tracks:
            iou = calculate_iou(tracks[16], tracks[17])
            print(f"{frame:5} | {iou:.4f}")


if __name__ == "__main__":
    main()
