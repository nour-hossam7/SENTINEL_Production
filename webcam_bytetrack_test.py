
import cv2
from ultralytics import YOLO

# Load the YOLO model
model = YOLO("yolo11n.pt")

# Open the default webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    raise RuntimeError("Could not open webcam. Check camera permissions.")

print("Webcam opened successfully.")
print("Press Q to stop tracking.")

while True:
    ret, frame = cap.read()

    if not ret:
        print("Failed to read frame.")
        break

    # Detect and track people using ByteTrack
    results = model.track(
        frame,
        persist=True,
        tracker="custom_bytetrack.yaml",
        classes=[0],
        conf=0.25,
        device="cpu",
        verbose=False
    )

    # Draw bounding boxes and tracking IDs
    annotated_frame = results[0].plot()

    cv2.imshow("SENTINEL - YOLO + ByteTrack", annotated_frame)

    # Press Q to exit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()

print("Tracking test finished.")
