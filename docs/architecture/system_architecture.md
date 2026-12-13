# Computer Vision and Video Ingestion Architecture

## Current boundary

`citic_core.py` remains the offline analytics and tracking compatibility module. `YoloTracker` holds the detector model and an independent Ultralytics `BYTETracker`; offline and live orchestrators share one detector model across their serial per-camera processing while retaining a separate ByteTrack for each camera. Its public result remains `{"id": int, "box": [x1, y1, x2, y2], "conf": float}`. The live bridge in `live_bridge.py` remains the command-line entry point and still writes version 1 `bridge_status.json` and `events.sqlite3`.

Live capture is implemented in `video_processing.capture`. Each configured source has one `CameraCaptureWorker`, one bounded queue, and one capture thread. The worker only captures and timestamps frames. The bridge consumes each camera queue in turn and calls that camera's tracker serially, so a single camera never has concurrent tracker consumers.

```mermaid
flowchart LR
  A[Camera A] --> WA[Capture worker A]
  B[Camera B] --> WB[Capture worker B]
  C[Camera C] --> WC[Capture worker C]
  WA --> QA[Bounded queue A]
  WB --> QB[Bounded queue B]
  WC --> QC[Bounded queue C]
  QA --> P[Bridge processing loop]
  QB --> P
  QC --> P
  P --> TA[Tracker A]
  P --> TB[Tracker B]
  P --> TC[Tracker C]
  P --> R[Existing analytics, SQLite, bridge_status.json]
```

## Queue and frame lifecycle

Queues default to capacity four and `drop_oldest`. This keeps live monitoring close to current time when inference cannot keep up. Every overflow increments `dropped_frames`; the bridge also records processed frame-index discontinuities in `coverage_gaps`. `drop_newest` is available when preserving already queued work matters more than freshness. Queue capacity and policy are configurable under `ingestion` in `configs/live_cameras.example.json`.

Each `FramePacket` carries `camera_id`, the image, a one-based frame index within its stream epoch, wall-clock capture timestamp, monotonic arrival timestamp, epoch, and an optional source media timestamp. The source timestamp comes from `CAP_PROP_POS_MSEC` after frame read. It is `None` if non-finite or negative, or after the first frame if zero or earlier than the last accepted source timestamp. No maximum forward jump is enforced, and the value is not estimated from elapsed wall time. Monotonic values are used for age, durations, and latency. Wall-clock values are used in persisted events and observations.

Local files enter `finished` at EOF and are not reopened. Local files are paced at their reported FPS by default, avoiding artificial queue overflow during ordinary playback. Network sources retry with exponential backoff, capped by configuration. Reconnect increments the stream epoch; the bridge creates a new tracker for that camera and ignores any old-epoch packet by processing epoch changes explicitly. Other cameras retain their queues and tracker objects.

OpenCV read timeouts are backend-dependent. The worker requests `CAP_PROP_READ_TIMEOUT_MSEC` when available, reports whether the backend accepted it, and shutdown makes a bounded join attempt followed by best-effort capture release. A backend that ignores both timeout and concurrent release can leave a daemon capture thread alive; OpenCV does not expose a portable way to forcibly cancel every backend's blocked read.

## Health and coverage

The bridge publishes a `cameras` map with the legacy `status`, `frames`, `errors`, `last_seen`, and `epoch` fields plus capture/processing totals, dropped frames, failed open attempts, failed reads, reconnect counts, FPS estimates, queue depth/capacity/utilization, frame age, end-to-end processing latency, uptime, detector performance counters, and safe error descriptions. `processing_fps` covers completion of per-frame bridge work; detector `inference_fps` covers model prediction only. FPS remains `null` until enough samples exist. `coverage_gaps` includes capture outages and processed frame-index gaps. A continuous outage is represented as one start/end record rather than one record per polling pass.

Detector timing and FPS are operational measurements only. This project does not infer mAP, precision, recall, identity accuracy, or production readiness from execution time or successful tracking calls.

The pre-tracking duplicate filter is a geometry heuristic. Two distinct people whose boxes overlap heavily can be suppressed; false-suppression accuracy has not been measured on annotated representative footage.

## Failed inference frame policy

When `YoloTracker` identifies a detector inference failure, the bridge advances only that camera's ByteTrack instance once with an empty `Boxes` input. Empty detections are also the tracker's normal no-detection input, so a single detector error ages missed tracks without resetting IDs. If this empty update fails, the bridge discards that camera's tracker and creates a new one on its next processed frame. A generic injected tracker without this recovery method is reset on its next frame after an error; unknown or tracking-stage errors also reset the affected tracker because its state may have been partially mutated. Other cameras are unchanged. The empty update does not recover detections from the failed frame, and repeated errors can still cause tracks to age out.

## Shutdown

`run_bridge()` stops all capture workers in `finally`, writes a final status snapshot, and closes SQLite. Workers own and release their `VideoCapture` objects. No capture thread runs detection, appearance extraction, or analytics.
