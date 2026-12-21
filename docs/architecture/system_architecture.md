# Computer Vision and Video Ingestion Architecture

## Current boundary

`citic_core.py` remains the offline analytics and tracking compatibility module. `YoloTracker` holds a detector model and an independent Ultralytics `BYTETracker`; offline serial analysis may share a detector, while the live bridge gives each camera its own detector and tracker. Its public result remains `{"id": int, "box": [x1, y1, x2, y2], "conf": float}`. The live bridge in `live_bridge.py` remains the command-line entry point and still writes version 1 `bridge_status.json` and `events.sqlite3`.

Live capture is implemented in `video_processing.capture`. Each configured source has one `CameraCaptureWorker`, one bounded queue, and one capture thread. The worker only captures and timestamps frames. `video_processing.processing.CameraProcessingWorker` consumes each camera queue on its own thread, owns that camera's pipeline state, and publishes compact results to a separate bounded queue. A single camera therefore has one FIFO tracker consumer; slow processing for one camera does not hold the other cameras' processing loops.

```mermaid
flowchart LR
  A[Camera A] --> WA[Capture worker A]
  B[Camera B] --> WB[Capture worker B]
  C[Camera C] --> WC[Capture worker C]
  WA --> QA[Bounded queue A]
  WB --> QB[Bounded queue B]
  WC --> QC[Bounded queue C]
  QA --> PA[Processing worker A\nmodel + tracker A]
  QB --> PB[Processing worker B\nmodel + tracker B]
  QC --> PC[Processing worker C\nmodel + tracker C]
  PA --> RA[Bounded result queue A]
  PB --> RB[Bounded result queue B]
  PC --> RC[Bounded result queue C]
  RA --> CO[Central bridge coordinator]
  RB --> CO
  RC --> CO
  CO --> R[Aggregate analytics, SQLite, bridge_status.json]
```

## Queue and frame lifecycle

Queues default to capacity four and `drop_oldest`. This keeps live monitoring close to current time when inference cannot keep up. Every overflow increments `dropped_frames`; the bridge also records processed frame-index discontinuities in `coverage_gaps`. `drop_newest` is available when preserving already queued work matters more than freshness. Queue capacity and policy are configurable under `ingestion` in `configs/live_cameras.example.json`.

Each processing worker has a bounded result queue whose capacity matches the configured capture queue capacity. Completed results are not dropped: a worker uses timed blocking puts while the coordinator drains queues round-robin. If a worker is slow, only its processing thread waits; its capture queue can fill and then applies the configured capture overflow policy. A slow central aggregation/write operation can eventually backpressure all result queues.

Each `FramePacket` carries `camera_id`, the image, a one-based frame index within its stream epoch, wall-clock capture timestamp, monotonic arrival timestamp, epoch, and an optional source media timestamp. The source timestamp comes from `CAP_PROP_POS_MSEC` after frame read. It is `None` if non-finite or negative, or after the first frame if zero or earlier than the last accepted source timestamp. No maximum forward jump is enforced, and the value is not estimated from elapsed wall time. Monotonic values are used for age, durations, and latency. Wall-clock values are used in persisted events and observations.

Local files enter `finished` at EOF and are not reopened. Local files are paced at their reported FPS by default, avoiding artificial queue overflow during ordinary playback. Network sources retry with exponential backoff, capped by configuration. Reconnect increments the stream epoch; the bridge creates a new tracker for that camera and ignores any old-epoch packet by processing epoch changes explicitly. Other cameras retain their queues and tracker objects.

The coordinator treats finite-file EOF as complete only after capture queues are empty, processing workers have finished their in-flight packets, and result queues have been drained. The `max_frames` argument remains a global cap over stride-selected frames; workers reserve from one shared thread-safe budget before processing a selected packet.

Live detector models and model-backed appearance extractors are initialized sequentially, then owned independently by each camera's processing worker. This avoids concurrent calls to one shared YOLO model but increases model memory with camera count and can increase GPU contention or exhaust device memory. Measure the intended camera count and device before deployment. HSV features do not allocate a model.

OpenCV open/read timeout behavior is backend-dependent. The worker records the actual backend name when `getBackendName()` succeeds, whether timeout parameters were requested, and whether the parameterized constructor returned an opened capture. The legacy `read_timeout_supported` field remains a positive property-readback indicator only. `timeout_behavior_verified` is currently false: constructor success and `cap.get()` do not prove that a blocked operation honors a deadline. The current `CAP_ANY` path provides no verified timeout guarantee. Python threads cannot safely cancel arbitrary blocked native `VideoCapture.open()` or `read()` calls; concurrent `release()` is only a best-effort unblock attempt. A supervised child-process capture implementation is a future option if hard recovery deadlines become mandatory; it is not part of the current architecture.

## Health and coverage

The bridge publishes a `cameras` map with the legacy `status`, `frames`, `errors`, `last_seen`, and `epoch` fields plus capture/processing totals, dropped frames, failed open attempts, failed reads, reconnect counts, FPS estimates, queue depth/capacity/utilization, frame age, end-to-end processing latency, uptime, detector performance counters, processing-worker status, bounded result-queue depth/capacity, and safe error descriptions. `processing_fps` covers completed selected-frame work; detector `inference_fps` covers model prediction only. FPS remains `null` until enough samples exist. `coverage_gaps` includes capture outages and processed frame-index gaps. A continuous outage is represented as one start/end record rather than one record per polling pass.

Detector timing and FPS are operational measurements only. This project does not infer mAP, precision, recall, identity accuracy, or production readiness from execution time or successful tracking calls.

The pre-tracking duplicate filter is a geometry heuristic. Two distinct people whose boxes overlap heavily can be suppressed; false-suppression accuracy has not been measured on annotated representative footage.

## Failed inference frame policy

When `YoloTracker` identifies a detector inference failure, the bridge advances only that camera's ByteTrack instance once with an empty `Boxes` input. Empty detections are also the tracker's normal no-detection input, so a single detector error ages missed tracks without resetting IDs. If this empty update fails, the bridge discards that camera's tracker and creates a new one on its next processed frame. A generic injected tracker without this recovery method is reset on its next frame after an error; unknown or tracking-stage errors also reset the affected tracker because its state may have been partially mutated. Other cameras are unchanged. The empty update does not recover detections from the failed frame, and repeated errors can still cause tracks to age out.

## Shutdown

`run_bridge()` stops capture and processing workers in `finally`, drains completed processing results, writes a final status snapshot, and closes SQLite. The coordinator alone mutates aggregate state and writes SQLite/status JSON. Processing threads are daemon threads; the bridge reports per-camera stop success after its bounded join period. Python threads cannot safely cancel an arbitrary stalled native tracking or post-processing call, so a worker that exceeds that period may remain alive until process exit. Process isolation is a future option if hard cancellation becomes mandatory.

## Person 3 Backend & Database Boundary

The Person 3 FastAPI backend (`backend/app/`) operates as an isolated downstream service layer above Person 1 and Person 2. It persists normalized relational records in PostgreSQL (via SQLAlchemy 2.x and Alembic migrations), enforces authentication/MFA/RBAC, reads `bridge_status.json` and `events.sqlite3` without blocking capture threads, exposes `/api/v1/*` endpoints, records append-only audit logs, and dispatches downstream notifications via an isolated transactional outbox worker (`backend/app/workers/outbox_worker.py`). See [Backend Architecture](backend_architecture.md).
