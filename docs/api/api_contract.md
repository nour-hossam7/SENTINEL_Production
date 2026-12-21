# API and Downstream Integration Contract

## Existing bridge entry point

```python
from live_bridge import run_bridge

output = run_bridge("configs/live_cameras.example.json", max_frames=300)
```

`max_frames=0` runs until stopped or all finite local files and their processing/result queues have drained. Positive values cap stride-selected frames across all cameras using a thread-safe shared reservation budget. `tracker_factory(camera_id, settings)` remains available for controlled tests and tracker initialization/recreation. It must return a callable accepting a BGR NumPy frame and returning a list of tracking dictionaries.

## Capture API

```python
from video_processing import CameraManager, FramePacket

manager = CameraManager(
    {"CAM_01": "path-or-stream"},
    queue_capacity=4,
    overflow_policy="drop_oldest",
    retry_interval=3.0,
    max_retry_interval=15.0,
)
manager.start()
packet = manager.get_frame("CAM_01")  # None when the queue is empty
health = manager.health()["CAM_01"]
manager.stop()
```

`FramePacket` fields are `camera_id`, `frame`, `frame_index`, `capture_timestamp`, `arrival_monotonic`, `stream_epoch`, optional `media_timestamp`, `timestamp_source`, and optional `clock_uncertainty_ms`. `capture_timestamp` is wall-clock time when the capture worker receives the frame; `arrival_monotonic` is a monotonic clock reading for age/latency and must not be persisted or compared across processes. `media_timestamp` is the source video's `CAP_PROP_POS_MSEC / 1000` position. It is `None` when non-finite or negative, or after the first frame when zero or earlier than the last accepted timestamp. Forward source-timestamp jumps exceeding `max_timestamp_jump_sec` (default `5.0s`, `null` to disable), backward source jumps, and backward wall-clock steps (> `0.5s`) record a `timestamp_discontinuity` gap and segment `stream_epoch`. `media_timestamp` is never estimated from worker elapsed time. `CameraCaptureWorker` and `live_bridge.py` support local video `path`, RTSP/HTTP `env_var`, and authorized webcam integer `device_index` sources. `frame_index` restarts at one for a new epoch. Consumers must not compare frame indices across epochs. Only one consumer should call a camera's tracker at a time.

## Person 1 -> Person 2 Observation Contract (`TrackingObservation`)

Both `citic_core.run_analysis()` and `live_bridge.run_bridge()` emit observations carrying canonical Person 1 -> Person 2 contract fields (validated by `multi_camera_intelligence.validate_observation_contract`) alongside v1 aliases:

- `camera_id` (`camera`), `frame_id` (`frame`), `frame_timestamp` (`time`), `timestamp_source`, `timestamp_uncertainty_ms` (`clock_uncertainty_ms`)
- `local_track_id` (`local_id`), `tracker_epoch`, `track_segment_id` (`key`)
- `bbox` (`box`), `confidence` (`conf`), `appearance_feature` (`feature`, ephemeral — never persisted to JSON/CSV)
- `camera_health_state`, `coverage_gap_active`, `frame_size`

## Tracking and detection data

The compatibility tracking row is:

```json
{"id": 17, "box": [12, 20, 80, 190], "conf": 0.91}
```

Boxes are pixel xyxy coordinates. `id` is local to a tracker instance/stream epoch and is not a verified identity; duplicate or non-positive active IDs within a single frame are sanitized (keeping highest confidence). `conf` is the detector confidence associated with the tracker output. YOLO confidence, IoU, image size, and classes are configurable in `analysis.conf`, `analysis.iou`, `analysis.imgsz`, and `analysis.classes` (default `[0]`). `YoloTracker.reset()` cleanly resets per-camera ByteTrack state. `get_performance_statistics()` exposes `model_version`, `model_sha256`, and separates inference calls/success/failures and elapsed time/FPS from tracking update calls/success/failures and elapsed time. Filter raw/kept/removed counts are operational counters, not accuracy scores.

## Status semantics

Camera status values include `connecting`, `online`, `offline`, `reconnecting`, `finished`, `stopped`, and `error`. `finished` means a finite local source reached EOF; final bridge completion additionally waits for per-camera processing and result queues to drain. `offline` means a live source is not producing frames and retry is pending. `epoch` is retained as a version 1 alias of `stream_epoch`/`tracker_epoch`. Legacy keys in `bridge_status.json` remain present; additive processing-worker status, restart counts, stop, error, bounded result-queue, `expected_fps`, `downtime_seconds`, `queue_delay_seconds`, `is_device_source`, clock-alignment/uncertainty (`clock_alignment_method`, `clock_offset_ms`, `clock_uncertainty_ms`, `clock_sync_verified`), source timestamp (`last_source_timestamp`, `last_processed_source_timestamp`, `timestamp_discontinuities`), and Technical Plan `CameraHealth` fields (`state`, `updated_at`, `last_frame_at`, `gap_intervals`, `health_ttl_seconds`) are published per camera. Top-level `processing_workers_stopped`, `updated_at`, `health_ttl_seconds`, `run_partial`, and `observation_segments` are additive. Consumers can call `video_processing.assess_health_freshness(status_payload)` to detect stale snapshots. `events.sqlite3` retains its `event_log` table and columns.

`coverage_gaps` rows identify the camera, gap type, wall-clock start/end, duration when measurable, missing frame count when applicable, and stream epoch. Queue-overflow losses are counted and observed through frame-index gaps. Credential values and complete source URLs are not written to status or events.

All cross-camera links, predictions, and room events retain their existing provisional/review semantics. Person 2 (`multi_camera_intelligence/`) extends cross-camera candidate links additively with `outcome` (`confirmed`, `rejected`, or `uncertain`), `clock_uncertainty_ms`, `coverage_gap_overlapping`, `zone_compatible`, `transition_compatible`, `decision_threshold`, `reasons`, `decision_reason`, and clip `evidence_refs` (marked `status="unavailable"` when no real recording locator was supplied, never fabricated). Versioned, idempotent `rule_events` expose `event_id`, `rule_id`, `rule_version`, `zone_id`, `observed_interval`, `confirmed_intervals`, `missing_intervals`, `uncertain_boundaries`, `related_candidate_links`, `event_confidence`, `detection_source`, `event_status`, `evidence_refs`, `quality_state`, `review_state`, and `created_at` alongside legacy v1 events in both offline `rule_events.json` and live `bridge_status.json` (`candidate_outcomes`, `rule_events`). Downstream components must not treat local or global provisional IDs as authorization or verified identity.

On a reported YOLO inference failure, `YoloTracker.recover_after_inference_failure(frame)` advances its ByteTrack instance with empty detections, preserving IDs while aging missed tracks. If that update fails, only that camera's tracker is recreated on its next processed frame. Injected tracker callables without this method are reset after a call failure. This policy does not recreate detections from the failed frame; repeated failures can age tracks out.

## Person 3 Backend REST API (`/api/v1`)

The modular FastAPI backend (`backend/app/main.py`) consumes Person 1 and Person 2 contracts without modifying their schemas or blocking video capture loops.

- **Prefix & OpenAPI:** Versioned under `/api/v1` (OpenAPI spec at `/api/v1/openapi.json`, interactive docs at `/api/v1/docs`). Health probes are exposed at `/health`, `/ready`, `/api/v1/health`, and `/api/v1/ready`.
- **Authentication & RBAC:** Bearer JWT access tokens (short-lived), rotating refresh tokens with reuse detection (`POST /api/v1/auth/refresh`), Argon2id passwords, TOTP MFA (`/api/v1/auth/mfa/*`), OIDC SSO status/PKCE adapter (`/api/v1/auth/sso/*`), and deny-by-default server-side RBAC (`Admin`, `Operator`, `Reviewer`, `Viewer`).
- **P1/P2 Ingestion & Query Endpoints:**
  - `POST /api/v1/observations`, `GET /api/v1/observations`, `POST /api/v1/observations/sync-bridge` (validates via `validate_observation_contract()`, drops ephemeral `appearance_feature`, syncs `bridge_status.json` and read-only `events.sqlite3`).
  - `GET /api/v1/tracks`, `GET /api/v1/tracks/{id}` (preserves `(camera_id, tracker_epoch, local_track_id)` scope).
  - `POST /api/v1/events`, `GET /api/v1/events`, `GET /api/v1/events/{id}`, `GET /api/v1/events/{id}/timeline` (enforces deterministic `evt-<rule_id>-<16hex>` idempotency, forces `identity_verified=false` on automated ingestion, and enqueues transactional outbox records atomically).
  - `POST /api/v1/events/{id}/review`, `GET /api/v1/reviews`, `GET /api/v1/reviews/{id}` (normalizes states via `normalize_review_state()` / `update_review_state()`).
  - `GET /api/v1/events/{id}/evidence`, `GET /api/v1/evidence/{id}`, `POST /api/v1/evidence/metadata` (strict path-traversal validation; never fabricates playback URLs when `status == "unavailable"`).
  - `GET /api/v1/cameras`, `POST /api/v1/cameras`, `PATCH /api/v1/cameras/{id}`, `GET /api/v1/cameras/{id}/health` (uses `assess_health_freshness()`, preserves `clock_sync_verified=false`), plus `GET /api/v1/vms/health` and `GET /api/v1/vms/cameras`.
  - `GET /api/v1/audit-logs` (append-only; `audit:read` only).
- **Detailed documentation:** See [Backend Architecture](../architecture/backend_architecture.md), [Database Schema](../database/schema.md), [Authentication & Authorization](../security/authentication_and_authorization.md), and [Person 3 Final Report](../PERSON_3_FINAL_REPORT.md).
