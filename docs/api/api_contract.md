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

`FramePacket` fields are `camera_id`, `frame`, `frame_index`, `capture_timestamp`, `arrival_monotonic`, `stream_epoch`, and optional `media_timestamp`. `capture_timestamp` is wall-clock time when the capture worker receives the frame; `arrival_monotonic` is a monotonic clock reading for age/latency and must not be persisted or compared across processes. `media_timestamp` is the source video's `CAP_PROP_POS_MSEC / 1000` position. It is `None` when non-finite or negative, or after the first frame when zero or earlier than the last accepted timestamp. No maximum forward jump is enforced. It is never an estimate from worker elapsed time. Bridge event/observation times continue using wall clock. `frame_index` restarts at one for a new epoch. Consumers must not compare frame indices across epochs. Only one consumer should call a camera's tracker at a time.

## Tracking and detection data

The compatibility tracking row is:

```json
{"id": 17, "box": [12, 20, 80, 190], "conf": 0.91}
```

Boxes are pixel xyxy coordinates. `id` is local to a tracker instance/stream epoch and is not a verified identity. `conf` is the detector confidence associated with the tracker output. YOLO confidence and IoU thresholds are configurable in `analysis.conf` and `analysis.iou`; `analysis.classes` optionally overrides the default person-only class list `[0]`. `get_performance_statistics()` separates inference calls/success/failures and elapsed time/FPS from tracking update calls/success/failures and elapsed time. Filter raw/kept/removed counts are operational counters, not accuracy scores.

## Status semantics

Camera status values include `connecting`, `online`, `offline`, `reconnecting`, `finished`, `stopped`, and `error`. `finished` means a finite local source reached EOF; final bridge completion additionally waits for per-camera processing and result queues to drain. `offline` means a live source is not producing frames and retry is pending. `epoch` is retained as a version 1 alias of `stream_epoch`/`tracker_epoch`. Legacy keys in `bridge_status.json` remain present; additive processing-worker status, restart counts, stop, error, bounded result-queue, clock-alignment/uncertainty (`clock_alignment_method`, `clock_offset_ms`, `clock_uncertainty_ms`, `clock_sync_verified`), source timestamp (`last_source_timestamp`, `last_processed_source_timestamp`, `timestamp_discontinuities`), and Technical Plan `CameraHealth` fields (`state`, `updated_at`, `last_frame_at`, `gap_intervals`, `health_ttl_seconds`) are published per camera. Top-level `processing_workers_stopped`, `updated_at`, `health_ttl_seconds`, `run_partial`, and `observation_segments` are additive. Consumers can call `video_processing.assess_health_freshness(status_payload)` to detect stale snapshots. `events.sqlite3` retains its `event_log` table and columns.

`coverage_gaps` rows identify the camera, gap type, wall-clock start/end, duration when measurable, missing frame count when applicable, and stream epoch. Queue-overflow losses are counted and observed through frame-index gaps. Credential values and complete source URLs are not written to status or events.

All cross-camera links, predictions, and room events retain their existing provisional/review semantics. Person 2 (`multi_camera_intelligence/`) extends cross-camera candidate links additively with `outcome` (`confirmed`, `rejected`, or `uncertain`), `clock_uncertainty_ms`, `coverage_gap_overlapping`, `reasons`, and clip `evidence_refs`, and exports versioned, idempotent `rule_events` (`event_id`, `rule_id`, `rule_version`, `zone_id`, `observed_interval`, `evidence_refs`, `quality_state`, `review_state`) alongside legacy v1 events in both offline `rule_events.json` and live `bridge_status.json` (`candidate_outcomes`, `rule_events`). Downstream components must not treat local or global provisional IDs as authorization or verified identity.

On a reported YOLO inference failure, `YoloTracker.recover_after_inference_failure(frame)` advances its ByteTrack instance with empty detections, preserving IDs while aging missed tracks. If that update fails, only that camera's tracker is recreated on its next processed frame. Injected tracker callables without this method are reset after a call failure. This policy does not recreate detections from the failed frame; repeated failures can age tracks out.
