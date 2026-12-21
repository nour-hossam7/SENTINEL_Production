# Camera health fields

`bridge_status.json` keeps its version 1 fields and extends each camera row additively.

| Field | Meaning |
| --- | --- |
| `camera_id` | Configured camera name. |
| `status` | `connecting`, `online`, `offline`, `reconnecting`, `finished`, `stopped`, or `error`. |
| `last_successful_frame_timestamp` | Wall-clock Unix timestamp for the most recently captured frame. |
| `last_frame_arrival_monotonic` | Monotonic timestamp for duration/age calculations; do not compare between processes. |
| `stream_epoch` / `epoch` | Connection generation; `epoch` remains for v1 readers. |
| `total_captured_frames` / `total_processed_frames` | Capture and bridge consumption counters, respectively. Legacy `frames` aliases processed frames. |
| `dropped_frames` | Frames removed under the bounded queue overflow policy and stale-epoch clearing. |
| `failed_reads` | Failed live reads; local EOF is not a failed read. A local file that opens but yields no frames is reported as an error. |
| `failed_open_attempts`, `connection_attempts` | Failed source opens and all open attempts, respectively. Open failures are never counted as failed reads. |
| `errors` | Legacy aggregate of tracker/inference errors, failed reads, and failed opens. The component counters above remain separate. |
| `reconnection_attempts`, `successful_reconnections` | Open attempts after an epoch existed, and reconnects that produced at least one valid frame. |
| `capture_fps`, `expected_fps`, `processing_fps` | Rolling actual capture FPS, source-reported expected FPS (`CAP_PROP_FPS`), and rolling processing FPS; `null` until valid data exists. |
| `queue_size`, `queue_capacity`, `queue_utilization` | Current bounded queue occupancy. |
| `queue_delay_seconds` | Monotonic time a frame waited in the camera's capture queue before processing started. |
| `processing_latency_seconds` | Monotonic time from frame arrival in the bridge queue through detector, feature processing, and optional preview completion. |
| `frame_age_seconds` | Monotonic time elapsed since the latest captured frame arrived. |
| `uptime_seconds`, `downtime_seconds` | Accumulated online duration and accumulated outage/offline duration (including any active outage). |
| `is_file_source`, `is_device_source` | Distinguishes finite local video files, local webcam devices (`device_index`), and network streams. |
| `detector` | Inference calls/success/failures and elapsed time/FPS, tracking update calls/failures, and raw/kept/removed counts when exposed by the tracker. |
| `last_error` | Safe error type or generic failure text; stream URLs and credentials are excluded. |
| `capture_backend_name`, `capture_backend_introspection_available` | Sanitized name returned by OpenCV for the opened capture, and whether that introspection succeeded. The name can be `null`. |
| `capture_backend_preference` | API preference used by the current capture path (`CAP_ANY`). |
| `timeout_parameters_requested` | Whether the worker attempted the parameterized VideoCapture constructor with timeout values. |
| `timeout_constructor_accepted` | `true` when that constructor returned an opened capture, `false` when the parameterized call was rejected, or `null` when acceptance could not be determined. This does not prove the backend enforces the timeouts. |
| `timeout_backend_support_documented` | Whether the selected backend is one for which OpenCV documents timeout-property applicability; `null` if backend introspection failed. |
| `timeout_behavior_verified` | Whether a blocking operation was empirically tested against a deadline. Currently always `false`; property readback is not verification. |
| `timeout_guarantee` | `not_requested`, `unknown_backend_unverified`, `backend_not_documented_for_timeouts`, or `unverified_cap_any`. None of these values asserts a hard timeout guarantee. |
| `read_timeout_supported` | Legacy compatibility field based only on positive `CAP_PROP_READ_TIMEOUT_MSEC` readback; it is not evidence of empirical timeout behavior. |
| `processing_worker_status` | Per-camera processing thread state such as `starting`, `running`, `finished`, `stopped`, `limit_reached`, or `error`. |
| `processing_worker_stopped` | Whether the per-camera processing thread has exited at the time of the snapshot. A false value may indicate a stalled call; threads cannot be forcibly cancelled safely. |
| `processing_worker_errors`, `processing_worker_last_error` | Safe worker error count and most recent processing-worker error description. Error text contains exception types only. |
| `processing_result_queue_size`, `processing_result_queue_capacity` | Current occupancy and fixed capacity of that camera's completed-result queue. Capacity matches capture queue capacity. |
| `processing_worker_restarts`, `capture_worker_restarts` | Count of automatic camera-local worker restarts performed by the bridge supervisor (bounded by `ingestion.max_worker_restarts`). |
| `state`, `updated_at`, `last_frame_at`, `tracker_epoch`, `gap_intervals` | Technical Plan `CameraHealth` contract fields (ISO-8601 UTC timestamps and normalized aliases alongside v1 fields). |
| `last_source_timestamp`, `last_processed_source_timestamp`, `source_timestamp_available` | Source media timestamp (`CAP_PROP_POS_MSEC / 1000.0`) captured and propagated per camera when available. |
| `timestamp_discontinuities`, `last_timestamp_discontinuity` | Count and details of detected backward/zero/large-forward source timestamp jumps or wall-clock steps; material jumps segment the stream epoch. |
| `clock_alignment_method`, `clock_offset_ms`, `clock_uncertainty_ms`, `clock_sync_verified` | Explicit clock alignment method, configured offset, estimated uncertainty (ms or `null`), and verification flag. |
| `health_ttl_seconds` | Time-to-live (seconds) used by `assess_health_freshness()` and `app.py` to detect stale `bridge_status.json` snapshots. |
| `max_retry_attempts`, `consecutive_retry_failures` | Optional retry attempt cap (`null` = unlimited) and current consecutive failure count. |
| `coverage_gaps` | Completed outage, frame-index, timestamp-discontinuity, and worker-restart intervals plus any active outage. |

Capture and inference FPS are operational indicators. They say nothing about object detection quality, track identity correctness, or cross-camera matching accuracy.

Capture workers retain at most the latest 200 completed outage records in memory. The bridge likewise keeps the latest 200 processed frame-index gaps; each published health snapshot includes at most 200 combined coverage records. This bounds health-history memory during long runs. Older gap details are not retained in the status history, while aggregate counters and the SQLite event log remain separate.

Capture FPS uses a rolling set of recent monotonic arrival times and is reset on a new epoch. Processing FPS uses recent per-camera worker completion times and is also reset on epoch changes. Both require at least two timestamps. Queue utilization is clamped to `[0, 1]`. Wall-clock timestamps are reserved for externally persisted event times; age, latency, uptime, and outage duration use monotonic time.
