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
| `capture_fps`, `processing_fps` | Rolling estimates; `null` until a valid interval exists. |
| `queue_size`, `queue_capacity`, `queue_utilization` | Current bounded queue occupancy. |
| `processing_latency_seconds` | Monotonic time from frame arrival in the bridge queue through detector, feature processing, and optional preview completion. |
| `frame_age_seconds` | Monotonic time elapsed since the latest captured frame arrived. |
| `uptime_seconds` | Accumulated time between successful capture connection and disconnection. |
| `detector` | Inference calls/success/failures and elapsed time/FPS, tracking update calls/failures, and raw/kept/removed counts when exposed by the tracker. |
| `last_error` | Safe error type or generic failure text; stream URLs and credentials are excluded. |
| `coverage_gaps` | Completed outage intervals and the current active outage, when any. |

Capture and inference FPS are operational indicators. They say nothing about object detection quality, track identity correctness, or cross-camera matching accuracy.

Capture workers retain at most the latest 200 completed outage records in memory. The bridge likewise keeps the latest 200 processed frame-index gaps; each published health snapshot includes at most 200 combined coverage records. This bounds health-history memory during long runs. Older gap details are not retained in the status history, while aggregate counters and the SQLite event log remain separate.

Capture FPS uses a rolling set of recent monotonic arrival times and is reset on a new epoch. Processing FPS uses recent bridge frame completion times and is also reset on epoch changes. Both require at least two timestamps. Queue utilization is clamped to `[0, 1]`. Wall-clock timestamps are reserved for externally persisted event times; age, latency, uptime, and outage duration use monotonic time.
