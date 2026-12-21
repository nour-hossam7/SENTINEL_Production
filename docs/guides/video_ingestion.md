# Video ingestion configuration

Existing version 1 source configuration remains supported. Each entry in `sources` configures exactly one of:
- `env_var`: environment variable name containing an authorized `rtsp://`, `rtsps://`, `http://`, or `https://` URL (so credentials stay outside JSON),
- `path`: local video file path (absolute or relative to the configuration file), or
- `device_index`: nonnegative integer index for an authorized local webcam device (e.g., `0`).

Optional top-level `ingestion` values:

| Key | Default | Meaning |
| --- | --- | --- |
| `queue_capacity` | `4` | Maximum queued frames per camera; must be positive. |
| `overflow_policy` | `drop_oldest` | `drop_oldest` favors live freshness; `drop_newest` preserves the queue backlog. Drops are counted. |
| `retry_interval` | `retry_seconds`, then `3.0` | Initial live-source retry delay in seconds. |
| `max_retry_interval` | at least `15.0` | Exponential retry cap in seconds. |
| `max_retry_attempts` | `null` | Optional positive integer capping consecutive live open/read retry failures before marking camera `error`. |
| `max_worker_restarts` | `3` | Maximum automatic camera-local restarts for a crashed capture or processing worker. |
| `read_timeout_ms` | `5000` | Best-effort OpenCV open/read timeout request; behavior depends on the selected backend. |
| `offline_timeout` | `10.0` | Time without a successful frame before health reports offline. |
| `health_ttl_seconds` | `5.0` | Health snapshot freshness TTL checked by `assess_health_freshness()` and `app.py`. |
| `max_timestamp_jump_sec` | `5.0` | Forward source-media timestamp jump threshold (seconds) that records a `timestamp_discontinuity` and starts a new tracker epoch (`null` disables). |
| `clock_alignment_method` | `host_wall_clock_unverified` | Clock alignment provenance (`host_wall_clock_unverified`, `ntp`, `ptp`, `configured_offset`, `source_pts`). |
| `clock_offset_ms` | `0.0` | Configured per-camera clock offset in milliseconds. |
| `clock_uncertainty_ms` | `null` | Estimated clock uncertainty in milliseconds (`null` when unverified). |
| `pace_file_sources` | `true` | Pace local video playback to reported source FPS. |

The worker recognizes local files and marks EOF `finished`; live RTSP/HTTP sources retry. Capture workers are independent and use separate bounded queues. A slow capture read therefore does not hold another camera's queue lock or capture thread.

The live bridge also starts one `CameraProcessingWorker` per camera. Each consumes that camera's capture queue in FIFO order and owns a detector model, tracker, and model-backed feature extractor where configured. Its result queue is bounded to the capture queue capacity. Completed results are never discarded: timed puts wait while the coordinator drains result queues round-robin. If processing falls behind, that camera's capture queue eventually applies the existing `overflow_policy`; the result queue does not silently lose completed observations. A slow central aggregation or SQLite/status write can backpressure all result queues.

The bridge remains the only owner of aggregate observations, status publication, and SQLite writes. For finite files, EOF is complete only after the capture queues, in-flight processing, and result queues have drained. The existing `max_frames` parameter remains a global limit over stride-selected frames, reserved safely across processing threads.

The live bridge loads model-backed detector and feature-extractor instances sequentially during setup, then assigns separate instances to cameras. This avoids concurrent calls to one shared YOLO model, but resident model memory grows with camera count and GPU contention can increase. Benchmark the target camera count/device and watch for initialization failures or CUDA out-of-memory errors. HSV extraction has no model allocation.

Processing uses threads. One camera's ordinary slow processing or raised exception no longer holds another camera's processing loop, but Python cannot safely cancel an arbitrary blocked native tracking/post-processing call. A stuck worker is reported and the bridge uses a bounded join; it may remain alive as a daemon thread until process exit. Process isolation remains a future option if forceful cancellation or a hard processing deadline is required.

Timeout health metadata distinguishes whether timeout parameters were requested, whether the parameterized constructor returned an opened capture, and whether timeout behavior was empirically verified. `timeout_behavior_verified` remains `false`: a successful constructor or a positive `cap.get()` property readback does not prove that a blocked native call will return within the requested timeout. The existing `read_timeout_supported` field is retained for compatibility and means only that the OpenCV property read back as positive. OpenCV backend introspection is best-effort; the selected backend name may be `null` if the API is unavailable or fails. The worker currently requests `CAP_ANY`, which does not provide a verified timeout guarantee; health metadata reports backend applicability separately.

OpenCV timeout properties are backend-dependent. A Python thread cannot safely cancel an arbitrary native `VideoCapture.open()` or `read()` call that remains blocked, and concurrent `release()` is only a best-effort unblock attempt. Hard recovery deadlines would require a future supervised child-process capture option; that is not implemented in this architecture.

For local files, `FramePacket.media_timestamp` is the reported source position from OpenCV `CAP_PROP_POS_MSEC`, converted to seconds. It is `null` if non-finite or negative, or after the first frame if zero or earlier than the last accepted timestamp. Forward source-timestamp jumps exceeding `max_timestamp_jump_sec` (default `5.0s`, `null` to disable), backward source jumps, and backward wall-clock steps (> `0.5s`) record a `timestamp_discontinuity` gap and increment `stream_epoch`. `capture_timestamp` remains the wall-clock receive time used for bridge events; `arrival_monotonic` is only for durations, queue delay, and latency.

Run deterministic ingestion tests with:

```powershell
.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider --basetemp .pytest_tmp_ingestion tests/test_video_processing.py
```

Then run the existing project suite with the same options and `tests` as the final argument. Avoid collecting developer utilities under `tools/`; webcam/video experiments are not unit tests and may initialize hardware or load local weights when run explicitly.
