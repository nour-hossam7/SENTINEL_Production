# Video ingestion configuration

Existing version 1 source configuration remains supported. Camera streams should use an environment variable reference (`env_var`) so credentials stay outside JSON. Local `path` values may be absolute or relative to the configuration file.

Optional top-level `ingestion` values:

| Key | Default | Meaning |
| --- | --- | --- |
| `queue_capacity` | `4` | Maximum queued frames per camera; must be positive. |
| `overflow_policy` | `drop_oldest` | `drop_oldest` favors live freshness; `drop_newest` preserves the queue backlog. Drops are counted. |
| `retry_interval` | `retry_seconds`, then `3.0` | Initial live-source retry delay in seconds. |
| `max_retry_interval` | at least `15.0` | Exponential retry cap in seconds. |
| `read_timeout_ms` | `5000` | Best-effort OpenCV read timeout request; support depends on backend. |
| `offline_timeout` | `10.0` | Time without a successful frame before health reports offline. |
| `pace_file_sources` | `true` | Pace local video playback to reported source FPS. |

The worker recognizes local files and marks EOF `finished`; live RTSP/HTTP sources retry. Capture workers are independent and use separate bounded queues. A slow capture read therefore does not hold another camera's queue lock or capture thread.

For local files, `FramePacket.media_timestamp` is the reported source position from OpenCV `CAP_PROP_POS_MSEC`, converted to seconds. It is `null` if non-finite or negative, or after the first frame if zero or earlier than the last accepted timestamp. No maximum forward jump is enforced. `capture_timestamp` remains the wall-clock receive time used for bridge events; `arrival_monotonic` is only for durations and latency.

Run deterministic ingestion tests with:

```powershell
.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider --basetemp .pytest_tmp_ingestion tests/test_video_processing.py
```

Then run the existing project suite with the same options and `tests` as the final argument. Avoid collecting developer utilities under `tools/`; webcam/video experiments are not unit tests and may initialize hardware or load local weights when run explicitly.
