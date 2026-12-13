# Troubleshooting

## Model file is missing

The bridge validates the local model path before processing. Put YOLO11n at `models/yolo11n.pt`, or set `analysis.model` to an existing local path. A legacy bare filename is also searched in `models/`. The bridge does not download weights during startup.

## Stream stays offline

Check that the configured environment variable exists and contains an RTSP/HTTP(S) URL. Credentials belong in the environment value, not in the config or output. OpenCV backend read-timeout support varies; `read_timeout_supported` indicates whether the current backend accepted the timeout request. Verify firewall, codec, stream availability, and backend logs outside the persisted status file.

## Local file reports finished

`finished` is expected at normal EOF. Use a supported video suffix and a path that exists. Relative local paths resolve from the JSON configuration's directory. Local playback is paced at the source FPS unless `ingestion.pace_file_sources` is set to `false`.

## Dropped frames or high frame age

The default queue favors recent video and discards the oldest queued frame when full. `dropped_frames` and `coverage_gaps` expose this behavior. Increase `queue_capacity` to absorb a short processing burst, reduce `analysis.imgsz` or increase `analysis.stride` to lower inference load, or use `drop_newest` when processing older queued frames is preferred. Queue capacity is per camera.

## Camera remains in reconnecting/offline state

The retry delay doubles up to `max_retry_interval`; a successful frame resets the delay. An active coverage gap appears in both the camera health record and top-level `coverage_gaps`, and closes when frames resume or the process stops. Local files never reconnect after EOF.

## Test collection tries hardware or downloads

Run `.\\.venv\\Scripts\\python.exe -m pytest -v` from the repository root. `pytest.ini` restricts discovery to `tests/`; developer diagnostics live under `tools/`. The real-video tracker integration is an explicit manual command (`tools/run_tracker_integration.py`) and requires local video and model weights.

## A capture thread does not stop promptly

The worker requests OpenCV's read timeout when available and tries releasing the capture after a bounded join. Some backend drivers can ignore both. `capture_workers_stopped` in final status reports each join result. If a thread remains alive, use a backend with read-timeout support or reduce the configured timeout; there is no portable Python API to forcibly cancel arbitrary native blocking reads.
