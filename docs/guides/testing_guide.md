# Testing Guide

## Run from the repository root

```powershell
\.venv\Scripts\python.exe -m pytest -v
\.venv\Scripts\python.exe -m py_compile app.py citic_core.py live_bridge.py video_processing\capture.py
\.venv\Scripts\python.exe tools\run_tracker_integration.py
```

`pytest.ini` scopes default discovery to `tests/`, keeping developer diagnostics under `tools/` out of the automated suite. The focused tracker tests mock the YOLO constructor and CUDA availability, while direct integration tests use the installed real `ultralytics.trackers.byte_tracker.BYTETracker`. Capture tests use deterministic fake sources and synthetic frames. The bundled-media test checks available CITIC videos. `tools/run_tracker_integration.py` uses the local HallWide MP4 and model weights.

## What test results mean

- Synthetic/fake-source tests check queue policy, isolation, failure handling, epochs, timestamps, health, credential redaction, and bridge output compatibility. They do not validate an RTSP backend.
- The real local-video test exercises YOLO and ByteTrack against bundled footage. It measures execution and checks the output path; it is not mAP, IDF1, precision/recall, or person identity validation.
- A physical camera or RTSP server has not been validated by this project test suite.
- No separate clean environment was created to test dependency installation.

Tests use project `.venv`. `--basetemp .pytest_tmp -p no:cacheprovider` may be added if the host's default pytest temp/cache directory is not writable.
