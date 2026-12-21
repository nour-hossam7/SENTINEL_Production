# Testing Guide

## Run from the repository root

```powershell
.\.venv\Scripts\python.exe -m pytest -v
.\.venv\Scripts\python.exe -m py_compile app.py citic_core.py live_bridge.py video_processing\capture.py video_processing\processing.py
.\.venv\Scripts\python.exe tools\run_tracker_integration.py
.\.venv\Scripts\python.exe tools\person1_condition_evaluation.py --start-frame 171 --frames 120 --device auto
```

`pytest.ini` scopes default discovery to `tests/`, keeping developer diagnostics under `tools/` out of the automated suite. Unit tests in `test_yolo_tracker.py` mock YOLO construction while exercising the real installed `BYTETracker`, whereas `test_real_yolo_bytetrack_integration.py` executes real local `models/yolo11n.pt` + ByteTrack inference on CITIC capture1 footage (skipping gracefully if local media/weights are absent). `test_person1_hardening.py` covers clock uncertainty, timestamp discontinuities, stale health TTL checks, bounded retries, and automatic worker restart supervision. Capture tests use deterministic fake sources and synthetic frames. `tools/run_tracker_integration.py` and `tools/person1_condition_evaluation.py` run extended diagnostics on local CITIC footage.

## What test results mean

- Synthetic/fake-source tests check queue policy, isolation, failure handling, epochs, timestamps, health, credential redaction, and bridge output compatibility. They do not validate an RTSP backend.
- The real local-video test exercises YOLO and ByteTrack against bundled footage. It measures execution and checks the output path; it is not mAP, IDF1, precision/recall, or person identity validation.
- A physical camera or RTSP server has not been validated by this project test suite.
- No separate clean environment was created to test dependency installation.

Tests use project `.venv`. `--basetemp .pytest_tmp -p no:cacheprovider` may be added if the host's default pytest temp/cache directory is not writable.
