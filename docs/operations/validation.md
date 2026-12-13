# Current validation record — 12 Dec 2026

This record supersedes the earlier environment notes in `validation_v1.md`. It reports only checks actually run in the repository's existing `.venv`; no dependency installation or model download was performed for this verification.

## Environment inspected

- Python 3.12.10
- OpenCV Python package 5.1.0.95 (`cv2` 5.1.0)
- NumPy 2.5.5
- PyTorch 2.14.1+cu126; `torch.cuda.is_available()` returned `True`
- Ultralytics 8.4.235
- pytest 9.2.0
- PyYAML 6.0.4

## Validation performed

- Project tests were run from the root with `pytest.ini` restricting collection to `tests/`: **57 passed in 9.70 seconds** with `.venv\Scripts\python.exe -m pytest -v -p no:cacheprovider --basetemp .pytest_tmp_restructure`. The default pytest temporary directory was inaccessible in this environment.
- Python compile checks covered the modified app, tracker, bridge, capture module, and focused tests.
- Constructor tests mock YOLO initialization, CUDA availability, and BYTETracker construction; no weights were downloaded. Tracker integration tests also use the installed real Ultralytics `BYTETracker`.
- Deterministic capture tests cover bounded queue policies, local EOF and invalid files, pacing, source timestamps, reconnect epochs, stale packet removal, active/completed outages, blocked-read shutdown, camera-specific tracker reset through `run_bridge()`, and camera-local recovery after an inference failure.
- Bridge tests confirm legacy status fields, atomic JSON publication, and the existing `events.sqlite3` `event_log` columns.
- A 1500-frame YOLO/ByteTrack integration was run on the bundled HallWide video. This validates execution and operational counters only; it does not establish accuracy.
- Frames 706–710 were processed sequentially with the same local video/model/settings. Each reported one duplicate removal and one continuing local tracker ID. This is a targeted filter check, not an identity accuracy result.

## Real-video measurement

Latest observed HallWide run: 1500 frames processed, 871 tracked detections, 11 local IDs, 925 raw detections, 893 kept detections, and 32 duplicate detections removed. The tracker measured 30.7271 seconds of model inference time, equivalent to 48.817 inference calls/second for that run on `device="auto"` with CUDA available. All 1500 inference calls and all 1500 tracking updates succeeded. This number excludes end-to-end application overhead and is not a multi-camera real-time guarantee.

No mAP, precision/recall, IDF1, HOTA, cross-camera identity accuracy, or security-event accuracy is claimed. CITIC floor-position ground truth is not camera bounding-box/identity annotation.

## Not validated

- No physical camera, RTSP endpoint, NVR, or real network interruption was available. RTSP support and reconnect behavior were tested with deterministic fake capture sources only.
- OpenCV read/open timeout behavior depends on the active backend. The bridge reports whether the backend accepted a timeout request; forced cancellation of every native blocking read is not portable.
- No separate clean environment was created. The installed versions above were inspected and used as-is.
- CUDA inference was exercised through `device="auto"`; a real CPU inference run was not performed. CPU selection/fallback behavior is unit-tested with mocks.
- No VMS/SIEM service, authentication/RBAC, production deployment, or privacy/security certification was tested.

## Dataset provenance

The bundled capture1 recordings and ground-truth files are project data. Their provenance and license information remain in the dataset metadata and prior validation record. The integration tests did not modify the original videos, model weights, or dataset annotations.
