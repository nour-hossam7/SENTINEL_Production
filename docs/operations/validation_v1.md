# SENTINEL V1 — Validation record (1 Nov 2026)

Historical snapshot: this record reflects the 1 Nov 2026 packaging environment and is superseded by the current record in `validation.md` (12 Dec 2026). Its older package availability and test counts are not current environment claims.

## Completed in packaging environment

- Core and V1 tests passed with `pytest` (16/16 at the time of writing).
- All 3 bundled original CITIC video files opened successfully; metadata checks verified 25 FPS and more than 4,000 frames each.
- Real-media file I/O smoke: 2 seconds of CITIC capture1 starting from 35 s, using mock detection adapter to isolate video pipeline; generated original annotated videos, global overlay MP4 files, candidate/event JSON, and synchronized-offset 3-view montage. Verified output MP4 decodability.
- Local live bridge smoke: 2 synthetic MP4 streams with mock tracker; wrote `bridge_status.json` and an SQLite database.
- Tested ambiguity ties, topology time gating, rejecting simultaneous appearances in separate rooms, splitting reused local IDs, restricted-room review alerts, invalid site configs, and live config secret handling.

## NOT completed / must be validated on actual user hardware

- No Ultralytics or Streamlit installed in this offline test environment; real YOLO/ByteTrack execution and Streamlit browser UI **not** run here.
- No deep person Re-ID ONNX weights bundled; similarity quality and person identity accuracy **not** measured.
- No live IP cameras or NVR available; RTSP reception, reconnection under real network loss, timestamp drift, scale/latency, long-running stability, access controls, and security monitoring are **not** field-tested.
- No calibrated MTMC IDF1, HOTA, precision/recall or false alarms per hour; a genuine cross-camera annotated evaluation set is required.
- Project not certified for production security. No organization-approved cybersecurity or privacy assessment.

See `../../README.md` and `../../data/CITIC/DATASET_SOURCE.txt` for current project context and dataset provenance.
