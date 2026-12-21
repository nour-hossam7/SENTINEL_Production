# Person 1 — Computer Vision and Video Processing Validation

**Audit date:** 13 December 2026
**Scope:** local YOLO person detection, ByteTrack and BoT-SORT diagnostics, frame ingestion, camera health, tests, and associated packaging/documentation.
**Verdict:** **PARTIALLY COMPLETE**. Automated and local-recording validation passed. Accuracy claims and physical-camera validation remain blocked by missing annotations and unavailable hardware/infrastructure.

## 1. Initial repository audit

At the start of this task, `git status --short` was clean. The repository had the root Streamlit app and analytics core, a separate live bridge, per-camera capture workers, ByteTrack and BoT-SORT configs and webcam tools, five test modules, Windows launchers, one `requirements.txt`, and architecture/API/operations documentation. It did not yet include a Person 1 report, reproducible detection-operation report, or same-frame tracker comparison tool.

The current source tree keeps application modules at the repository root for compatibility. Local `models/`, video data, and generated `outputs/` are intentionally excluded from version control. The three supplied capture1 videos are supplemented in the local working environment by HallSeg and Showroom captures; only the capture1 videos are guaranteed by the repository's bundled-media tests.

## 2. Files inspected

- Core runtime: `app.py`, `citic_core.py`, `live_bridge.py`, `site_security.py`, `video_processing/capture.py`, `video_processing/__init__.py`.
- Detection/tracking: `configs/custom_bytetrack.yaml`, `configs/custom_botsort.yaml`, `tools/webcam_bytetrack_test.py`, `tools/webcam_botsort_test.py`, `tools/run_tracker_integration.py`, `tools/real_tracking_diagnostics.py`, and detector/tracker inspection tools under `tools/`.
- Tests: all modules under `tests/`, including capture, bridge failure/reconnect, tracker contract, and real-media tests.
- Packaging/operations: `requirements.txt`, `pytest.ini`, `.gitignore`, `START_WINDOWS.bat`, `START_LIVE_WINDOWS.bat`, and relevant setup scripts.
- Documentation: README, API contract, architecture, camera health, video ingestion, installation/testing, troubleshooting, validation history, and dataset metadata.

## 3. Implementation and changes

### Detection

`YoloTracker` resolves model paths locally and checks that the weights file exists before constructing Ultralytics YOLO. A missing file raises a clear `FileNotFoundError`; this path does not substitute an online model. The offline `run_analysis()` path shares one detector across its serial per-camera tracker wrappers; `live_bridge.py` instead gives each independent processing worker its own detector model and ByteTrack state. Default classes are `[0]` (person), confidence defaults to `0.25`, device `auto` selects CUDA when available and CPU otherwise, and explicit unavailable CUDA requests fail clearly. The tracked output contract remains:

```json
{"id": 17, "box": [12, 20, 80, 190], "conf": 0.91}
```

The output box is pixel `xyxy`; `id` is tracker-local and `conf` is a detector confidence. The existing constructor and behavior tests cover missing weights, confidence/device validation, clipping, detections, and output shape.

Added `tools/person1_detection_evaluation.py`. It checks for the local weights first, processes approved local video files, and writes frame CSV plus timestamped JSON summaries under `outputs/person1/detection/`. It reports number of detections, confidence distribution, inference time/FPS, and end-to-end processing FPS. The dataset GT contains world/floor positions rather than camera boxes, so the report writes precision/recall/F1 and FP/FN as unavailable (`null`); it does not manufacture labels.

### Tracking and local-ID scope

- A **local Track ID** is an Ultralytics tracker label for one tracker instance. It is not a person identity.
- A **Camera ID** names the source handled by that tracker.
- A **Tracker Epoch** changes on stream reconnect. The live observation key includes camera and epoch, e.g. `CAM:E2:L4`, preventing a newly reset tracker ID from colliding with a previous stream generation.
- A **Track Segment ID** is produced when offline tracklet summarization splits a reused local ID after an idle interval; suffixes such as `:S2` are segment labels, not global identities.

The ByteTrack YAML retains the required settings unchanged: high `0.25`, low `0.1`, new `0.25`, buffer `90`, match `0.8`, and fused score enabled. The installed Ultralytics `BYTETracker` assigns this value to `max_frames_lost` and removes a lost track when `frame_id - end_frame > max_frames_lost`. Each call to `update()` advances one tracker frame; the buffer is therefore **90 tracker updates**, not a fixed number of seconds. The number of seconds depends on the video rate and sampling stride, and no wall-clock re-entry duration is guaranteed.

When detections return within this buffer and pass ByteTrack's normal motion/overlap association, the lost track can be reactivated with its prior local ID. A real installed-tracker synthetic regression confirms same-ID recovery after a 30-update gap. Association may fail before expiry when detections do not fit the predicted motion/overlap. Beyond the buffer, ByteTrack removes the lost track; the same-position returning detection then gets a new ID (verified after 91 missed updates). No appearance-based same-camera re-identification has been added: the repository has no dedicated person-ReID weights, and generic YOLO detector embeddings are not validated person identity evidence. The system does not force a match after expiry or weak association, which avoids adding heuristic identity claims; ordinary geometric tracker association can still make ID switches or false associations, and identity error rates have not been measured. A separate test confirms two spatially separated tracks remain distinct across consecutive updates, but this synthetic test is not a visually similar-person or identity-ground-truth evaluation. New videos and reconnect epochs use a fresh tracker for the affected source only. The webcam diagnostics record first/last seen frames, observation counts, disappear/reappear flags and per-frame ID lists.

BoT-SORT remains a separate diagnostic; production `YoloTracker` continues using the shared ByteTrack YAML. The BoT-SORT config uses `with_reid: True` and explicitly points to the local `models/yolo11n.pt` encoder. Inspection of the installed Ultralytics 8.4.235 source showed that `BOTSORT.init_track` calls its configured encoder with the image and detection boxes. Its explicit `.pt` encoder uses the YOLO embedding path on detection crops. This avoids depending on `model: auto` and native predictor feature handoff. A direct BOTSORT update and the same-frame comparison run verified encoder initialization and feature creation on CPU and CUDA. These are generic YOLO detector embeddings, not features from a model trained for person Re-ID; they do not establish identity.

Added `tools/compare_trackers.py`. Each selected frame is detected once with the same local YOLO11n weights, person class, confidence `0.25`, image size `640`, and device. The same CPU `Boxes` detection object is supplied to the independent ByteTrack and BoT-SORT instances. Per-frame IDs and observable track spans/gaps are saved below `outputs/person1/tracking/`. It reports shared inference cost, per-tracker update cost, estimated single-tracker pipeline FPS, process CPU time, sampled process RSS and PyTorch allocated GPU memory when available.

No identity labels are available. The comparison explicitly omits ID switches, IDF1, HOTA, identity fragmentation accuracy, false associations, and missed-person identity metrics. A number of IDs and a longest observed span are descriptive tracker outputs only.

### Ingestion and camera health

`CameraManager` creates an independent capture thread and bounded queue per camera. Queue policy is `drop_oldest` by default; `drop_newest` is also supported. Drops are counted, and processed frame-index discontinuities become coverage gaps. Live sources retry with capped exponential backoff. Local files stop at EOF. A reconnect advances the stream epoch and causes only that camera's tracker to be recreated. On a YOLO inference error, the affected ByteTrack is advanced with an empty frame when supported; a failed recovery or a tracking/unknown-stage error causes camera-local reset. Other camera workers and trackers continue independently.

Capture health tracks connection state, last successful wall timestamp, monotonic arrival, queue occupancy, dropped frames, failed opens/reads, reconnect counts, FPS, latency, uptime and coverage gaps. The bridge publishes periodic snapshots even when no frame arrives; offline status is derived from the configured no-frame timeout. `updated_unix` is the status snapshot update time. Source-media position, local wall-clock receipt time and monotonic duration/latency are distinct. The project does not claim UTC synchronization or measured clock uncertainty for cameras.

Audit finding fixed: completed capture outage histories and processed bridge frame-gap histories previously accumulated without an in-memory bound. Both now retain at most the latest 200 records; published coverage history remains capped at 200. Two regression tests exercise both bounds. This does not change the status field names or SQLite schema.

Timeout behavior depends on the active OpenCV backend. Shutdown attempts bounded joins and best-effort release but cannot portably cancel every possible stuck native read. Fake-source tests do not establish physical RTSP/NVR behavior.

### Per-camera processing isolation

`live_bridge.py` starts one processing worker per camera. Each worker consumes that camera's FIFO capture queue, owns its tracker, detector model, optional model-backed feature extractor, health state, and bounded result queue. Model-backed resources initialize sequentially; frames are not passed concurrently through a shared detector. The central bridge coordinator alone aggregates observations, updates SQLite, writes `bridge_status.json`, and performs final reporting. The public `run_bridge(config_path, max_frames=0, tracker_factory=None, output_dir=None)` call and `tracker_factory(camera_id, settings)` injection contract are preserved.

Result queues use the configured capture queue capacity. Workers use timed blocking puts and retain completed results until the coordinator drains them; this backpressure can cause the existing capture queue overflow policy to drop newer or older capture packets under sustained overload. The coordinator drains results during shutdown, and finite sources finish after the capture queue and admitted processing work are drained. A reconnect advances only the affected camera's epoch, recreates that camera's tracker, and reuses its detector model. Processor failures are reported per camera; synthetic tests verify a slow or failing camera does not stop another camera under normal thread scheduling.

This design loads one detector per camera, plus one model-backed feature extractor per camera when configured. Memory therefore grows with camera count and GPU allocations may contend or exhaust available VRAM. Threads do not safely cancel arbitrary blocked native calls or Python code that never returns. Shutdown reports a processor that exceeds its join deadline; hard recovery deadlines would require a future supervised child-process capture/processing design, which is not implemented here.

### Dependencies, model, and encoders

The project maintains one `requirements.txt`. It now pins `ultralytics==8.4.235` because tracker internals and BoT-SORT encoder routing are version-sensitive, and explicitly includes `lap>=0.5.12,<0.6` for the assignment solver. PyTorch remains a separately selected CPU/CUDA build to avoid imposing an incompatible wheel. OpenCV, NumPy, PyYAML, and `imageio-ffmpeg` are listed. The installed imageio FFmpeg binary advertises `libx264`.

Validated local model: `models/yolo11n.pt`, size 5,613,764 bytes, SHA-256:

```text
0EBBC80D4A7680D14987A577CD21342B65ECFD94632BD9A8DA63AE6417644EE1
```

The model is local-only and remains ignored by Git. Core and standalone diagnostics check the path before loading. Optional ResNet18 mode uses ImageNet weights and may fetch those if absent from the local Torch cache; that optional path is not required for the default HSV analysis. Optional ONNX Re-ID requires a separately supplied local model and compatible preprocessing.

## 4. Environment and validation evidence

### Environment observed

| Component | Observed version/state |
|---|---|
| OS | Windows |
| Python | 3.12.10 |
| OpenCV | 5.1.0 (`opencv-python` package 5.1.0.95) |
| NumPy | 2.5.5 |
| PyTorch | 2.14.1+cu126; CUDA available |
| torchvision | 0.29.1+cu126 |
| Ultralytics | 8.4.235 |
| PyYAML | 6.0.4 |
| pytest | 9.2.0 |
| lap | 0.5.14 |
| imageio-ffmpeg | 0.8.2; packaged FFmpeg v9.0.2, `libx264` listed |
| Pillow | 13.0.0 installed; `requirements.txt` currently allows `>=10,<13`, so this local environment is outside that manifest constraint |
| Model | Local `models/yolo11n.pt`; SHA-256 above |

`pip check` reported no broken installed-package requirements, though it does not check the project manifest as a whole. Core CV imports, YAML and tracker libraries work. The installed Pillow 13.0.0 is outside the project's declared Pillow `<13` range. **Streamlit, pandas, and Plotly are absent from this existing `.venv`**, despite being in `requirements.txt`; therefore the Streamlit UI was not launched. No dependencies were installed. A separate clean environment was not created because installation would require downloading packages and selecting a separate PyTorch build; this remains unverified. `START_WINDOWS.bat` would detect its missing imports and attempt dependency installation, so it was inspected but not run. `live_bridge.py --help` was run successfully; the live launcher was not run against camera endpoints.

### Automated tests and checks

Executed checks:

- Historical test and compilation counts have been superseded by the final completion pass in section 9.
- Parsed every project YAML and JSON configuration successfully.
- `live_bridge.py --help`, `tools/person1_detection_evaluation.py --help`, and `tools/compare_trackers.py --help` all succeeded.
- Ran `validate_setup.py`; it confirmed the installed CV/model packages and reported the missing UI packages listed above. `pip check` reported no broken installed-package requirements.
- FFmpeg encoder enumeration succeeded and showed `libx264`.
- `git diff --check` completed without whitespace errors (Git emitted line-ending normalization warnings for existing CRLF files).

The automated camera tests use deterministic mocks/files; they verify isolation, queue bounds, outage and reconnect state, frame/timestamp behavior, and bridge contracts. They do not claim physical camera validation.

### Detection evaluation: observed operational results

Command:

```powershell
.\.venv\Scripts\python.exe tools/person1_detection_evaluation.py --max-frames 300 --device auto
```

On the observed CUDA device, the command processed the first 300 decoded frames of each of five local capture1 video files (1,500 frames total): 474 person detections, 27.4327 seconds measured inference, 54.679 inference calls/second, and 45.554 end-to-end sampled processing frames/second. Confidence distribution across returned detections: min 0.2501, median 0.8370, p90 0.9177, max 0.9455. The first 300 frames of PC, PF and Showroom produced zero detections; this says nothing about missed people because there are no image labels and the sample may contain no visible people. HallSeg returned 290, HallWide 184. These are run-specific operational summaries, not accuracy results.

Files were written under `outputs/person1/detection/` as timestamped CSV and JSON. Precision, recall, F1, false positives and false negatives were not measured.

### ByteTrack vs BoT-SORT observed comparison

GPU command:

```powershell
.\.venv\Scripts\python.exe tools/compare_trackers.py --max-frames 120 --device auto
```

On the same first 120 HallWide frames and 56 detections, estimated ByteTrack pipeline throughput was 40.949 frames/second; BoT-SORT with explicit YOLO crop embeddings was 25.372 frames/second. Tracker update times were 0.0964 seconds and 1.8956 seconds, respectively. Observed unique local IDs were 3 and 1. Process CPU time was 10.61 seconds over 4.87 seconds elapsed (about 2.18 average CPU cores). Process RSS sampled after frames peaked at about 1.53 GB; PyTorch allocated GPU peak was about 104 MB. These values are from one short run, include runtime/environment effects, and do not indicate which tracker was more accurate.

CPU command:

```powershell
.\.venv\Scripts\python.exe tools/compare_trackers.py --max-frames 120 --device cpu
```

This also completed with 120 frames and 56 detections. Estimated pipeline throughput was 13.792 frames/second for ByteTrack and 8.817 for BoT-SORT; sampled process RSS peaked at about 939 MB. Process CPU time was 106.81 seconds over 13.85 seconds elapsed (about 7.71 average CPU cores), reflecting threaded CPU work. No identity or quality metric can be computed from these outputs.

Each comparison writes a timestamped per-frame CSV and JSON summary below `outputs/person1/tracking/`. CPU timing and RSS are process-level observations; RSS sampling may miss brief peaks, and PyTorch GPU allocation omits some driver/context memory.

The detection report is `outputs/person1/detection/detection_summary_20261213T153718Z.json` with corresponding `detection_frames_20261213T153718Z.csv`. The final comparison summaries are `outputs/person1/tracking/tracker_comparison_summary_20261213T154232Z.json` (CPU) and `tracker_comparison_summary_20261213T154316Z.json` (CUDA), with matching frame CSVs. Earlier exploratory comparison outputs remain in the same ignored output folder. The first CUDA comparison attempt exposed a CUDA-to-NumPy boundary error and left a header-only `tracker_comparison_frames_20261213T153802Z.csv`; after converting detections to CPU once, the comparison completed on CPU and CUDA. That initial partial file is retained as a run artifact.

## 5. Manual validation procedure

Run from the repository root with the project environment and local weights available.

### Webcam tracking

ByteTrack:

```powershell
.\.venv\Scripts\python.exe tools/webcam_bytetrack_test.py
```

BoT-SORT:

```powershell
.\.venv\Scripts\python.exe tools/webcam_botsort_test.py
```

Test separately with one person, then two people, a brief exit/return, partial occlusion, and different lighting. Record whether local IDs persist, split or switch; do not label a returned ID as the same real person without independent ground truth. The ByteTrack CSV is under `outputs/webcam_tracking/`; BoT-SORT uses `outputs/webcam_botsort/`. Press Q to stop. Both tools release the camera and destroy windows in `finally`.

### Camera failure/recovery

Only test with an authorized source. For a local deterministic check, use the fake-capture tests in `tests/test_video_processing.py`; they cover failed open/read, a stalled source, queue overflow, reconnect epochs, stale queued-frame removal, health gaps, and one-camera recovery while another proceeds. For a real stream, first confirm permission and a safe noncritical feed, observe `bridge_status.json`, interrupt that source only, then restore it. Verify its offline/reconnecting status, new epoch and camera-local tracker reset while the other source continues. No physical disconnect test was run in this audit.

### Multiple sources

Configure two authorized local video files in a copied test config, or use fake sources in tests. Give each source a distinct camera name. Cause one source to fail while the second keeps producing frames. Confirm independent queues/status, that only the failed camera reconnects/resets, and that frame gaps and errors identify the correct source. Do not place stream credentials in config files.

## 6. Remaining limitations

- CITIC GT has world-space positions, not per-camera detection boxes or identity labels. Precision/recall/F1, ID switches, IDF1, HOTA, false association, and missed-identity scores are not available.
- The operational detector sample is not stratified or hand-labeled for clear visibility, occlusion, multiple people, distance or lighting. Those scenarios need approved annotated clips for defensible evaluation.
- BoT-SORT uses generic YOLO11n crop embeddings. They are not person-ReID-trained. Appearance can fail or confuse similar clothing; no identity assurance is claimed.
- ByteTrack/BoT-SORT local IDs can change on lost-track expiry, poor overlap, reconnect, reset or process restart. Neither tool assigns one permanent ID to a person for a day.
- No physical webcam, RTSP/NVR endpoint, actual network interruption, long-running day test, or camera clock synchronization test was performed.
- The current `.venv` lacks Streamlit/pandas/Plotly; app UI startup and clean installation are blocked until dependencies are installed in a suitable environment.
- OpenCV native timeout and forced cancellation remain backend-dependent. `libx264` is present in the bundled FFmpeg, but a browser playback matrix was not tested.
- CPU/GPU performance numbers are local short-run measurements and are not deployment capacity guarantees.

## 7. Definition of Done matrix

| Area | Status | Evidence / remaining work |
|---|---|---|
| Local YOLO11n, missing-file validation, no silent download in core/evaluation/webcam paths | PASS | Local model loaded on video; prechecks and constructor validation inspected/tested. |
| Person class, confidence, box/confidence output contract, device validation | PASS | Existing unit tests and operational evaluation; local CPU and CUDA modes exercised. |
| Detection precision/recall/F1 and FP/FN | BLOCKED | No image-space detection labels; report leaves them null. |
| Approved sample detection conditions stratified by lighting/occlusion/distance | PARTIAL | Real local videos sampled, but no curated scenario annotations. |
| ByteTrack output, persistent per-call tracking, multi-person behavior | PASS | Existing detector/tracker tests and same-frame video run. |
| Lost-track expiry / new local ID after expiration | PASS | New real ByteTracker regression test with configured buffer. |
| BoT-SORT independent config, encoder init, feature extraction, CPU/CUDA execution | PASS | Direct update and same-frame comparison runs on CPU and CUDA. |
| Tracker identity accuracy comparison (ID switches, IDF1, HOTA, false links) | BLOCKED | No labeled image identity ground truth; no unsupported metrics reported. |
| Camera/epoch/segment ID separation and reconnect reset | PASS | Namespaced keys, tracklet segment suffix, bridge epoch implementation and reconnect tests. |
| Lifecycle timestamps/events for analytics and diagnostic track summaries | PARTIAL | Tracklet times and webcam summaries exist; there is no durable per-track termination event stream contract. |
| Bounded per-camera queues, overflow/drop counts, frame gaps and source timestamps | PASS | Deterministic capture tests; added regression tests bound gap-history memory to 200. |
| Camera isolation, reconnects, health and failure reporting | PASS | Fake-source multi-camera/reconnect/bridge health tests pass. |
| Real physical camera, RTSP and real disconnect/reconnect | BLOCKED | No authorized hardware/source available; manual procedure supplied. |
| Python/dependency declaration, lap, model file, FFmpeg encoder | PASS | `pip check`, imports, model checksum, lap and `libx264` verified in existing environment. |
| Clean environment install | BLOCKED | Not created; network install and separate PyTorch selection not performed. Existing venv lacks UI packages. |
| Automated test suite and documentation | PASS | Final test/check outcomes are included in this report; manual procedure included. |

## 8. Files created or modified

Created:

- `tools/person1_detection_evaluation.py`
- `tools/compare_trackers.py`
- `tests/test_person1_diagnostics.py`
- `docs/PERSON_1_VALIDATION_REPORT.md`

Modified:

- `requirements.txt` (pins installed Ultralytics and declares `lap` explicitly)
- `README.md` (links and commands for diagnostics/report)
- `tools/webcam_bytetrack_test.py` and `tools/webcam_botsort_test.py` (explicit local weight/config validation before load)
- `tools/inspect_raw_detections.py` (local model/video checks before load)
- `tests/test_core.py` and `tests/test_yolo_tracker.py` (detector sharing with isolated trackers; lost-ID expiration regression)
- `docs/architecture/system_architecture.md` (shared detector model and independent per-camera tracker boundary)
- `video_processing/capture.py` and `live_bridge.py` (bound in-memory gap histories)
- `tests/test_video_processing.py` (gap-history bound regressions)
- `docs/operations/camera_health.md` (bounded history semantics)

Intentionally unchanged: `citic_core.py` detection/tracking output contract and duplicate thresholds, both tracker YAML settings, `app.py`, database schema, and public bridge/capture API. No Person 2/3/4 modules were modified.

## 9. Final completion and validation pass

The final audit includes the Person 1 detection/tracking code and tools, capture workers and per-camera bounded queues, OpenCV backend and timeout metadata, reconnect and timestamp handling, per-camera processing workers and bounded result queues, central bridge coordination, SQLite/status contracts, and EOF/shutdown handling. Inspection and automated contract tests confirmed that the SQLite `event_log` schema and existing bridge status keys remain present; processor health fields are additive. `run_bridge()` and `tracker_factory(camera_id, settings)` retain their public signatures/contracts. No hardware or manual camera test was performed during this pass.

Final fresh checks in the existing Windows `.venv`:

- Complete suite: `.venv\Scripts\python.exe -m pytest -v -p no:cacheprovider --basetemp .pytest_tmp_person1_final_completion` — **86 passed in 14.11 seconds**.
- Compilation: built-in `compile()` check on **33 Python files** — passed; it did not write bytecode.
- CLI smoke checks all returned successfully: `.venv\Scripts\python.exe live_bridge.py --help`, `.venv\Scripts\python.exe tools\inspect_raw_detections.py --help`, `.venv\Scripts\python.exe tools\person1_detection_evaluation.py --help`, and `.venv\Scripts\python.exe tools\compare_trackers.py --help`.
- `git diff --check` — passed; Git emitted only line-ending normalization warnings.
- The full suite includes tests for worker/model isolation, slow-camera progress, local failure, bounded queues and backpressure, FIFO/stride, reconnect-local tracker reset, failed-open recovery, backend/timeout reporting, and finite-file EOF draining. The tests use deterministic synthetic/fake capture where appropriate; they do not establish hardware reliability or detection accuracy.

Previously collected operational measurements remain those recorded in sections 4 and 5. They are short local runs, not capacity guarantees. Detection precision, recall, F1, false positives, and false negatives remain unmeasured because there is no image-space ground truth. Performance measurements were not repeated during this final pass. There is no cross-camera identity matching; that is Person 2 scope.

Final readiness remains **PARTIAL** as an evidence verdict: Person 1 implementation and automated checks pass, while labeled detection accuracy, physical camera/RTSP behavior, and deployment-scale performance remain unvalidated. OpenCV timeout enforcement is backend-dependent and best-effort; Python threads cannot safely cancel arbitrary blocked native calls. Per-camera model memory/GPU contention is a deployment consideration, and track IDs are not verified person identities.

## 10. Final Person 1 completion audit (14 December 2026)

This audit rechecked the working tree, tracking implementation, installed ByteTrack lifecycle, local model inventory, test code, generated outputs and current `outputs/videos/summary.json`. The batch summary reports all 15 videos successful. Every output was independently reopened and decoded to EOF during this audit; each decoded-frame count matched its summary record, and measured output FPS and resolution matched the reported source values. Source FPS and resolution were read from the corresponding local inputs and compared with summary/output values. Five sampled positions per video were compared against the same source frames; all 15 videos had an increase in pixels matching the generator's green annotation color at one or more sampled output frames. Generator source code draws confidence and local-ID text with each detection box, but sampled color checks validate overlays rather than OCR readability. These checks confirm that annotations were written, but they do not measure detection correctness or identity accuracy.

| Output video | Status | Decoded frames | Source/output FPS | Resolution | File size | Annotation sample | Errors |
|---|---|---:|---:|---:|---:|---|---|
| capture1/HallSeg.mp4 | success | 4,318 | 25/25 | 720x576 | 35,418,133 bytes | overlay found | none |
| capture1/HallWide.mp4 | success | 4,318 | 25/25 | 1280x720 | 64,052,109 bytes | overlay found | none |
| capture1/PC.mp4 | success | 4,319 | 25/25 | 1920x1080 | 150,220,370 bytes | overlay found | none |
| capture1/PF.mp4 | success | 4,318 | 25/25 | 1920x1080 | 72,688,537 bytes | overlay found | none |
| capture1/Showroom.mp4 | success | 4,318 | 25/25 | 1280x720 | 55,973,417 bytes | overlay found | none |
| capture2/HallSeg.mp4 | success | 4,941 | 25/25 | 720x576 | 41,242,297 bytes | overlay found | none |
| capture2/HallWide.mp4 | success | 4,941 | 25/25 | 1280x720 | 73,448,781 bytes | overlay found | none |
| capture2/PC.mp4 | success | 4,942 | 25/25 | 1920x1080 | 174,909,918 bytes | overlay found | none |
| capture2/PF.mp4 | success | 4,941 | 25/25 | 1920x1080 | 78,587,676 bytes | overlay found | none |
| capture2/Showroom.mp4 | success | 4,941 | 25/25 | 1280x720 | 64,160,123 bytes | overlay found | none |
| capture3/HallSeg.mp4 | success | 4,094 | 25/25 | 720x576 | 31,462,539 bytes | overlay found | none |
| capture3/HallWide.mp4 | success | 4,094 | 25/25 | 1280x720 | 61,187,017 bytes | overlay found | none |
| capture3/PC.mp4 | success | 4,095 | 25/25 | 1920x1080 | 141,450,352 bytes | overlay found | none |
| capture3/PF.mp4 | success | 4,094 | 25/25 | 1920x1080 | 77,044,165 bytes | overlay found | none |
| capture3/Showroom.mp4 | success | 4,094 | 25/25 | 1280x720 | 53,368,274 bytes | overlay found | none |

The supplied summary records `status: success`, `decoded_frames == frames_processed == source_frame_count`, and output metadata matching the source for every video. No partial MP4 is listed as a successful result. The `outputs/videos` folder also contains `capture1.zip` and `capture2.zip`; they were left untouched and are not part of the 15-video output set.

Fresh same-camera tracking tests added in this audit verify a returning track keeps its ID after 30 and 90 empty updates, the configured 90-update expiry produces a new ID after 91 missed updates, and two separated simultaneous tracks retain distinct IDs. The latter uses synthetic detections and does not validate visually similar people; reliable appearance-based re-identification requires separately supplied, appropriately trained person-ReID weights and identity-labeled validation data. No such local model was present. ByteTrack's supported continuity is therefore temporary lost-track association only, not durable identity across a full exit or all day.

Fresh final checks from the existing `.venv`:

- Focused tracker command: `$focused = Join-Path $env:TEMP 'sentinel_person1_reentry_final_rerun'; .venv\Scripts\python.exe -m pytest -v -p no:cacheprovider --basetemp $focused tests\test_yolo_tracker.py` — **30 passed in 3.44 seconds**.
- Full suite command: `$basetemp = Join-Path $env:TEMP 'sentinel_person1_final_rerun'; .venv\Scripts\python.exe -m pytest -v -p no:cacheprovider --basetemp $basetemp` — **97 passed in 16.43 seconds**.
- `compile()` over 35 project Python files passed without writing bytecode.
- `--help` passed for `live_bridge.py`, `tools/generate_person1_videos.py`, `tools/inspect_raw_detections.py`, `tools/person1_detection_evaluation.py`, and `tools/compare_trackers.py`.
- `pip check` reported no broken requirements; `git diff --check` passed with only Git line-ending normalization warnings.
- A separate clean environment was not created: this project requires choosing a platform-appropriate CPU or CUDA PyTorch build separately, and duplicating the existing large Torch stack was not practical for this audit. The existing `.venv` was not changed.
- The diagnostic script `tools/real_tracking_diagnostics.py` is a fixed-run script, not a CLI. An attempted `--help` smoke check started it and it wrote its configured ignored artifacts under `outputs/` (preview MP4, CSV diagnostics and debug frames). The process was stopped; those files were left in place and are not part of the validated `outputs/videos/` batch. No source, dataset, model, or `outputs/videos/` file was touched by this attempt.

The 15-video summary records CPU processing at a mean effective 12.709 FPS (range 10.4805–15.6934 FPS) over 66,768 frames and 5,299.67 processing seconds. This is below the sources' 25 FPS and does not support a real-time 25 FPS claim. CUDA is available in this environment (NVIDIA GeForce RTX 4060 Laptop GPU). Previously collected CPU/GPU measurements in section 4 were reviewed but not rerun: the short HallWide comparison reported 13.792 ByteTrack pipeline FPS on CPU and 40.949 FPS on CUDA, with a separate BoT-SORT comparison of 8.817 FPS CPU and 25.372 FPS CUDA. These are single short runs, not accuracy or deployment-capacity evidence. Physical camera/RTSP behavior, long-running day continuity, image-space detection metrics and identity metrics remain unverified.


## 11. Person 1 Hardening & Full Completion Pass (21 December 2026)

This pass closed every actionable Person 1 engineering gap identified in the audit against the SENTINEL Production Engineering Plan (pp. 2–8, 12–15):

1. **Packaging, Manifest & Licensing (`configs/model_manifest.json`, `configs/requirements-cv.lock.txt`, `requirements.txt`, `START_WINDOWS.bat`, `scripts/validate_setup.py`, `README.md`):**
   - Added machine-readable `configs/model_manifest.json` recording `models/yolo11n.pt` size (`5,613,764` bytes), SHA-256 (`0EBBC80D4A7680D14987A577CD21342B65ECFD94632BD9A8DA63AE6417644EE1`), provenance, **Ultralytics AGPL-3.0 / Enterprise** license notice, CITIC `CC BY-NC-SA 4.0` non-commercial notice, and `imageio-ffmpeg` `libx264` encoder metadata.
   - Aligned `requirements.txt` (`Pillow>=10,<14`, explicit `psutil>=5.9,<8`) with `.venv` and exported exact CV/tracking lockfile `configs/requirements-cv.lock.txt`.
   - Aligned `START_WINDOWS.bat` to Python 3.12 (with 3.11 fallback) and added `lap` and `yaml` to its import check.
   - Upgraded `scripts/validate_setup.py` to verify `lap`, `yaml`, `imageio_ffmpeg` (`libx264`), and `models/yolo11n.pt` SHA-256 against `configs/model_manifest.json`.
   - Enabled best-effort H.264 transcoding (`_h264_if_possible`) on offline per-camera local-ID videos in `citic_core.py` and added opt-in `--h264` support to `tools/generate_person1_videos.py`.

2. **Clock Sync/Uncertainty, Source Timestamps, Discontinuities & Stale-Health Freshness (`video_processing/capture.py`, `video_processing/__init__.py`, `live_bridge.py`, `app.py`):**
   - Added `CameraHealth` Technical Plan p. 7 fields (`state`, `updated_at`, `last_frame_at`, `tracker_epoch`, `gap_intervals`, `clock_alignment_method`, `clock_offset_ms`, `clock_uncertainty_ms`, `clock_sync_verified`, `health_ttl_seconds`) while preserving all v1 keys.
   - Propagated `media_timestamp`, `tracker_epoch`, and `clock_uncertainty_ms` into bridge observations, camera health (`last_source_timestamp`, `last_processed_source_timestamp`), and additive `observation_segments` contract rows.
   - Added explicit timestamp-discontinuity detection (non-positive source timestamps after frame 1, backward source jumps, configurable `max_timestamp_jump_sec` forward jumps, and backward wall-clock steps), counting discontinuities and segmenting the tracker epoch on material jumps.
   - Added `assess_health_freshness()` and wired stale-snapshot warnings plus `run_partial` alerts into `app.py` Tab 7.

3. **Bounded Retries & Automatic Camera-Local Worker Restart Supervision (`video_processing/capture.py`, `live_bridge.py`):**
   - Added optional `max_retry_attempts` to bound live reconnection retries when configured.
   - Added `CameraManager.restart_worker(camera_id)` and bounded `max_worker_restarts` (default `3`) supervision in `live_bridge.py` so crashed `CameraCaptureWorker` or `CameraProcessingWorker` instances are restarted camera-locally with a fresh tracker epoch and explicit `capture_worker_restart` / `processing_worker_restart` coverage gaps while sibling cameras continue uninterrupted.

4. **Configurable Tracker & Challenging-Condition Stress Evaluation (`citic_core.py`, `tools/person1_condition_evaluation.py`):**
   - Made `Settings.tracker_config` configurable, exposed `model_version`, `track_buffer_updates`, and `effective_track_buffer_sec_at_25fps` in `YoloTracker.get_performance_statistics()`, and made `min_box_width`/`min_box_height` configurable in `live_bridge.py`.
   - Executed `tools/person1_condition_evaluation.py --start-frame 171 --frames 120 --device auto` on `data/CITIC/capture1/HallWide.mp4` across 6 conditions (saved in `outputs/person1/conditions/condition_eval_20261220T231208Z.json`):

| Condition | Tracked Dets | Retention vs Baseline | Unique IDs | Median Conf | Max Bridged Gap | Inference FPS |
|---|---:|---:|---:|---:|---:|---:|
| `baseline` | 111 | 1.000 | 1 (`[1]`) | 0.8583 | 3 | 26.25 (incl. warmup) |
| `low_light` | 120 | 1.081 | 1 (`[1]`) | 0.8622 | 0 | 64.40 |
| `bright_glare` | 114 | 1.027 | 1 (`[1]`) | 0.8313 | 3 | 68.59 |
| `low_quality_blur_jpeg` | 120 | 1.081 | 1 (`[1]`) | 0.8633 | 0 | 60.42 |
| `small_distant_scale` (0.5x) | 120 | 1.081 | 1 (`[1]`) | 0.7624 | 0 | 69.49 |
| `partial_occlusion` (20-frame bar) | 94 | 0.847 | 1 (`[1]`) | 0.8370 | 20 | 74.53 |

5. **Expanded Automated Verification (`tests/test_real_yolo_bytetrack_integration.py`, `tests/test_person1_hardening.py`, `tests/test_bundled_real_media.py`):**
   - Full automated test suite: **107 passed** (including real local YOLO11n + `lap`-backed ByteTrack on real CITIC video and real two-camera `live_bridge.py` execution with previews, plus worker restart, clock/timestamp discontinuity, stale health freshness, retry-cap, and manifest checksum tests).
   - Fixed `tests/test_bundled_real_media.py` to assert the 3 guaranteed capture1 cameras (`HallWide`, `PC`, `PF`) as a subset rather than failing if optional cameras are absent.

6. **Remaining External / Hardware-Dependent Boundaries (Not Executable Without External Infrastructure):**
   - Physical IP camera / RTSP NVR field testing and OS-level hard timeout enforcement remain dependent on live camera hardware/network infrastructure.
   - Image-space detection/tracking accuracy metrics (`mAP`, precision/recall, `IDF1`, `HOTA`, ID-switch rate) remain dependent on acquiring camera-space labeled ground-truth annotations (CITIC MOT15 provides floor `(x, y, z)` only).
   - Clean-environment install of UI packages (`streamlit`, `pandas`, `plotly`) requires running `pip install -r requirements.txt` on a target host with package access.


## 12. UI Installation, Physical Webcam & Live Network-Stream Disconnect Verification (21 December 2026)

1. **Full `.venv` Alignment (`streamlit==1.68.0`, `pandas==2.3.3`, `plotly==6.9.0`):**
   - Installed missing UI dependencies into `.venv` without altering PyTorch CUDA `2.14.1+cu126` or `ultralytics==8.4.235`.
   - `pip check` reported `No broken requirements found.`
   - `validate_setup.py data\CITIC` reported **`[OK]` on all 13/13 packages** (10 core CV/tracking + 3 UI), `libx264=yes`, `models/yolo11n.pt` SHA-256 verified, and all 15 CITIC videos verified.
   - `app.py` verified via `streamlit.testing.v1.AppTest.from_file('app.py').run()` (`0` exceptions, all 8 tabs rendered) and live HTTP server probe (`/_stcore/health` → `200 ok`, `/` → `200`, `7,863` bytes).

2. **Physical Webcam Verification (`outputs/person1/webcam_live_verification.json`):**
   - Opened physical webcam index `0` (`MSMF`, `640×480`) and ran real `YoloTracker` (`models/yolo11n.pt`, `device=0` RTX 4060, `BYTETracker` + `lap 0.5.14`) across 30 live frames: `30/30` person detections, **1 persistent Track ID (`[1]`)**, `0` inference failures, `0` tracking failures (`0.0511s` total ByteTrack update time). No webcam images were saved to disk.

3. **Real Two-Camera Live Network-Stream Disconnect/Reconnect Test (`tools/live_stream_disconnect_test.py`):**
   - Uncovered and fixed a real Windows concurrent-reader bug in `live_bridge.py`: `_atomic_json()` and preview writes could fail with `[WinError 5] Access is denied` when `app.py` or a health poller held `bridge_status.json` open during `Path.replace()`. Added bounded retry helper `_replace_with_retry()` plus a regression test.
   - Re-ran two real localhost HTTP MJPEG streams (`FFMPEG` backend) streaming CITIC frames into `live_bridge.run_bridge()` with real `models/yolo11n.pt` + ByteTrack on GPU (`outputs/person1/live_stream_test/live_stream_disconnect_report_20261220T232848Z.json`):
     - Force-disconnected `CAM_01` at the TCP socket level after frame 7 (`CAM_02` at frame 8).
     - `CAM_01` logged `failed_reads: 1`, `failed_open_attempts: 2`, entered `reconnecting`, and recorded an explicit `3.281s` `capture_outage` gap.
     - While `CAM_01` was down, `CAM_02` continued uninterrupted (`8 → 33` frames during outage; `63` total frames, `101` detections, `stream_epoch: 1`, `0` reconnect attempts, `0` failures).
     - After restoring `CAM_01`, it reconnected cleanly (`stream_epoch: 2`, `successful_reconnections: 1`), created a fresh tracker instance (`18` post-reconnect frames @ `55.1` inf FPS, `0.032s` latency, `0` failures), wrote previews for both cameras, and flagged `run_partial: true`.

## 13. Clean-Environment Verification, Detection/MOT Evaluators & Multi-Camera Benchmark (21 December 2026)

1. **Clean Python 3.12 `.venv` Verification (Linux x86_64, 4 vCPU, 15.64 GB RAM, CPU-only):**
   - Created a fresh `.venv` from scratch, installed CPU PyTorch (`torch==2.16.0+cpu`, `torchvision==0.29.2+cpu`) and `requirements.txt` (`ultralytics==8.4.235`, `lap==0.5.14`, `opencv-python==5.1.0.95`, `imageio-ffmpeg==0.8.2`, `streamlit==1.68.0`, `pandas==2.3.3`, `plotly==6.9.0`, `psutil==7.2.2`, `pytest==9.2.0`).
   - `pip check` reported `No broken requirements found.`
   - `scripts/validate_setup.py` verified **11/11 core packages**, **3/3 UI packages**, FFmpeg `libx264=yes`, and **5/5 configuration files** (`custom_bytetrack.yaml`, `custom_botsort.yaml`, `site_example.json`, `live_cameras.example.json`, `model_manifest.json`), and exited non-zero honestly when gitignored `models/yolo11n.pt` was absent locally.
   - Compiled all **49 project Python files** cleanly (`py_compile`).

2. **Person 1 Engineering Additions & Hardening:**
   - Created `video_processing/evaluation.py`: exact COCO-style bounding-box detection evaluator (`evaluate_detections`: Precision, Recall, F1, mAP@0.5, mAP@0.5:0.95, FPR, FNR, latency percentiles, FPS), single-camera MOT evaluator (`evaluate_single_camera_tracking`: MOTA, MOTP, IDF1, HOTA, DetA, AssA, LocA, IDSW, Track Fragmentation, MT/PT/ML), and strict COCO JSON / MOT2D loaders that explicitly reject world-only CITIC MOT15 files.
   - Wired `--annotations`, `--conf`, `--iou`, `--imgsz`, `model_sha256`, `dataset_info`, and latency percentiles into `tools/person1_detection_evaluation.py` and `--gt-mot` + `model_sha256` into `tools/compare_trackers.py`.
   - Hardened `YoloTracker` (`imgsz` validation, 2D/3D frame shape validation, finite box/score filtering, per-frame duplicate/invalid active track ID protection, `reset()`, corrupt weight error wrapping, `model_sha256`), blocked silent runtime downloads in `ResNet18Features`, and added `get_appearance_backend_info()`.
   - Added integer webcam `device_index` support in `CameraCaptureWorker` and `live_bridge.py`, plus `expected_fps`, `downtime_seconds`, `queue_delay_seconds`, `timestamp_source`, and `clock_uncertainty_ms` propagation.

3. **Multi-Camera Pipeline Benchmark (`tools/benchmark_pipeline.py --cameras 1 2 4 --frames 40`):**
   - Saved artifact: `outputs/benchmarks/pipeline_benchmark_20261221T153557Z.json` (4 vCPU CPU-only host, unpaced local synthetic streams feeding real Ultralytics `BYTETracker + lap`, without local `models/yolo11n.pt`):
     - `1 camera`: `84.60` agg FPS, `1.70 ms` tracking latency, `13.3 ms` queue delay, `1.84 ms` event gen, `337.8 MB` RSS.
     - `2 cameras`: `106.60` agg FPS (`53.30` FPS/cam), `4.55 ms` tracking latency, `43.7 ms` queue delay, `2.68 ms` event gen, `345.4 MB` RSS.
     - `4 cameras`: `119.43` agg FPS (`29.86` FPS/cam), `22.38 ms` tracking latency, `202.6 ms` queue delay, `4.65 ms` event gen, `359.7 MB` RSS.
     - Simulated live-stream disconnect/reconnect recovery: `0.151s` (`stream_epoch: 2`, `downtime_seconds: 0.151s`).

4. **Automated Test Suite (`pytest`):**
   - Fixed a thread-scheduling race in `tests/test_live_bridge_processing.py::test_slow_camera_processing_does_not_delay_other_camera` and clean-checkout media guards in `tests/test_bundled_real_media.py` and `tests/test_person1_hardening.py`.
   - Final full suite: **139 passed, 3 skipped, 0 failed** (3 skipped = local gitignored `models/yolo11n.pt` + CITIC `.mp4` tests).

5. **Status Boundary (Implemented & Software-Tested vs. Deferred Real-World Validation):**
   - **Implemented and software-tested:** Local YOLO11n detection wrapper and validation, ByteTrack integration (`lap`-backed) and lifecycle controls, 2D detection & single-camera MOT evaluators (`video_processing/evaluation.py`), per-camera file/webcam/RTSP ingestion, bounded queues, worker restart supervision, camera health and clock-uncertainty contracts, and clean Python 3.12 CPU installation (`validate_setup.py`).
   - **Deferred real-world validation (not missing software):** Real YOLO inference on locally staged weights and approved footage (in clean checkouts without gitignored weights/videos), real-video 2D detection (`mAP`/P/R/F1) and MOT (`IDF1`/`HOTA`/`MOTA`) metrics requiring 2D image-space ground truth, physical webcam and RTSP/NVR field testing, and real CUDA GPU multi-camera capacity benchmarking. Historical Windows RTX 4060 single-stream and localhost MJPEG runs in Sections 4, 10, 11, and 12 are preserved with their exact local hardware context and are not generalized to unmeasured multi-camera deployments.
