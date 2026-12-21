# SENTINEL Production

**Multi-camera video analytics prototype for offline CITIC footage and local camera-stream experiments.**

SENTINEL combines person detection, per-camera tracking, candidate cross-camera associations, route constraints, and human-review event summaries. It is a research and engineering prototype, not a verified security, access-control, or identity system. Cross-camera IDs and alerts are provisional and require human review.

## 1. Project Overview

The project provides a Windows-friendly Streamlit application for analyzing synchronized multi-camera video and a separate command-line bridge for experimental local file or RTSP/HTTP ingestion. The application can use the bundled CITIC capture1 videos or another compatible dataset root. The bundled HallWide, PC, and PF videos are original CITIC recordings; the supplied ground truth represents world/floor positions, not per-camera detections or identity labels. Dataset source and licensing notes are in `data/CITIC/`.

## 2. Problem Statement

Reviewing activity across several cameras requires keeping local tracks, camera timing, and site topology in context. This project provides tools to inspect those signals and create reviewable candidate associations. It does not establish a person's identity or authorization.

## 3. Project Objectives

- Run person detection and local tracking on selected video frames.
- Present candidate cross-camera links with timing, appearance, and optional site constraints.
- Produce inspectable reports and review-only room-transition events.
- Exercise camera ingestion and health reporting with clear operational limits.

## 4. Main Features

- Streamlit views for dataset selection, analysis, video review, journeys, events, ground truth, reports, and saved live-bridge status.
- YOLO person detection and independent ByteTrack state per tracker instance.
- Optional HSV, ImageNet ResNet18, or user-provided ONNX appearance features.
- Explicit room/camera transition constraints and aligned multi-camera video output.
- A separate per-camera capture worker, bounded queue, reconnect handling, and health/status output for the local bridge.
- CSV and JSON results, annotated videos, and an SQLite event log.
- Optional dataset selection supports a fuller CITIC archive when the user has separately obtained it; the project bundle contains the three capture1 camera videos, not every archive asset.

## 5. System Architecture

`app.py` is the UI entry point. The offline analytics and tracker compatibility API remain in `citic_core.py`; site rules are in `site_security.py`. `live_bridge.py` coordinates independent capture workers from `video_processing/`, then publishes local status and review events. Application modules remain at the repository root because current imports, scripts, and Windows launchers use those stable paths; the project is not split into `src/` as part of this organization.

```mermaid
flowchart LR
  UI[Streamlit app.py] --> CORE[citic_core.py]
  CORE --> SEC[site_security.py]
  BR[live_bridge.py] --> CAP[video_processing workers]
  CAP --> TRACK[Per-camera YOLO and ByteTrack]
  TRACK --> BR
  BR --> STATUS[bridge_status.json]
  BR --> DB[events.sqlite3]
```

## 6. Project Structure

```text
SENTINEL_Production/
├── README.md
├── app.py                         # Streamlit entry point
├── citic_core.py                  # Offline analytics and YOLO/ByteTrack
├── live_bridge.py                 # Local live/file bridge CLI
├── site_security.py               # Site topology and review-event logic
├── video_processing/              # Person 1: Capture/processing workers, queues, health
├── multi_camera_intelligence/     # Person 2: Cross-camera association, rules, metadata, evaluation
├── configs/                       # Production and experimental examples
├── data/CITIC/                    # Dataset metadata and ground truth
├── models/                        # Local-only model weights, when supplied
├── outputs/                       # Local diagnostics and generated output
├── tests/                         # Automated tests (kept flat for path compatibility)
├── tools/                         # Manual diagnostics and experiments
├── scripts/                       # Setup and retention utilities
├── docs/                           # Architecture, API, guides, operations, history
├── START_WINDOWS.bat
├── START_LIVE_WINDOWS.bat
├── requirements.txt              # application and test dependencies
└── pytest.ini
```

The root `cleanup_runs.py` and `validate_setup.py` are small compatibility entry points for their implementations under `scripts/`. The official test modules remain directly under `tests/`: their imports and repository-relative paths assume that layout. See [System Architecture](docs/architecture/system_architecture.md) for the data flow and [Version History](docs/development/version_history.md) for project changes.

## 7. Core Components

- **Application:** `app.py` presents the offline workflow and reads local bridge status.
- **Analytics/tracking:** `citic_core.py` contains dataset processing, detection/tracking, tracklets, and result export.
- **Site constraints:** `site_security.py` validates camera/room rules and creates review-only transition information.
- **Ingestion:** `video_processing/capture.py` owns capture workers and bounded queues; `live_bridge.py` consumes them.
- **Configuration:** `configs/live_cameras.example.json`, `configs/site_example.json`, the shared `configs/custom_bytetrack.yaml`, and the independent `configs/custom_botsort.yaml` webcam diagnostic.
- **Developer utilities:** `tools/` contains experiments; `scripts/` contains setup and retention commands.

Offline analysis writes a run directory with summaries, observations, tracklets, candidate links, events, occupancy data, and optional annotated videos. The live bridge writes its status and SQLite event log under its configured output directory. Generated run/output directories should remain local and follow the relevant retention policy.

## 8. Computer Vision and Object Detection

The tracker uses a locally available Ultralytics YOLO model. The default class selection is person class `0`; confidence and NMS IoU thresholds can be configured. Input detections are clipped to frame bounds before tracking. The project does not train a detector.

## 9. Object Tracking

Each `YoloTracker` instance owns its own Ultralytics `BYTETracker`. The stable output row is:

```json
{"id": 17, "box": [12, 20, 80, 190], "conf": 0.91}
```

IDs are local track labels, not verified people. The pre-tracking duplicate filter is a geometric heuristic. Two distinct people whose boxes overlap heavily may be suppressed; false-suppression accuracy has not been measured on annotated representative footage. Its thresholds are documented in the API/architecture guides and were not changed as part of repository organization.

After a YOLO inference failure, the bridge advances that camera’s ByteTrack with an empty detection set when possible. If that update fails, or the tracker error stage is unknown, that camera’s tracker is recreated on its next frame. A failed frame has no recovered detections; repeated failures can age tracks out. Other cameras are unaffected. See [API contract](docs/api/api_contract.md).

## 10. Video Ingestion and Camera Management

Each configured live source has an independent capture worker and bounded queue. Queue overflow is reported; the default `drop_oldest` policy favors freshness. Reconnects advance a stream epoch and reset only the affected camera’s tracker. Local files reach `finished` at EOF. OpenCV timeout support and cancellation of blocked native reads depend on the backend. See [Video Ingestion](docs/guides/video_ingestion.md) and [Camera Health](docs/operations/camera_health.md).

## 11. Security and Event Processing

The example configuration refers to stream URLs through environment-variable names; do not put camera passwords in JSON or commit them. The bridge avoids writing complete source URLs and backend exception text to its status. `events.sqlite3` retains the existing `event_log` schema. Room-transition signals are review-only: there is no account authentication, RBAC, VMS/SIEM integration, or authorization decision. Enable preview storage only where recording is authorized and retention rules are approved.

## 12. Installation

On Windows, install Python 3.12 (or 3.11) x64 with the Python launcher, then run `START_WINDOWS.bat`. It creates `.venv`, installs `requirements.txt` if required, and starts Streamlit. The first dependency installation needs package access. The launcher does not download YOLO model weights.

For a manual environment, install the CPU or CUDA PyTorch build appropriate to the machine, then:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## 13. Environment Setup

Use the project-local `.venv`. Confirm the selected PyTorch/CUDA setup before running inference:

```powershell
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

If PowerShell blocks activation, invoke `.\.venv\Scripts\python.exe` directly. `scripts/validate_setup.py` checks packages and can inspect an extracted dataset. The root `validate_setup.py` remains a compatible entry point.

## 14. Dependencies

`requirements.txt` contains application and test dependencies (including pinned `ultralytics==8.4.235`, `lap>=0.5.12,<0.6`, `imageio-ffmpeg>=0.5,<1`, and `psutil`). A verified Person 1 CV/tracking lockfile snapshot is recorded in `configs/requirements-cv.lock.txt`. Install the machine-appropriate PyTorch wheel as required by the environment.

## 15. Model Weights Setup & Licensing

Place YOLO weights at `models/yolo11n.pt`, or set `analysis.model` to another existing local or absolute path. Weights are ignored by Git and are not included in this repository. Startup checks the file and does not silently download it. Model provenance, expected file size, and SHA-256 checksum (`0EBBC80D4A7680D14987A577CD21342B65ECFD94632BD9A8DA63AE6417644EE1`) are recorded in `configs/model_manifest.json` and verified by `scripts/validate_setup.py`.

**Model & Framework Licensing:** Ultralytics (`ultralytics==8.4.235`, including `BYTETracker`) and YOLO11n weights are published under the **AGPL-3.0** license (or an **Ultralytics Enterprise** commercial license — see `https://www.ultralytics.com/license`). Clear licensing obligations with governance/legal owners before commercial or closed-source deployment. The ONNX appearance backend also requires a separately supplied model.

## 16. Configuration

- `configs/live_cameras.example.json`: camera source names, analysis options, queue/retry settings, and output location. Local paths are relative to the config file; stream values should come from environment variables.
- `configs/site_example.json`: schema example only. Replace placeholder camera/room names and transition times with a measured, verified site layout.
- `configs/custom_bytetrack.yaml`: the project's one shared ByteTrack configuration, used by production tracking and diagnostics.
- `configs/custom_botsort.yaml`: separate BoT-SORT webcam diagnostic config; it uses YOLO11n generic detector embeddings, not person-ReID-trained features.

Do not use the example topology as a real building map. See [API contract](docs/api/api_contract.md) and [Troubleshooting](docs/guides/troubleshooting.md).

## 17. Running the Application

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Select the dataset root and cameras in the sidebar, configure the interval and sampling stride, then run the analysis. The supplied capture1 recordings are HallWide, PC, and PF. A full external dataset can be selected if available.

## 18. Running Live Camera Mode

Set authorized camera stream URLs in the environment, then launch the separate bridge:

```powershell
$env:SENTINEL_CAM_01_URL = 'rtsp://USER:PASSWORD@CAMERA/stream'
.\.venv\Scripts\python.exe live_bridge.py --config configs\live_cameras.example.json
```

The URL above is a placeholder. Do not save real credentials in the config or shell history. To use the batch helper, run `START_LIVE_WINDOWS.bat` after setting the configured environment variables. The bridge writes `live_output/bridge_status.json` and `live_output/events.sqlite3`; previews are optional. No physical camera or RTSP endpoint has been verified by this project validation.

## 19. Running Tests

From the repository root, install `requirements.txt`, then run the verified suite command:

```powershell
.\.venv\Scripts\python.exe -m pytest -v -p no:cacheprovider --basetemp .pytest_tmp_restructure
```

`pytest.ini` limits default collection to `tests/`. `tools/` contains manual diagnostics and is not part of the automated suite. To run the real-video tracker diagnostic explicitly, use `.\.venv\Scripts\python.exe tools\run_tracker_integration.py` from the repository root; local video and model weights are required.

For repeatable operational detection metrics and same-frame tracker comparison, run:

```powershell
.\.venv\Scripts\python.exe tools\person1_detection_evaluation.py --max-frames 300 --device auto
.\.venv\Scripts\python.exe tools\compare_trackers.py --max-frames 300 --device auto
.\.venv\Scripts\python.exe tools\person1_condition_evaluation.py --start-frame 171 --frames 120 --device auto
.\.venv\Scripts\python.exe tools\inspect_raw_detections.py --video data\CITIC\capture1\PF.mp4 --device cpu
.\.venv\Scripts\python.exe tools\inspect_raw_detections.py --video data\CITIC\capture1\Showroom.mp4 --device cpu
```

The evaluation tools write timestamped results under `outputs/person1/detection/`, `outputs/person1/tracking/`, and `outputs/person1/conditions/`. The raw detection inspector writes annotated frames and a detection CSV to a video-specific subdirectory under `outputs/raw_detection_inspection/`. The tracker comparison feeds identical YOLO detections to both trackers. These are operational/observable results only; bundled GT lacks image boxes and identity labels, so no precision/recall, IDF1, or HOTA is reported. See [Person 1 validation and manual test guide](docs/PERSON_1_VALIDATION_REPORT.md).

## 20. Validation Results

The latest clean-environment verification pass (Python 3.12 CPU `.venv`) ran **139 passed, 3 skipped, 0 failed** automated tests covering:

- **Implemented and software-tested:** Person 1 YOLO11n/ByteTrack hardening, 2D detection & single-camera MOT evaluators, webcam/RTSP/file ingestion, bounded queues, worker restart/health/clock contracts, Streamlit `app.py` render; Person 2 cross-camera association, monotonic appearance similarity, entry/exit zones, overlapping-camera occupancy, versioned rule engine, coverage-gap handling, split-leakage guard, calibration/holdout evaluation, and full Person 1 → Person 2 integration.
- **Skipped (require locally staged gitignored assets):** 3 real-media tests requiring locally staged `models/yolo11n.pt` and CITIC `.mp4` files.

See [Person 1 validation](docs/PERSON_1_VALIDATION_REPORT.md), [Person 2 evaluation report](docs/PERSON_2_EVALUATION_REPORT.md), and [Person 1 & Person 2 Final Git Audit](docs/PERSON_1_PERSON_2_FINAL_GIT_AUDIT.md). Historical validation records are in [Validation](docs/operations/validation.md) and [Validation V1](docs/operations/validation_v1.md). Video FPS and tracking IDs are not accuracy measurements.

## 21. Known Limitations & Deferred Real-World Validation

- **Deferred real-world validation (software implemented; awaiting external data/hardware):**
  - Real YOLO inference accuracy and operational runs require locally staged `models/yolo11n.pt` and approved footage.
  - Real-video 2D detection (`mAP`, precision/recall/F1) and single-camera MOT (`IDF1`, `HOTA`, `MOTA`) require image-space 2D annotations (bundled CITIC GT contains floor/world coordinates only).
  - Real-site cross-camera identity accuracy and production person-ReID validation require consented pilot footage with cross-camera identity labels and vetted local Re-ID weights (synthetic staged benchmarks do not prove real-world site accuracy).
  - Physical webcam, RTSP/NVR stream resilience, CUDA GPU multi-camera capacity benchmarking, and long-running deployment validation require target site hardware and infrastructure.
  - Real PostgreSQL database deployment/restore drills, live external OIDC Identity Provider integration, and real vendor VMS/NVR connectivity remain deferred pending external infrastructure (Person 3 software layer is implemented and verified with Alembic migrations, SQLite isolated tests, and `MockVMSAdapter`).
- **Operational & product boundaries:**
  - Duplicate filtering may suppress distinct people with heavily overlapping boxes; no false-suppression rate is claimed.
  - Repeated detector failures can age tracks out. A failed frame cannot be reconstructed by the empty-update recovery policy.
  - There is no privacy/security certification or Person 4 Frontend/RAG/LLM subsystem yet.

## 21b. Project Status by Subsystem & Person 3 Backend Quickstart

| Subsystem | Scope | Current Status | Starting Documentation |
|---|---|---|---|
| **Person 1** | Computer Vision & Video Processing | Software complete & tested (real-media/GPU/RTSP validation deferred) | [Person 1 Validation Report](docs/PERSON_1_VALIDATION_REPORT.md) |
| **Person 2** | Multi-Camera Tracking & Event Intelligence | Software complete & tested (real-site pilot calibration deferred) | [Person 2 Evaluation Report](docs/PERSON_2_EVALUATION_REPORT.md) |
| **Person 3** | Backend, Database, VMS Abstraction & Security | Software/API complete & tested (`31/31` backend tests; `17` tables; live PG/OIDC/VMS deferred) | [Person 3 Final Report](docs/PERSON_3_FINAL_REPORT.md) |
| **Person 4** | Frontend, Dashboard, RAG & AI Assistant | **Not Started** (handover ready) | **[Person 4 Backend Handover](docs/handover/PERSON_4_BACKEND_HANDOVER.md)** |

### Separated Dependency Paths (Python 3.12 Verified)

1. **Core CV / Person 1 & Person 2:** `pip install -r requirements.txt` (after installing platform CPU/CUDA PyTorch)
2. **Backend / Person 3 Runtime:** `pip install -r requirements-backend.txt`
3. **Automated Tests & QA:** `pip install -r requirements-test.txt`

### Running the Person 3 Backend Locally

```bash
.venv/bin/pip install -r requirements-backend.txt -r requirements-test.txt
cp .env.example .env  # set SENTINEL_DATABASE_URL (PostgreSQL or local dev SQLite) & SENTINEL_JWT_SECRET_KEY
.venv/bin/alembic -c backend/alembic.ini upgrade head
.venv/bin/python -m backend.app.db.bootstrap_dev
.venv/bin/uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
# Optional isolated outbox worker:
.venv/bin/python -m backend.app.workers.outbox_worker
```

- **Full Documentation Index:** [docs/README.md](docs/README.md)
- **Person 4 Start Here:** [Person 4 Backend Handover](docs/handover/PERSON_4_BACKEND_HANDOVER.md), [API Integration Examples](docs/handover/API_INTEGRATION_EXAMPLES.md), and [Database Integration Guide](docs/handover/DATABASE_INTEGRATION_GUIDE.md)
- **Audits & Release Manifest:** [Release Readiness](docs/RELEASE_READINESS.md), [Final Repository Audit](docs/audit/FINAL_REPOSITORY_AUDIT.md), [Repository Cleanup Report](docs/audit/REPOSITORY_CLEANUP_REPORT.md), [Requirements Traceability Matrix](docs/audit/REQUIREMENTS_TRACEABILITY_MATRIX.md), and [Final Validation Report](docs/audit/FINAL_VALIDATION_REPORT.md)

## 22. Development Guidelines

- Preserve the tracker row, `run_bridge` interface, status keys, and SQLite schema unless a separately reviewed migration is approved.
- Keep detector, tracking, camera, and topology behavior covered by tests; do not infer identity accuracy from successful execution.
- Keep secrets and model weights local. Use fake streams and synthetic fixtures for deterministic tests.
- Run tests from the repository root and keep diagnostic scripts outside `tests/`.

## 23. Where to Add New Features

- Dataset analytics and tracker interfaces: `citic_core.py`.
- Room and transition rules: `site_security.py`.
- Capture lifecycle and health: `video_processing/`.
- Bridge orchestration/status: `live_bridge.py`.
- UI: `app.py`.
- Automated coverage: `tests/`; experiments and inspection utilities: `tools/`.
- Repeatable setup/retention tasks: `scripts/`; examples: `configs/`; technical docs: the appropriate `docs/` subject folder.

## 24. Team Responsibilities

Organize future work by functional responsibility rather than person: application/UI, analytics and vision, tracking, video ingestion, topology/security rules, tests, operations, and documentation. Shared contracts are documented under `docs/api/` and `docs/architecture/`.

## 25. Troubleshooting

- **Missing model:** install weights locally under `models/` or provide an existing path in config.
- **Stream offline:** check the environment variable, network access, URL, codec, and backend timeout support; keep secrets out of files.
- **Dropped frames:** inspect `dropped_frames`, queue capacity, and `coverage_gaps`; adjust workload or queue policy for the use case.
- **Tracker IDs change:** IDs are local, provisional, and may reset after reconnect or repeated failures.
- **Cleanup:** `scripts/cleanup_runs.py --older-than-days 30` previews eligible generated runs. Add `--execute` only after reviewing the dry-run output. The root `cleanup_runs.py` command remains supported.

See [Troubleshooting](docs/guides/troubleshooting.md) for more detail.

## 26. Version History

Version 1 added constrained route candidates, tracklet splitting, offset-aware montage output, review-only room events, a local bridge, and retention tooling. The maintained change summary is [Version History](docs/development/version_history.md).

### ملخص عربي سريع

SENTINEL نموذج أولي لتحليل تسجيلات متعددة الكاميرات ومراجعة النتائج؛ المعرّفات العامة والتنبيهات احتمالات للمراجعة وليست إثبات هوية أو صلاحية دخول. شغّل `START_WINDOWS.bat` لفتح واجهة Streamlit بعد إعداد Python، وضع أوزان YOLO محليًا في `models/`. تشغيل الكاميرات المباشرة منفصل وتجريبي عبر `START_LIVE_WINDOWS.bat` ومتغيرات البيئة؛ لم يتم التحقق من كاميرات RTSP فعلية. استخدم خريطة الغرف المثال كقالب فقط، واحفظ الفيديوهات والمخرجات وفق التصاريح وسياسة الاحتفاظ المناسبة.

Dataset CITIC videos are licensed CC BY-NC-SA 4.0 according to the included metadata. The V1 change history records topology/time constraints, frozen candidate ambiguity evaluation, one-to-one predecessor/successor constraints, track-ID reuse splitting, offset-aware common-window montage, and review-only events. Review the dataset and dependency/model license terms before use or redistribution.
