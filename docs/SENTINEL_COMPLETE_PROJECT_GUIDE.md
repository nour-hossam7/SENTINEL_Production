# SENTINEL Complete Project Guide

This guide explains the repository as it exists in the working tree. It is a local, research-oriented video analytics application with two execution paths: offline analysis of recorded videos and a separate live/file capture bridge. It does not authenticate people or make access decisions.

The explanations below use three evidence labels:

- **Implemented**: visible in source and/or covered by repository tests.
- **Recorded validation**: a prior validation document reports that a command or experiment ran. This walkthrough did not rerun it.
- **Unverified here**: depends on a camera, clean environment, model, or machine condition that was not exercised for this walkthrough.

## 1. The project in one picture

```mermaid
flowchart TB
  UI[app.py - Streamlit recorded-video UI] --> CORE[citic_core.py - analysis and exports]
  CORE --> MODEL[Local YOLO + per-camera ByteTrack]
  CORE --> LINKS[Appearance and time based track links]
  CORE --> FILES[Run JSON CSV and annotated videos]
  LIVE[live_bridge.py - CLI] --> MANAGER[CameraManager]
  MANAGER --> WORKERS[One capture worker and bounded queue per camera]
  WORKERS --> TRACKERS[One YOLO and ByteTrack instance per camera]
  TRACKERS --> LIVE
  LIVE --> STATUS[bridge_status.json]
  LIVE --> DB[events.sqlite3]
  SEC[site_security.py - explicit topology rules] --> CORE
  SEC --> LIVE
```

**Detection** asks “what objects are in this frame?” Here YOLO predicts person boxes. **Tracking** connects detections between frames from the same camera; ByteTrack assigns camera-local IDs. **Re-identification / cross-camera association** proposes that two separate local tracklets may depict the same person. This project’s appearance and time scores are heuristics; a `G-0001` label is a proposed group, not a proven identity. بالعربي: الكشف بيحدد مكان الشخص في الصورة، والتتبع بيربط ظهوره بين الفريمات في نفس الكاميرا. ربط كاميرتين مجرد احتمال للمراجعة، مش إثبات هوية.

## 2. Repository map

Generated caches, the virtual environment, model binaries, dataset video binaries, and generated run/output artifacts are intentionally omitted from the map. The map describes paths present in the source tree; some runtime directories are created by the application.

| Path | Type / role | Runtime and dependency notes |
|---|---|---|
| `app.py` | Streamlit UI and offline workflow entry point | Imports OpenCV, NumPy, pandas, Plotly, Streamlit, and `citic_core`. |
| `citic_core.py` | Dataset discovery, detector/tracker, association, event rules, and export API | OpenCV/NumPy required; Ultralytics/PyTorch/PyYAML required when constructing `YoloTracker`; optional ONNX or ResNet backends have extra dependencies. |
| `live_bridge.py` | Live/file bridge CLI, configuration validation, tracking loop, health/status and SQLite output | OpenCV, core, `site_security`, and `video_processing`; model runtime for real inference. |
| `site_security.py` | Site JSON validation, declared camera transition rules, review events and route suggestions | Python standard library only. |
| `video_processing/__init__.py` | Public import surface for capture manager, worker, and packet | Re-exports names from `capture.py`. |
| `video_processing/capture.py` | Independent capture threads, bounded queues, reconnects, timestamps, health metrics | OpenCV and standard library. |
| `configs/live_cameras.example.json` | Example live sources and analysis/ingestion defaults | Placeholder source values; real URLs are read from environment variables. |
| `configs/site_example.json` | Schema example with placeholder rooms/cameras | Not a verified physical site map. |
| `configs/custom_bytetrack.yaml` | The project's shared ByteTrack configuration | Used by `YoloTracker` and tracker diagnostics; must declare `tracker_type: bytetrack`. |
| `tests/test_bundled_real_media.py` | Integration checks using available bundled media | Exercises actual local media behavior; not a camera deployment test. |
| `tests/test_core.py` | Core analysis, tracking, contract and export unit tests | Many model interactions are mocked; inspect individual cases for exact guarantees. |
| `tests/test_security_v1.py` | Site configuration and review-event tests | Does not implement account security or authorization. |
| `tests/test_video_processing.py` | Capture worker, timestamp, queue and reconnect behavior | Uses deterministic capture doubles/generated inputs; cannot prove every native OpenCV backend behavior. |
| `tests/test_yolo_tracker.py` | Constructor, filtering, inference/tracking and recovery tests | Mocks model loading for tests that must not depend on local weights; tracker integration coverage is separate. |
| `tools/analyze_box_overlap.py` | Manual overlap/box diagnostics | Developer utility, not collected by pytest. |
| `tools/duplicate_filter_frames.py` | Inspect duplicate-filter behavior on selected frames | Manual diagnostic; local media/model may be required depending on invocation. |
| `tools/duplicate_filter_video.py` | Video-level duplicate-filter diagnostics | Manual utility; not an accuracy benchmark. |
| `tools/inspect_raw_detections.py` | Inspect detector outputs | Explicit diagnostic invocation may load weights and media. |
| `tools/inspect_tracking_frames.py` | Inspect selected tracking frames | Explicit diagnostic; local model/media dependencies. |
| `tools/real_tracking_diagnostics.py` | Real tracker diagnostic runner | Uses real local weights/media when run. |
| `tools/run_tracker_integration.py` | Real YOLO/ByteTrack media integration | Requires local model weights and video; reported throughput is operational only. |
| `tools/webcam_bytetrack_test.py` | Interactive webcam experiment | May access hardware; not an automated test. |
| `scripts/__init__.py` | Marks scripts as a package | No runtime behavior beyond package import. |
| `scripts/cleanup_runs.py` | Retention/cleanup utility for eligible old run folders | Destructive when explicitly invoked; review its eligibility rules and target before use. |
| `scripts/validate_setup.py` | Environment and optional dataset preflight | Reports dependencies/device/data availability; does not establish inference accuracy. |
| `cleanup_runs.py` | Root compatibility command wrapper | Delegates to `scripts/cleanup_runs.py`. |
| `validate_setup.py` | Root compatibility command wrapper | Delegates to `scripts/validate_setup.py`. |
| `START_WINDOWS.bat` | Windows environment/application launcher | Creates `.venv`, installs `requirements.txt` if needed, then starts Streamlit; package access may be needed. |
| `START_LIVE_WINDOWS.bat` | Windows live bridge launcher | Requires configured environment variables and live config. |
| `requirements.txt` | Application dependency list | Install a compatible PyTorch build for CPU or CUDA separately where required. |
| `pytest.ini` | Pytest discovery configuration | Defaults to `tests/` and `test_*.py` / `*_test.py`. |
| `README.md` | Project overview, setup and entry-point documentation | Starting orientation; detailed contracts live under `docs/`. |
| `.streamlit/config.toml` | Streamlit application configuration | Read when Streamlit starts. |
| `.gitignore` | Excludes local secrets, environments, model weights, media, caches and generated run data | Keeps local-only artifacts out of ordinary version control. |
| `data/CITIC/DATASET_SOURCE.txt` | Provenance note for dataset materials | Metadata. |
| `data/CITIC/CITATION.cff` | Citation metadata | Used when citing the dataset/software. |
| `data/CITIC/CODE_LICENSE` | License notice for dataset-source code | Distinct from the dataset license. |
| `data/CITIC/Readme.md` | Dataset documentation | Provenance, file descriptions and usage notes. |
| `data/CITIC/capture1_gt.mot.txt`, `capture2_gt.mot.txt`, `capture3_gt.mot.txt` | MOT-format reference trajectory files | They contain world position coordinates; their nominal box columns are not camera image boxes. |
| `data/CITIC/generate_gt.py` | Dataset-side ground-truth generation utility | Uses dataset-specific path, time synchronization and measurement inputs. |
| `data/CITIC/paths.csv`, `paths_orig.csv` | Dataset trajectory/path tables | Source/reference data for the dataset’s GT tooling. |
| `data/CITIC/timesyncs.csv` | Dataset camera synchronization reference | Use to verify offsets; the application defaults offsets to zero. |
| `docs/api/api_contract.md` | Public bridge, capture, tracking, status and failure policy contract | Use before changing consumer-visible fields. |
| `docs/architecture/system_architecture.md` | Component boundary and ingestion architecture | Documents queue and failure semantics. |
| `docs/development/version_history.md` | Development history | Historical record, not a substitute for current source. |
| `docs/guides/installation_and_testing.md` | Environment setup and test instructions | Uses the single `requirements.txt` manifest for app and pytest dependencies. |
| `docs/guides/testing_guide.md` | Test workflow and guidance | Automated tests and manual diagnostics are distinct. |
| `docs/guides/troubleshooting.md` | Common local setup and runtime problems | Use with preflight output and source error messages. |
| `docs/guides/video_ingestion.md` | Capture configuration and timestamp behavior | Describes exact source timestamp validation. |
| `docs/operations/camera_health.md` | Status fields and operations semantics | Operational health, not accuracy. |
| `docs/operations/validation.md` | Latest recorded environment/test/real-media evidence | Its results are prior records, not rerun for this guide. |
| `docs/operations/validation_v1.md` | Earlier validation record | Historical; superseded where stated by current validation doc. |
| `docs/SENTINEL_COMPLETE_PROJECT_GUIDE.md` | This file | Human-readable project walkthrough. |

### Dependency manifest

The project intentionally maintains one dependency manifest: `requirements.txt`. It lists application packages and pytest. Install a host-compatible PyTorch build as needed, then install this manifest for the project environment.

## 3. Python modules and their important APIs

### `app.py`

This module is an executable Streamlit script: importing it configures and renders the page, creates the local `runs/` directory, and defines cached/UI helpers. Its helpers are:

- `dataframe(rows, empty=...)`: renders rows or an empty-state message.
- `saved_reviews(path)`: loads local review JSON; missing or malformed content yields an empty mapping.
- `save_reviews(path, data)`: writes local review decisions.
- `load_sample(path, sec, obs=None, source=False)`: seeks to a video time, reads and scales one frame, and optionally draws local/global labels. A failed open/read returns `None`; the capture is released in `finally`.
- `dataset_catalog(path)`: Streamlit-cached wrapper around `inspect_dataset`.
- `cached_gt(path)`: cached GT loader, defined when the GT tab executes.

The sidebar selects a dataset/capture/cameras, model path, device, interval, stride, detection thresholds, appearance backend, optional topology/calibration/zone settings, then calls `run_analysis`. Tabs display source metadata, run controls, annotated recordings, provisional cross-camera track groups, reviewable events, independent GT trajectories, reports and local live-bridge status. UI review labels are stored in the selected run’s `reviews.json` and are manual annotations, not ground truth generated by the model.

### `citic_core.py`

- `Settings`: dataclass for detector thresholds/device/stride, analysis interval, track-link thresholds, appearance backend, zones, optional calibration, camera offsets, and optional site topology.
- `discover_dataset(root)`: searches the supplied folder and up to three nested levels for capture directories containing MP4s; fails clearly for missing paths or source archives without videos.
- `inspect_dataset(root)`: returns resolved dataset root, captures with supported video paths and optional MOT reference file, and an optional map image.
- `read_gt(path)`: parses MOT columns 1, 2 and 8–10 into frame, 25-FPS time, person ID, and world x/y/z. It ignores comments and rejects short malformed rows. It deliberately does not treat -1 box columns as image labels.
- `safe_video_info(path)`: opens via OpenCV, returns FPS/frame count/dimensions/duration, and always releases the capture. Invalid metadata raises.
- `hsv_feature(frame, box)` / `feature_similarity(a,b,mode)`: compute and compare a normalized torso-region HSV histogram, or cosine-like comparison for ONNX embeddings. Invalid/small crops or incompatible features produce `None`.
- `load_homographies(path,cameras)` / `world_point(box,H)`: validate explicit finite invertible 3x3 matrices and project a box’s bottom-center to a world plane. No calibration is inferred.
- `ReIDOnnx`: optional CPU ONNX embedding runner. Requires a compatible NCHW model and assumed preprocessing; outputs normalized vectors and rejects invalid output.
- `ResNet18Features`: optional pretrained ImageNet ResNet18 feature baseline. It is not trained for person Re-ID and may download torchvision weights on first construction if not cached; no such download is claimed by this walkthrough.
- `YoloTracker(cfg)`: validates confidence, IoU, classes, local model file, ByteTrack YAML and device. It loads YOLO plus an independent `BYTETracker` instance. `__call__(frame)` predicts detections, clips boxes, applies the existing geometric duplicate filter, converts rows into Ultralytics `Boxes`, updates ByteTrack, and returns `[{"id": int, "box": [x1,y1,x2,y2], "conf": float}]`. Invalid frames raise. Duplicate filtering is a heuristic; distinct heavily overlapping people may be suppressed, and false-suppression accuracy has not been measured.
- `YoloTracker.recover_after_inference_failure(frame)`: advances only this instance’s ByteTrack with an empty `Boxes` object. If that update itself fails, the instance replaces its tracker. The bridge also resets an affected camera after tracking-stage or unknown errors.
- `summarize_tracklets(observations,min_samples,max_idle_seconds)`: groups by observation key, splits a reused local ID after a time gap, mutates observation keys for the split, omits segments below sample minimum, and summarizes time/confidence/features/world endpoints.
- `link_tracks(tracklets,cfg)`: builds eligible directional cross-camera candidate links from appearance, time, optional world distance and declared topology; rejects unsupported overlap by default, marks close rivals ambiguous, enforces one-to-one links and temporal consistency, then assigns `G-####` groups. Scores are heuristic, not probabilities or identity proof.
- `run_analysis(dataset_root,capture,cameras,cfg,output_root,progress=None,tracker_factory=None)`: validates selection/settings, processes each selected recorded video sequentially at stride, collects boxes/features/events/occupancy, renders annotated clips, links tracklets and exports a run folder. `tracker_factory` supports controlled substitutes in tests.
- `load_run(run_dir)`: loads run JSON and returns a dictionary including `path`; older missing predictions file becomes an empty list.
- `zip_run(run_dir,include_videos=False)`: returns in-memory ZIP bytes, excluding MP4 by default.
- `render_global_outputs(...)`: redraws post-hoc global labels and builds a time-aligned multi-camera montage over overlapping adjusted timelines; writes a warning when there is no shared interval. H.264 conversion is best effort.

Run exports include `summary.json`, observations/tracklets/candidates/events/predictions JSON and CSV, `occupancy.csv`, per-camera annotated local-ID videos, thumbnails and optional global-ID/montage videos. Embeddings are omitted from persisted observations and tracklets. Output video codecs/browser compatibility depend on installed OpenCV/FFmpeg support.

### `live_bridge.py`

- `read_config(path)`: loads version 1 JSON; validates distinct camera names, exactly one source form (`env_var` or `path`), analysis thresholds/classes, ingestion options, and optional site configuration. Relative local paths/site paths resolve from the config location.
- `_source_value(source, config_dir)`: reads a URL from the named environment variable and restricts schemes to RTSP/HTTP(S), or resolves and checks a local file path.
- `_atomic_json(path,data)`: writes a sibling temporary file then replaces the status snapshot.
- `run_bridge(config_path,max_frames=0,tracker_factory=None,output_dir=None)`: creates one tracker state per camera, starts independent capture workers, consumes camera queues, resets camera tracking state at reconnect epochs, extracts appearance features and accumulates a bounded rolling observation window. It periodically publishes `bridge_status.json`, reviewable event rows in SQLite, health metrics and final shutdown state. Positive `max_frames` caps processed frames across cameras; zero runs until stopped or file sources finish.
- `main()`: command line parser with `--config`, `--max-frames`, and `--output-dir`.

Failure behavior matters: an inference error is assigned to the affected camera. The concrete YOLO tracker sends that frame through ByteTrack with empty detections so missed tracks age normally and a one-off inference failure need not destroy IDs. If empty update fails, that tracker is discarded; it is recreated at the next processed frame. Generic injected callables without the recovery API are reset after failure. Tracking-stage or unknown errors reset the affected instance because internal state may be partially changed. Other cameras keep processing. The failed frame produces no detections; repeated misses can age a track out. Capture reconnects similarly create a fresh camera-local tracker at the new epoch.

### `video_processing/capture.py` and `site_security.py`

`FramePacket` contains `camera_id`, BGR `frame`, one-based `frame_index`, wall-clock `capture_timestamp`, monotonic `arrival_monotonic`, `stream_epoch`, and optional `media_timestamp`.

`CameraCaptureWorker` owns one `VideoCapture`, daemon thread and bounded queue. It validates queue/retry settings; opens with a best-effort read timeout where supported; captures and counts frames; applies `drop_oldest` or `drop_newest`; retries network streams with capped exponential backoff; records gaps and status; and attempts bounded shutdown/release. Local files finish at EOF instead of reconnecting and can be paced to reported FPS. The exact media timestamp policy is described in §8. Native backend timeout and blocked-read cancellation are not portable guarantees.

`CameraManager` coordinates the workers and provides start, per-camera `get_frame`, health, all-finished/empty, and stop operations. `video_processing/__init__.py` exports `CameraCaptureWorker`, `CameraManager`, and `FramePacket`.

In `site_security.py`, `Transition` is an immutable directed edge record. `load_site` validates schema version, camera-to-room mappings, room flags, unique non-self edges, finite ordered timing bounds, and optionally that selected cameras exist. `transitions_for` maps declared JSON rows to `Transition` values. `room_events` emits review-only room changes from already linked tracklets; `predict_next_cameras` lists allowed graph neighbors and time windows, without predicting intent or generating absence alarms.

## 4. Detection, tracking, and association step by step

```mermaid
sequenceDiagram
  participant F as Video frame
  participant Y as YOLO
  participant D as Duplicate geometry filter
  participant B as ByteTrack
  participant O as Observation
  participant L as Linker
  F->>Y: BGR image
  Y-->>D: boxes, confidence, classes
  D-->>B: filtered Ultralytics Boxes
  B-->>O: local id, pixel box, confidence
  O->>L: time and appearance tracklets after the clip
  L-->>O: provisional global group and candidates
```

YOLO’s default class list is person class 0, confidence and NMS IoU are configurable, and detections are bounded to the image. The duplicate filter runs before tracking: it compares boxes of the same class using intersection over the smaller box plus center-x and bottom-edge alignment. The thresholds are deliberately retained as source constants. This can remove a distinct person whose box overlaps another sufficiently; the repository does not measure its false-suppression rate.

ByteTrack is local to each camera/tracker instance. A local ID can be reused after time/generation changes; `summarize_tracklets` splits long idle gaps and keys observations accordingly. Cross-camera matching is a later hypothesis based on appearance, temporal gap, optional calibration distance and explicitly supplied topology. It rejects concurrent views unless overlap is explicitly declared, handles competing candidates as ambiguous, and assigns group names for display. These groups are not identity verification.

The CITIC GT shown by the app is independent reference floor position. Its MOT-like rows do not supply the camera image bounding boxes needed for ordinary detector evaluation or a complete MTMC identity score. No mAP, precision/recall, IDF1, HOTA or event accuracy should be inferred from a successful run or speed measurement.

## 5. Offline application execution path

```mermaid
flowchart TD
  A[Start Streamlit app.py] --> B[Inspect dataset path]
  B -->|not found / invalid| C[Show setup guidance and stop]
  B -->|valid| D[Select capture cameras and settings]
  D --> E[Construct Settings]
  E --> F[run_analysis]
  F --> G[Read selected videos sequentially at stride]
  G --> H[YOLO then duplicate filter then ByteTrack]
  H --> I[Features observations occupancy and zone events]
  I --> J[Tracklets cross-camera candidates and room rules]
  J --> K[Write JSON CSV thumbnails and annotated videos]
  K --> L[Review results in Streamlit tabs]
```

Startup checks whether the supplied folder can be resolved to captures. Dataset video binaries are not necessary for browsing documentation but are needed for real analysis. The model selector lists local `.pt` files; the core validates the chosen model exists and does not fall back to an online download. The first “Run analysis” action invokes real inference; merely opening the page does not run detector inference. A failed analysis is shown as an error and is not reported as completed.

## 6. Live bridge execution path

```mermaid
flowchart TD
  A[CLI --config] --> B[read_config validation]
  B --> C[Resolve local paths or environment URL values]
  C --> D[Initialize per-camera tracker and CameraManager]
  D --> E[Capture worker for each camera]
  E --> F[Bounded per-camera queue]
  F --> G[Bridge consumes one packet at a time per camera]
  G --> H{Stream epoch changed?}
  H -->|yes| I[Reset only this camera tracker]
  H -->|no| J[Call this camera tracker]
  I --> J
  J -->|inference failure| K[Empty ByteTrack update or camera-local reset]
  J -->|success| L[Feature extraction and observations]
  K --> M[Health and coverage metrics]
  L --> M
  M --> N[Atomic bridge_status.json and event_log SQLite rows]
  N --> O[Stop capture workers and close database]
```

Each camera runs in its own isolated `CameraCaptureWorker` and `CameraProcessingWorker` thread with separate bounded capture and result queues; slow inference or a transient failure on one camera does not block another camera's capture or tracking loop. Bounded queues limit backlog and losses are visible as counters/gaps. Status fields retain version 1 compatibility, including `status`, `frames`, `errors`, `last_seen`, and `epoch` (`epoch` aliases `stream_epoch`/`tracker_epoch`), alongside additive clock/timestamp, freshness TTL, worker-restart, and `observation_segments` fields. SQLite retains `event_log(key,event_type,timestamp,camera,details_json)`.

## 7. Security and privacy boundary

The sample live config uses environment-variable names for stream sources. Do not put credentials in JSON. The bridge avoids serializing full source URLs and raw backend exception strings into status. Optional previews and recorded outputs can contain recognizable video and must be handled under appropriate authorization and retention policy. Local review JSON and output files are not an access-control system.

The application has no user authentication, role-based access control, production VMS/SIEM integration, or privacy/security certification. Site transition messages are review evidence only. The data license/provenance notices are under `data/CITIC/`; review those notices before redistribution or commercial use.

## 8. Configuration, dependencies, and launch

- `requirements.txt` provides application packages (Streamlit, OpenCV, NumPy, PyYAML, pandas/Plotly, Ultralytics and related image utilities) and pytest. Install a PyTorch wheel suitable for the host’s CPU/CUDA setup. Optional ONNX and deep appearance modes require their stated runtime packages.
- `configs/custom_bytetrack.yaml` is the one shared ByteTrack configuration used throughout the project, including the production tracker and diagnostics.
- `configs/live_cameras.example.json` is a schema/example. Its environment variable references must be set before real stream use. `configs/site_example.json` contains placeholder topology.
- The default YOLO file is expected at `models/yolo11n.pt`; binaries are local-only and ignored by Git. A bare legacy filename may resolve to `models/` when present, but missing-file validation remains active.
- Windows convenience entry points are `START_WINDOWS.bat` for Streamlit and `START_LIVE_WINDOWS.bat` for the bridge. Manual commands are shown below. Review batch contents before using them in a different environment.

```powershell
# UI
.\.venv\Scripts\python.exe -m streamlit run app.py

# Bridge; configure source environment variables first
.\.venv\Scripts\python.exe live_bridge.py --config configs\live_cameras.example.json --max-frames 100

# Tests (recorded project command; see validation status below)
.\.venv\Scripts\python.exe -m pytest -v -p no:cacheprovider --basetemp .pytest_tmp_restructure
```

There is one dependency manifest, `requirements.txt`, for both the app and pytest. PyTorch still needs a machine-compatible build, and optional appearance backends may need additional packages.

## 9. Tests: what they cover and what they cannot establish

The automated suite is under `tests/`; `pytest.ini` directs default discovery there. `test_core.py` covers core algorithms/contracts and controlled analysis. `test_yolo_tracker.py` tests model constructor validation and detection/tracker behavior, commonly with mocked YOLO/weights so constructor checks do not rely on a large local model file. `test_video_processing.py` tests queue/drop semantics, file EOF, pacing, timestamps, epochs, outages/shutdown and bridge camera isolation/recovery using deterministic sources. `test_security_v1.py` checks declared site schema and review-only rules. `test_bundled_real_media.py` checks specific bundled media paths/behavior.

Tests demonstrate only their assertions under their controlled inputs. Mocked trackers do not measure detector accuracy; generated/fake capture sources do not certify physical camera networks or every OpenCV backend; constructor tests do not establish GPU compatibility. Manual utilities in `tools/` can load hardware, media and model files and are not automatically part of pytest.

**Recorded validation, not rerun for this guide:** `docs/operations/validation.md` records 57 passing tests using `.venv\Scripts\python.exe -m pytest -v -p no:cacheprovider --basetemp .pytest_tmp_restructure`, plus compilation checks and a 1,500-frame HallWide tracker run. It explicitly treats throughput/filter observations as execution diagnostics, not accuracy results. This walkthrough did not run tests or revalidate that result against the current tree.

## 10. Media timestamp checks

`FramePacket.media_timestamp` is read from OpenCV `CAP_PROP_POS_MSEC / 1000`. The current code maps non-finite and negative values to `None`. After frame one, it also maps zero or a value earlier than the last accepted timestamp to `None`. The first-frame zero value is accepted. Invalid samples do not replace the last accepted timestamp. There is **no maximum forward-jump check**, so a large but finite forward timestamp remains accepted. This is a source-reported position, not a guessed clock. Bridge event and observation times use wall-clock capture time; monotonic time is for durations/latency.

## 11. Development and extension guide

1. Preserve the existing entry points and contracts: `run_analysis`, `run_bridge`, `FramePacket`, per-camera tracker callable shape, status keys, SQLite columns, and the `{"id","box","conf"}` tracking row.
2. Read `docs/api/api_contract.md` and relevant tests before changing public behavior. Keep camera failure state camera-local; test that a healthy second camera continues.
3. Keep detector, tracker and association concepts separate. Detector outputs do not become global identities automatically. Add any association signal as an explicit optional/configured input and keep its uncertainty visible.
4. Use explicit measured calibration/site topology. Do not infer floor maps or camera routes from camera names. Treat transitions as review items.
5. Keep model binaries, credentials, raw video and generated results out of source changes. Never silently fetch weights during constructor validation.
6. Add focused regression tests for changed behavior without changing existing test assertions to force a pass. Use a safe explicit temporary base for pytest if the host’s default temp path is unavailable.
7. Update API/architecture/operations documentation when timestamps, statuses, schemas, failure behavior or outputs change. Use `docs/operations/validation.md` only for checks actually run and clearly distinguish operational execution from accuracy.
8. Keep experiments in `tools/` clearly labeled as diagnostics. They may require real hardware/model/media and should not be treated as deterministic unit tests.

### Practical English-to-Egyptian Arabic mini-glossary

| Term | Meaning in this repository | بالمصري |
|---|---|---|
| Frame | One decoded image from a video stream | فريم: صورة واحدة من الفيديو |
| Detection | A predicted object box and confidence | كشف: مكان الشخص المتوقع ودرجة الثقة |
| Tracker / local ID | Links detections over time in one camera | تتبّع ومعرّف محلي جوه كاميرا واحدة |
| Tracklet | A summarized segment of one local track | مقطع ظهور متلخّص لشخص متتبّع محليًا |
| Re-ID / association | A heuristic link hypothesis between cameras | تخمين ربط بين كاميرتين، مش تأكيد هوية |
| Bounded queue | A queue with a fixed maximum size | طابور سعته محدودة عشان التأخير ما يكبرش بلا نهاية |
| Stream epoch | A generation number that changes after reconnect | رقم جيل بيتغير لما الاتصال يرجع من جديد |
| Ground truth | Independent reference labels/measurements | بيانات مرجعية مستقلة للمقارنة، مش ناتج الذكاء الاصطناعي |
| Calibration / homography | Explicit mapping from image points to floor coordinates | معايرة بتحوّل نقطة من الصورة لإحداثيات أرضية |
| Operational metric | Runtime/health measurement, not accuracy | قياس تشغيل زي السرعة والأخطاء، مش مقياس دقة |

## 12. Known limitations and evidence boundaries

- Different people with heavily overlapping boxes may be removed by the duplicate filter; its false-suppression accuracy has not been measured on representative annotated footage.
- Cross-camera groups, route suggestions and event transitions are heuristic/provisional and require human review. Global labels can change in the live rolling window.
- No automatic identity accuracy metric follows from the included world-position GT alone.
- Source timestamps have no forward-jump limit and can be unreliable depending on the OpenCV source/backend.
- Per-camera capture and processing workers run in Python threads (not OS child processes); Python threads cannot forcibly cancel arbitrary stuck native OpenCV/inference calls, and VRAM scales with camera count.
- RTSP/NVR operation, physical cameras, native read timeout behavior and production deployment were not verified by this walkthrough. The recorded validation document reports fake-source reconnect testing only.
- A saved test count or benchmark in documentation is historical evidence. This guide itself made no test, compile, UI startup, camera, model-download, or accuracy claim based on a new run.

