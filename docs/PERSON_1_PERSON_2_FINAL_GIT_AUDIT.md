# SENTINEL Production — Final Person 1 & Person 2 Git Audit and Person 3 Handoff

- **Audit Date:** 21 December 2026
- **Repository:** `https://github.com/nour-hossam7/SENTINEL_Production`
- **Scope:** Final Git verification, tracking integrity, documentation honesty check, safe verification checks, and technical handoff to Person 3 (Backend, Database & API Integration) after completing Person 1 (Computer Vision & Video Processing) and Person 2 (Multi-Camera Tracking & Event Intelligence).

---

## 1. Current Branch and Remote Information

| Property | Value |
|---|---|
| Current branch | `main` |
| Tracking branch | `origin/main` |
| Remote (`origin`) | `https://github.com/nour-hossam7/SENTINEL_Production.git` (fetch & push) |
| Remote `origin/main` HEAD (verified via `git ls-remote`) | `593fd2a8e3ba368836eed24e7a207bf75ec4ac58` (`593fd2a person 2`) |
| Local `main` HEAD before audit | `593fd2a` (0 ahead, 0 behind `origin/main`, with 24 modified + 3 untracked files) |
| Local `main` HEAD after implementation commit | `3eab9db0c14d88fc3655b682e2861729e590eb52` (`3eab9db`) |
| Synchronization status | **Not pushed** — local `main` is ahead of `origin/main`; awaiting explicit user confirmation before pushing |

---

## 2. Git Status Before and After the Audit

### Before Audit
- Branch `main` was at `593fd2a` (up to date with `origin/main`).
- Working tree contained **24 modified tracked files**, **3 untracked source/test files**, **0 deleted files**, and **0 staged files**:
  - Untracked: `video_processing/evaluation.py`, `tools/benchmark_pipeline.py`, `tests/test_person1_person2_complete.py`.
  - Ignored directories present locally: `.venv/`, `outputs/`, and Python `__pycache__/` directories.
- Documentation audit identified a minor stale phrase in `README.md` Section 21 ("a clean installation ... have not been validated" contradicted the verified clean Python 3.12 CPU `.venv` pass) and aligned `README.md`, `docs/PERSON_1_VALIDATION_REPORT.md`, and `docs/PERSON_2_EVALUATION_REPORT.md` to explicitly separate **Implemented and software-tested** components from **Deferred real-world validation**.

### After Audit
- All 27 verified Person 1 & Person 2 implementation, test, and documentation files were staged cleanly (excluding all ignored files, `.venv/`, `outputs/`, weights, datasets, and temporary caches) and committed in `3eab9db`.
- This audit report (`docs/PERSON_1_PERSON_2_FINAL_GIT_AUDIT.md`) is committed immediately afterward so the working tree is completely clean (`nothing to commit, working tree clean`).
- History was **not** rewritten, **no** force-push was performed, and **no** push to `origin/main` was executed without authorization.

---

## 3. Files Modified, Added, Deleted, Ignored, and Tracked

### Modified Tracked Files (24 files in `3eab9db`)
- **Person 1 — Core CV, Ingestion & Packaging:**
  - `citic_core.py`
  - `live_bridge.py`
  - `video_processing/__init__.py`
  - `video_processing/capture.py`
  - `video_processing/processing.py`
  - `scripts/validate_setup.py`
  - `tools/person1_detection_evaluation.py`
  - `tools/compare_trackers.py`
- **Person 2 — Multi-Camera Association, Rules, Metadata & Evaluation:**
  - `multi_camera_intelligence/__init__.py`
  - `multi_camera_intelligence/association.py`
  - `multi_camera_intelligence/evaluation.py`
  - `multi_camera_intelligence/metadata.py`
  - `multi_camera_intelligence/rules.py`
  - `tools/person2_evaluation.py`
- **Tests:**
  - `tests/test_bundled_real_media.py`
  - `tests/test_live_bridge_processing.py`
  - `tests/test_person1_hardening.py`
- **Documentation:**
  - `README.md`
  - `docs/PERSON_1_VALIDATION_REPORT.md`
  - `docs/PERSON_2_EVALUATION_REPORT.md`
  - `docs/api/api_contract.md`
  - `docs/guides/installation_and_testing.md`
  - `docs/guides/video_ingestion.md`
  - `docs/operations/camera_health.md`

### Added Files (3 files in `3eab9db` + 1 audit report)
- `video_processing/evaluation.py` — 2D COCO/MOT2D detection and single-camera MOT evaluators (`evaluate_detections`, `evaluate_single_camera_tracking`, strict world-only CITIC GT rejection).
- `tools/benchmark_pipeline.py` — Multi-camera scaling and reconnect recovery benchmark CLI.
- `tests/test_person1_person2_complete.py` — 15 unit, regression, failure-injection, and full Person 1 → Person 2 integration tests.
- `docs/PERSON_1_PERSON_2_FINAL_GIT_AUDIT.md` — This final Git audit and Person 3 handoff report.

### Deleted Files
- **None (0 files deleted).**

### Tracked Repository Inventory Verification
All core Person 1 & Person 2 modules, configs, scripts, tools, tests, and docs were verified on disk and via `git ls-files`:
- Root modules: `citic_core.py`, `live_bridge.py`, `site_security.py`, `app.py`, `requirements.txt`, `pytest.ini`, `README.md`, `.gitignore`.
- `video_processing/`: `__init__.py`, `capture.py`, `processing.py`, `evaluation.py`.
- `multi_camera_intelligence/`: `__init__.py`, `association.py`, `evaluation.py`, `metadata.py`, `rules.py`.
- `configs/`: `custom_bytetrack.yaml`, `custom_botsort.yaml`, `live_cameras.example.json`, `model_manifest.json`, `requirements-cv.lock.txt`, `requirements-full.lock.txt`, `site_example.json`.
- `scripts/`: `__init__.py`, `cleanup_runs.py`, `validate_setup.py`.
- `tools/`: 14 CLI diagnostic, benchmark, and evaluation scripts including `person1_detection_evaluation.py`, `compare_trackers.py`, `person1_condition_evaluation.py`, `person2_evaluation.py`, `benchmark_pipeline.py`, `live_stream_disconnect_test.py`.
- `tests/`: 14 automated test modules including `test_person1_person2_complete.py`, `test_person2_intelligence.py`, `test_person1_hardening.py`, `test_video_processing.py`, `test_live_bridge_processing.py`, `test_yolo_tracker.py`.
- `docs/`: 14 documentation files across `docs/`, `docs/api/`, `docs/architecture/`, `docs/development/`, `docs/guides/`, `docs/operations/`.

### Gitignored Assets Analysis (`.gitignore`)

| Asset / Path | `.gitignore` Rule | Intentionally Ignored? | Required for Local Execution? | Should Remain Outside Git? | Impact of Absence on Reproducibility |
|---|---|---|---|---|---|
| `models/yolo11n.pt` (and `*.pt`, `*.pth`, `*.onnx`, `*.engine`) | `*.pt`, `*.pth`, `*.onnx`, `*.engine` | **Yes** | Yes, for real YOLO inference and real-media integration tests (not required for mocked/synthetic unit & P2 tests) | **Yes** (5.6 MB binary weights + AGPL-3.0 / Enterprise licensing terms) | `scripts/validate_setup.py` verifies presence & SHA-256 against tracked `configs/model_manifest.json` (`0EBBC80D...644EE1`); runtime never silently downloads weights. Absence causes the 2 real-YOLO tests to skip cleanly and `validate_setup.py` to exit `1`. |
| Approved CITIC videos (`data/CITIC/capture*/`, `*.mp4`, `*.avi`, `*.mov`, `*.mkv`) | `data/CITIC/capture*/`, `*.mp4` | **Yes** | Yes, for real-video offline/bridge runs and bundled-media test | **Yes** (large video binaries; CC BY-NC-SA 4.0 non-commercial license) | Tracked metadata (`data/CITIC/DATASET_SOURCE.txt`, `CITATION.cff`, `timesyncs.csv`, `paths.csv`) documents provenance. Absence causes `test_three_real_capture1_videos_present` and the 2 real-YOLO integration tests to skip cleanly. |
| Generated evaluation reports (`outputs/person2/evaluation/*.json`, `*.md`, `outputs/person1/...`) | `outputs/` | **Yes** | No (regenerated on demand by `tools/person2_evaluation.py` and Person 1 CLIs) | **Yes** (timestamped runtime artifacts) | Fully reproducible via seeded CLI commands (e.g., `tools/person2_evaluation.py --journeys 150 --seed 2026 --max-fmr 0.02`); key numbers are recorded in `docs/PERSON_2_EVALUATION_REPORT.md` and `docs/PERSON_1_VALIDATION_REPORT.md`. |
| Benchmark outputs (`outputs/benchmarks/pipeline_benchmark_*.json`) | `outputs/` | **Yes** | No (regenerated on demand by `tools/benchmark_pipeline.py`) | **Yes** (host-specific timestamped benchmark JSON) | Reproducible via `tools/benchmark_pipeline.py --cameras 1 2 4 --frames 40`; CPU-only measurements depend on host hardware and are documented with exact hardware context. |
| Local datasets & 2D annotation files (`data/CITIC/BLE/`, `data/CITIC/map_config/`, external COCO/MOT2D) | `data/CITIC/BLE/`, `data/CITIC/map_config/` (while `!data/CITIC/*.txt`, `*.csv`, `*.md`, `*.cff`, `*.py` are tracked) | **Yes** | Only for 2D mAP/MOTA/HOTA evaluation on real footage (`--annotations` / `--gt-mot`) | **Yes** (external benchmark datasets and private/site datasets must not be committed) | Tracked `data/CITIC/capture*_gt.mot.txt` contains world floor `(x, y, z)` coordinates only (`bb_left == -1`); `video_processing/evaluation.py` explicitly rejects world-only files so invalid 2D metrics can never be fabricated. |
| Virtual environment & caches (`.venv/`, `__pycache__/`, `.pytest_cache/`) | `.venv/`, `__pycache__/`, `.pytest_cache/` | **Yes** | `.venv/` required for local execution | **Yes** (platform-specific binaries and bytecode) | Recreated cleanly from tracked `requirements.txt`, `configs/requirements-cv.lock.txt`, and `docs/guides/installation_and_testing.md`. |

---

## 4. Missing, Incorrectly Tracked, or Out-of-Scope File Check

- **Missing Person 1 / Person 2 source, test, config, or doc files:** **None.** Every module referenced in the validation/evaluation reports exists on disk and is now tracked in Git.
- **Accidental secrets or credentials:** **None detected.** Diff and new files scanned for API keys, private keys, tokens, and hardcoded passwords; zero matches. Example stream config (`configs/live_cameras.example.json`) uses environment-variable names only.
- **Accidental large binary files:** **None staged or tracked.** All 27 committed files are UTF-8 source/test/doc text files.
- **Unrelated Person 3 / Person 4 scope:** **None mixed in.** No FastAPI/Uvicorn backend, PostgreSQL/SQLAlchemy database, VMS/SIEM integration, frontend rewrite, RAG, or LLM Assistant code was introduced.

---

## 5. Safe Final Verification Results

Executed on Linux x86_64 (4 vCPU, 15.64 GB RAM, CPU-only, clean `.venv` with Python `3.12.16`, PyTorch `2.16.0+cpu`, `ultralytics==8.4.235`, `lap==0.5.14`, `opencv-python==5.1.0.95`, `imageio-ffmpeg==0.8.2`, `streamlit==1.68.0`, `pytest==9.2.0`):

| Check | Command | Outcome | Classification |
|---|---|---|---|
| Automated test suite | `.venv/bin/python -m pytest -v -p no:cacheprovider` | **139 passed, 3 skipped, 0 failed** (`27.49s`) | **Passed** (3 skipped due to unavailable external assets) |
| Python compilation | `py_compile` over all 49 project `.py` files | **49 / 49 compiled cleanly** | **Passed** |
| Dependency consistency | `.venv/bin/python -m pip check` | `No broken requirements found.` | **Passed** |
| Environment & config validation | `.venv/bin/python scripts/validate_setup.py` | 11/11 core CV packages `[OK]`, 3/3 UI packages `[OK]`, `libx264=yes`, 5/5 YAML/JSON configs `[OK]`; `yolo11n` `[FAIL]` (exit `1` because gitignored `models/yolo11n.pt` is absent locally) | **Passed (software & configs)** / **Blocked by unavailable external asset (`models/yolo11n.pt`)** |
| CLI `--help` smoke checks | `live_bridge.py`, `tools/person1_detection_evaluation.py`, `tools/compare_trackers.py`, `tools/person1_condition_evaluation.py`, `tools/person2_evaluation.py`, `tools/benchmark_pipeline.py` | **6 / 6 `[OK]`** | **Passed** |
| Whitespace / patch hygiene | `git diff --check` | Zero errors (trailing EOF blank lines caught & fixed before commit) | **Passed** |

### Exact Breakdown of the 3 Skipped Tests (Not Failures)
1. `tests/test_bundled_real_media.py::test_three_real_capture1_videos_present` — skipped because gitignored `data/CITIC/capture1/*.mp4` videos are not staged in this clean checkout.
2. `tests/test_real_yolo_bytetrack_integration.py::test_real_yolo11n_and_bytetrack_detect_and_persist_id_on_citic_video` — skipped because gitignored `models/yolo11n.pt` and `data/CITIC/capture1/*.mp4` are not staged locally.
3. `tests/test_real_yolo_bytetrack_integration.py::test_real_multi_camera_live_bridge_with_real_yolo_and_previews` — skipped because gitignored `models/yolo11n.pt` and `data/CITIC/capture1/*.mp4` are not staged locally.

---

## 6. Documentation Verification

Reviewed all primary documentation files:
- `README.md`
- `docs/PERSON_1_VALIDATION_REPORT.md`
- `docs/PERSON_2_EVALUATION_REPORT.md`
- `docs/guides/installation_and_testing.md`
- `docs/api/api_contract.md`
- `docs/guides/video_ingestion.md`
- `docs/operations/camera_health.md`

**Verification findings:**
- Every document explicitly distinguishes **Implemented and software-tested** components from **Deferred real-world validation**.
- Existing local benchmark results (historical Windows RTX 4060 single-stream/localhost MJPEG runs in `PERSON_1_VALIDATION_REPORT.md`, 150-journey staged calibration/holdout benchmark in `PERSON_2_EVALUATION_REPORT.md`, and 4-vCPU synthetic-detector ByteTrack scaling benchmark in `PERSON_1_VALIDATION_REPORT.md` §13) are preserved with their exact experimental context and never presented as real-world accuracy or deployment capacity guarantees.
- No fabricated metrics, fake evidence links, or overstated identity claims exist.
- Fixed one stale sentence in `README.md` §21 that previously stated clean installation had not been validated, and aligned §20–21 with the final clean-environment verification and deferred-validation framing.

---

## 7. Commit Hash

- **Person 1 & Person 2 Implementation, Tests & Documentation Commit:**
  - Full SHA: `3eab9db0c14d88fc3655b682e2861729e590eb52`
  - Short SHA: `3eab9db`
  - Branch: `main`
  - Parent: `593fd2a` (`person 2`)
  - Summary: `Complete Person 1 & Person 2 hardening, evaluation, and P1->P2 integration` (`27 files changed, 3523 insertions(+), 214 deletions(-)`)
- **Final Audit Report Commit:** Created immediately following `3eab9db` to track `docs/PERSON_1_PERSON_2_FINAL_GIT_AUDIT.md` cleanly on `main`.

---

## 8. Push Status

- **Status:** **Not pushed** (per repository safety rules: do not push to `main` without explicit user confirmation).
- Local `main` is ahead of `origin/main` (`593fd2a`) with zero conflicts and zero remote drift.
- **Exact safe push commands for user approval and execution:**

```bash
git fetch origin
git status -sb
git log --oneline origin/main..HEAD
git push origin main
```

---

## 9. Deferred Real-World Validation Requirements

The following items are **deferred real-world validation** (requiring external datasets, model weights, or physical hardware not available in this environment) — they are **not** missing software implementations:

1. **Real YOLO inference on staged weights & approved footage:** Stage `models/yolo11n.pt` (matching `configs/model_manifest.json` SHA-256) and approved `.mp4` videos, then run `scripts/validate_setup.py` and `pytest -v -p no:cacheprovider` (to run all 142 tests with 0 skipped).
2. **Real-video 2D detection & single-camera MOT metrics (`mAP`, P/R/F1, `IDF1`, `HOTA`, `MOTA`):** Supply legally licensed 2D image-space annotations (COCO JSON or MOT2D CSV) to `tools/person1_detection_evaluation.py --annotations ...` and `tools/compare_trackers.py --gt-mot ...`.
3. **Real-site cross-camera identity evaluation:** Collect consented multi-camera pilot footage with ground-truth cross-camera IDs (Technical Plan p. 12: 20–30 volunteers, 2 independent reviewers) and run the existing calibration/holdout evaluator without leakage.
4. **Physical webcam and RTSP/NVR stream testing:** Run `live_bridge.py` against authorized physical webcams (`device_index`) and real RTSP/NVR endpoints under actual network interruption and long-running soak conditions.
5. **Real CUDA GPU multi-camera performance benchmarking:** Execute `tools/benchmark_pipeline.py --real-yolo --cameras 1 2 4 --device 0` on target GPU hardware to measure actual VRAM growth, latency, and throughput before claiming camera capacity.
6. **Production Re-ID validation:** Supply vetted local person-ReID ONNX weights (not default HSV or ImageNet ResNet18) and calibrate thresholds on real site footage before enabling cross-camera linking in a pilot.

---

## 10. Final Readiness Summary & Status Matrix

**Final Readiness Decision:** **READY FOR PERSON 3 INTEGRATION (SOFTWARE BASELINE COMPLETE & VERIFIED; REAL-WORLD DATA/HARDWARE VALIDATION DEFERRED).**

| Area | Status | Evidence | Remaining Action |
|---|---|---|---|
| Person 1 implementation | **Complete (software)** | `citic_core.py`, `live_bridge.py`, `video_processing/{capture,processing,evaluation}.py`, `scripts/validate_setup.py`, `tools/{person1_detection_evaluation,compare_trackers,benchmark_pipeline}.py` committed in `3eab9db`; 49/49 `.py` files compile; 5/5 configs valid; 6/6 CLI `--help` checks pass. | Deferred real-world validation once local `models/yolo11n.pt`, 2D GT, RTSP/webcam hardware, and GPU host are available. |
| Person 1 tests | **Verified (software)** | `pytest` passes all non-external-media Person 1 unit, hardening, ingestion, worker-isolation, evaluation, and Streamlit render tests within the **139 passed, 3 skipped, 0 failed** suite. | Re-run full suite after staging local `models/yolo11n.pt` + CITIC `.mp4` to execute the 3 skipped real-media tests. |
| Person 2 implementation | **Complete (software)** | `multi_camera_intelligence/{association,rules,metadata,evaluation}.py` and `tools/person2_evaluation.py` committed in `3eab9db`; calibrated holdout staged benchmark (`IDF1=0.9793`, `FMR=0.00%`, Event F1=`1.0`, zero leakage). | Deferred real-site pilot calibration and vetted local person-ReID ONNX validation. |
| Person 2 tests | **Verified (software)** | All Person 2 association, monotonic similarity, entry/exit zones, overlapping occupancy, rule engine, coverage-gap, metadata, review-state, and zero-leakage evaluation tests pass (`0` failed). | Add real-site pilot regression fixtures once annotated pilot data exists. |
| P1 → P2 integration | **Verified (software)** | Canonical 13-field `TrackingObservation` contract validated across `citic_core.py`, `live_bridge.py`, and `multi_camera_intelligence/`; end-to-end `test_full_person1_to_person2_end_to_end_pipeline` passes. | Execute end-to-end live-bridge run with real YOLO11n + approved multi-camera RTSP feeds when available. |
| Documentation | **Verified** | `README.md`, `docs/PERSON_1_VALIDATION_REPORT.md`, `docs/PERSON_2_EVALUATION_REPORT.md`, `docs/api/api_contract.md`, `docs/guides/{installation_and_testing,video_ingestion}.md`, `docs/operations/camera_health.md` audited and aligned with honest software-tested vs. deferred-validation framing. | Update validation sections only when deferred real-world runs produce new evidence. |
| Git tracking | **Clean & Verified** | 27 Person 1 & Person 2 files committed in `3eab9db` + this audit report tracked cleanly; 0 secrets, 0 large binaries, 0 P3/P4 scope leaks, all sensitive/large assets properly gitignored. | None locally. |
| Remote synchronization | **Pending user approval** | Local `main` is ahead of `origin/main` (`593fd2a`); no conflicts; not pushed per strict no-push-without-authorization rule. | User reviews commits and runs `git push origin main`. |

---

## 11. Technical Handoff to Person 3 (Backend, Database & API Integration)

This section provides the exact modules, data contracts, identifiers, and assumptions Person 3 should build against without modifying Person 1 or Person 2 internals.

### 11.1 Existing Modules Person 3 Must Integrate With
- **Live Ingestion & Stream Coordinator:** `live_bridge.py` (`run_bridge(config_path, max_frames=0, tracker_factory=None, output_dir=None)`), writing atomic `bridge_status.json` and SQLite `events.sqlite3`.
- **Offline Batch Analytics Core:** `citic_core.py` (`Settings`, `YoloTracker`, `run_analysis(...)`, `link_tracks(...)`, `get_appearance_backend_info(...)`).
- **Person 1 Video & Health Primitives:** `video_processing` (`CameraManager`, `CameraCaptureWorker`, `FramePacket`, `assess_health_freshness`, `DEFAULT_HEALTH_TTL_SECONDS`).
- **Person 2 Intelligence & Contracts:** `multi_camera_intelligence`:
  - `metadata.py`: `TrackingObservation`, `ObservationSegment`, `RuleEvent`, `EvidenceRef`, `validate_observation_contract()`, `build_evidence_ref()`, `normalize_review_state()`, `update_review_state()`, `make_idempotent_event_id()`, `make_evidence_id()`, `utc_iso()`.
  - `association.py`: `AssociationConfig`, `associate_track_segments()`, `calibrate_association_thresholds()`.
  - `rules.py`: `RuleEngine`, `ZoneDwellRule`, `AggregateOccupancyRule`, `deduplicate_events()`, `merge_or_update_events()`.
- **Site Topology & Transition Rules:** `site_security.py` (room/camera graph validation and v1 transition rules; example schema in `configs/site_example.json`).

### 11.2 Canonical Observation, Health & Event Data Contracts

1. **Person 1 → Person 2 `TrackingObservation`** (`multi_camera_intelligence.metadata.TrackingObservation`, validated via `validate_observation_contract()`):
   - Core fields: `camera_id`, `frame_id`, `frame_timestamp`, `timestamp_source`, `timestamp_uncertainty_ms`, `local_track_id`, `tracker_epoch`, `track_segment_id`, `bbox` (`[x1, y1, x2, y2]` pixel xyxy), `confidence`, `camera_health_state`, `coverage_gap_active`, `frame_size`.
   - Legacy v1 aliases (`camera`, `frame`, `time`, `local_id`, `key`, `box`, `conf`) remain present on observation dicts for backward compatibility.
   - `appearance_feature` (`feature`) is **ephemeral in memory only** and must **never** be persisted into PostgreSQL, JSON APIs, or logs.

2. **`ObservationSegment`** (`bridge_status.json["observation_segments"]` & `citic_core` tracklets):
   - Fields: `segment_id`, `camera_id`, `local_track_id`, `tracker_epoch`, `start_timestamp`, `end_timestamp`, `start_sec`, `end_sec`, `frame_count`, `quality_state`, `clock_uncertainty_ms`, `coverage_gap_overlapping`, `source_locator`.

3. **`RuleEvent`** (`bridge_status.json["rule_events"]` & offline `rule_events.json`):
   - Fields: `event_id` (deterministic SHA-256 idempotent key), `event_type`, `rule_id`, `rule_version`, `site_id`, `camera_id`, `zone_id`, `segment_id`, `related_candidate_links`, `observed_interval` (`{start_sec, end_sec, start_at, end_at}`), `confirmed_intervals`, `missing_intervals`, `uncertain_boundaries`, `duration_sec`, `event_confidence`, `quality_state` (`valid` | `degraded` | `partial` | `unavailable`), `clock_uncertainty_ms`, `coverage_gaps`, `evidence_refs`, `detection_source`, `event_status` (`active` | `closed` | `incomplete`), `review_state` / `review_status`, `created_at`, `identity_verified` (always `False`), `metadata`.
   - Backend upsert semantics: use `event_id` as the idempotent primary/unique key (`ON CONFLICT (event_id) DO UPDATE`) and align with `merge_or_update_events()`.

4. **Cross-Camera Candidate Links** (`bridge_status.json["candidate_outcomes"]` & `link_tracks()`):
   - Outcomes strictly in `VALID_ASSOCIATION_OUTCOMES = {"confirmed", "rejected", "uncertain"}`.
   - Include `src_camera`, `dst_camera`, `src_segment_id`, `dst_segment_id`, `appearance_similarity`, `temporal_compatibility`, `transition_compatible`, `zone_compatible`, `clock_uncertainty_ms`, `coverage_gap_overlapping`, `score`, `decision_threshold`, `outcome`, `reasons`, `decision_reason`, `evidence_refs`.

5. **Camera Health Snapshot** (`bridge_status.json["cameras"][<camera_id>]`):
   - Preserves all v1 keys (`status`, `epoch`, `frames`, `dropped_frames`, `failed_reads`, `coverage_gaps`, etc.) plus additive Technical Plan fields (`state`, `updated_at`, `last_frame_at`, `tracker_epoch`, `expected_fps`, `downtime_seconds`, `queue_delay_seconds`, `clock_alignment_method`, `clock_offset_ms`, `clock_uncertainty_ms`, `clock_sync_verified`, `health_ttl_seconds`, `gap_intervals`, `is_file_source`, `is_device_source`, `processing_worker_status`, `capture_worker_restarts`, `processing_worker_restarts`).
   - Top-level freshness check: Person 3 API health endpoints should call `video_processing.assess_health_freshness(status_payload)` to detect stale bridge snapshots and inspect `run_partial`.

### 11.3 Existing Identifiers & Semantics
- `camera_id`: Configured camera identifier (e.g., `CAM_01`, `HallWide`).
- `local_track_id`: Per-camera ByteTrack integer ID (`>= 1`). **Local and temporary only** — resets on tracker expiry (>90 updates), reconnect, or restart. Never treat as a person identity.
- `tracker_epoch` (alias `stream_epoch`, `epoch`): Monotonic integer incremented on every reconnect, worker restart, or material timestamp discontinuity. Prevents ID collisions across stream generations.
- `track_segment_id` (e.g., `CAM_01:E2:L4` or `HallWide:12:S2`): Camera + epoch + local track (and offline split suffix) unique handle for a contiguous track segment.
- Provisional `global_id`: Hypothesis label assigned only to `confirmed` cross-camera links; unlinked and `uncertain` segments remain independent. Always accompanied by `identity_verified: false`.
- `event_id` (`evt-<rule_id>-<16hex>`): Deterministic SHA-256 key from `(site_id, rule_id, rule_version, camera_id, zone_id, segment_id, occurrence_bucket)`.
- `evidence_id` (`evd-<16hex>`): Deterministic opaque ID from `(camera_id, recording_locator, start_sec, end_sec)`.

### 11.4 Evidence References (`EvidenceRef`)
- Fields: `evidence_id`, `camera_id`, `recording_locator`, `start_sec`, `end_sec`, `start_at`, `end_at`, `start_frame`, `end_frame`, `status` (`available` | `pending` | `unavailable` | `expired`), `expires_at`, `content_type`.
- **Honesty invariant:** When no real local recording or media archive locator exists (e.g., live bridge without clip recording enabled), `build_evidence_ref()` sets `status="unavailable"` and `recording_locator=""`. Person 3 must **never** synthesize playable URLs for `unavailable` evidence refs; it should map real local/VMS locators to short-lived signed clip URLs with TTL (`expires_at`) and RBAC enforcement.

### 11.5 Event Review States & Audit Workflow
- Canonical states (`VALID_REVIEW_STATES`): `"pending"`, `"confirmed"`, `"rejected"`, `"uncertain"` (aliases like `"Pending Review"` / `"pending_review"` normalize via `normalize_review_state()`).
- Use `update_review_state(event, new_state, reviewer=..., note=..., reviewed_at_unix=...)` as the reference transition contract and persist immutable audit history (reviewer identity, role, timestamp, note, prior/new state) in PostgreSQL.

### 11.6 Backend Consumption Interfaces
- **Snapshot/Polling Integration (Immediate):** Read `bridge_status.json` (written atomically via temp-file + retry replace) and validate freshness with `assess_health_freshness()`; read legacy transition rows from `events.sqlite3` (`event_log` table — keep existing schema intact).
- **Direct Python / Worker Integration:** Invoke `RuleEngine.evaluate(...)` and `associate_track_segments(...)` or wrap `live_bridge.run_bridge(...)` in a managed service worker publishing `RuleEvent`, `ObservationSegment`, candidate outcomes, and `CameraHealth` payloads into PostgreSQL/FastAPI endpoints.
- **Offline Analysis Integration:** Consume `citic_core.run_analysis()` run directories (`summary.json`, `observations.csv`, `tracklets.csv`, `candidate_links.csv`, `rule_events.json`, `events.csv`).

### 11.7 Key Integration Risks & Assumptions for Person 3
1. **No Verified Identity / Human-in-the-Loop Requirement:** Neither ByteTrack nor Person 2 establishes human identity or access authorization. All UI/API views must label cross-camera links and alerts as provisional/reviewable (`identity_verified: false`).
2. **Clock Synchronization Is Unverified by Default:** `clock_sync_verified` defaults to `false` (`clock_alignment_method="host_wall_clock_unverified"`). Do not merge cross-camera timelines assuming UTC accuracy unless NTP/PTP alignment and `clock_uncertainty_ms` are measured and configured.
3. **Stream Credentials & PII Handling:** Never persist RTSP credentials or full stream URLs into DB tables, logs, or API responses (Person 1 keeps credentials in env vars and redacts URLs in health/errors). Enforce retention/TTL policies on clips, previews, and SQLite/PostgreSQL event tables.
4. **Per-Camera Memory & Thread Limits:** `live_bridge.py` allocates one YOLO detector + ByteTrack instance per camera in daemon threads; native OpenCV blocked reads cannot be forcefully killed inside Python threads. For multi-camera production services, Person 3 should plan supervised worker processes, memory budgets, and health-TTL alerting.
5. **Licensing Constraints:** `ultralytics==8.4.235` + `models/yolo11n.pt` are AGPL-3.0 (or Ultralytics Enterprise), and CITIC recordings are CC BY-NC-SA 4.0 (non-commercial). Clear commercial/deployment licensing before production rollout.
6. **Backward Compatibility:** Keep existing `bridge_status.json` v1 keys, `events.sqlite3` `event_log` schema, tracker row `{"id", "box", "conf"}`, and `run_bridge()` signature intact when adding backend adapters.
