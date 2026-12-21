# Installation, Validation, and Evaluation Guide

## 1. Clean-Environment Installation

Use Python 3.11 or 3.12 in a project-local `.venv`. Install the PyTorch wheel matching your host (CPU or CUDA) first, then install `requirements.txt`.

### Linux / macOS (verified clean install on Python 3.12, CPU)

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m pip check
python scripts/validate_setup.py
```

### Windows (PowerShell)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
# Install the CPU or CUDA PyTorch wheel appropriate for this host.
python -m pip install -r requirements.txt
python -m pip check
python scripts/validate_setup.py
```

Place local YOLO11n weights at `models/yolo11n.pt` (SHA-256 verified against `configs/model_manifest.json`), or set `analysis.model` to another existing local path. Startup and runtime never silently download missing weights. Detection defaults: `conf=0.25`, `iou=0.7`, `imgsz=640`, `classes=[0]` (COCO person).

## 2. Automated Tests & Preflight

Run from the repository root:

```bash
.venv/bin/python -m pytest -v -p no:cacheprovider
.venv/bin/python scripts/validate_setup.py
```

- `pytest.ini` scopes discovery to `tests/`.
- Real-media tests (`tests/test_real_yolo_bytetrack_integration.py`, `tests/test_bundled_real_media.py::test_three_real_capture1_videos_present`) skip cleanly when gitignored local weights (`models/yolo11n.pt`) or CITIC `.mp4` videos are not locally staged.
- `scripts/validate_setup.py` checks all 11 core CV/tracking packages, 3 UI packages, FFmpeg `libx264`, all 5 YAML/JSON config files, and `configs/model_manifest.json` SHA-256 checksums.

## 3. Detection & Single-Camera Tracking Evaluation

Bundled CITIC MOT15 files (`data/CITIC/capture*_gt.mot.txt`) contain world floor `(x, y, z)` coordinates (`bb_left == -1`), NOT image-space bounding boxes. Never use them for 2D mAP/MOTA/HOTA.

### Legally Usable 2D Evaluation Datasets & Formats

- **COCO 2017 val (`person` class):** Annotations licensed under **CC BY 4.0** (images subject to Flickr terms). Format: COCO JSON (`images`, `annotations` with `[x, y, w, h]`, `categories`). Supported directly via `video_processing.load_coco_person_annotations()` and `--annotations`.
- **MOT17 / MOT20:** Research benchmarks (CC BY-NC-SA 3.0). Format: MOTChallenge 2D CSV (`frame,id,x,y,w,h,conf,...`). Supported directly via `video_processing.load_mot2d_annotations()`, `tools/person1_detection_evaluation.py --annotations`, and `tools/compare_trackers.py --gt-mot`.

### Example Commands

```bash
# Operational detection summary (or full P/R/F1/mAP@0.5/mAP@0.5:0.95/FPR/FNR when --annotations is supplied)
.venv/bin/python tools/person1_detection_evaluation.py --video path/to/video.mp4 --annotations path/to/gt_2d.txt --max-frames 300 --device cpu

# Same-frame ByteTrack vs BoT-SORT comparison (adds MOTA/IDF1/HOTA/IDSW/Frag/MT/ML when --gt-mot is supplied)
.venv/bin/python tools/compare_trackers.py --video path/to/video.mp4 --gt-mot path/to/gt_2d.txt --max-frames 300 --device cpu
```

## 4. Person 2 Multi-Camera Calibration, Holdout & Event Evaluation

```bash
.venv/bin/python tools/person2_evaluation.py --journeys 150 --seed 2026 --max-fmr 0.02
```

Writes both machine-readable JSON and human-readable Markdown summaries under `outputs/person2/evaluation/`, enforcing zero split leakage (`verify_no_split_leakage`), calibration-frozen thresholds, holdout comparison (`no_link_baseline` vs `appearance_only_baseline` vs `full_linker_locked`), failure analysis, and event precision/recall/F1/boundary-accuracy/duplicate-rate metrics.

## 5. Multi-Camera Performance & Reliability Benchmark

```bash
.venv/bin/python tools/benchmark_pipeline.py --cameras 1 2 4 --frames 40
```

Measures per-camera FPS, aggregate throughput, ByteTrack latency, queue delay, dropped-frame rate, camera disconnect/reconnect recovery time, RSS memory, and Person 2 event-generation latency (pass `--real-yolo` when local `models/yolo11n.pt` is staged).

## 6. Live Bridge Credentials

Use `SENTINEL_CAM_01_URL`, `SENTINEL_CAM_02_URL`, and `SENTINEL_CAM_03_URL` (or `device_index` for an authorized local webcam, or `path` for a local video) in your bridge JSON config. Never store passwords in JSON files. The bridge writes `bridge_status.json` and `events.sqlite3` into its configured output directory.
