# Installation and Testing

## Installation

Use Python 3.11 or 3.12 in a project-local environment. Select and install the PyTorch wheel that matches the machine (CPU-only or the installed CUDA runtime) before installing the application requirements. `requirements.txt` installs the app, Ultralytics, OpenCV, NumPy, directly imported PyYAML, and pytest. This is the project's single dependency manifest. A clean environment has not been tested.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
# Install the CPU or CUDA PyTorch wheel appropriate for this host.
python -m pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

Place the YOLO weights at `models/yolo11n.pt` or set `analysis.model` to another project-local or absolute weights path. Startup validates the local model path; it does not silently substitute a remote download. Use `analysis.conf`, `analysis.iou`, and optionally `analysis.classes` to tune detection filtering. The defaults are confidence `0.25`, IoU `0.7`, and person class `[0]`.

## Tests and local video checks

```powershell
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m pytest -v
.venv\Scripts\python.exe tools\run_tracker_integration.py
python live_bridge.py --config configs/live_cameras.example.json --max-frames 100 --output-dir outputs/bridge_smoke
```

The test suite uses deterministic fake capture sources and generated local videos. `tools/run_tracker_integration.py` uses the bundled HallWide recording and actual YOLO/ByteTrack weights. Run commands from the repository root. Neither command tests a physical camera or evaluates detection/re-identification accuracy. A GPU-present result can be checked with `torch.cuda.is_available()`; this does not constitute a throughput or accuracy guarantee.

Use `SENTINEL_CAM_01_URL`, `SENTINEL_CAM_02_URL`, and `SENTINEL_CAM_03_URL` to supply stream URLs referenced by the example configuration. Do not place passwords in JSON. The bridge writes `bridge_status.json` and `events.sqlite3` into its output directory.
