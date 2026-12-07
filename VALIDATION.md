# Validation record — CITIC ready edition (31 Oct 2026)

## Uploaded real recordings bundled
- `capture1/HallWide.mp4`: 4,318 frames, 25 FPS, 1280×720, 172.72 seconds.
- `capture1/PC.mp4`: 4,319 frames, 25 FPS, 1920×1080, 172.76 seconds.
- `capture1/PF.mp4`: 4,318 frames, 25 FPS, 1920×1080, 172.72 seconds.
- The 3 files were directly copied from the user's uploaded CITIC footage, without synthesizing the content.
- Reference `capture1_gt.mot.txt` was regenerated using the supplied official `generate_gt.py` classes with `paths.csv` and `timesyncs.csv`: 7,001 reference floor-position records; see source citation. Image box columns are `-1`.

## Automated validation
- `pytest` unit tests pass (see local test run). 
- Real-file I/O smoke test was run on all 3 uploaded camera recordings, for a 2-second window at 35 seconds with a mock detection adapter. Real MP4 decode, local track outputs, global-ID labeling, H.264 global MP4s, and synchronized 3-view montage were confirmed readable.
- Important: that smoke test validates video processing and output, NOT detection accuracy or cross-camera identity matching. The synthetic detector used only in the test never becomes an app default.

## Not exercised in this offline environment
- `ultralytics`, `streamlit`, weights and compatible `onnxruntime` are not installed in this container; network access prevents installation. We did **not** run the actual YOLO inference or test the Streamlit browser UI here. First model use on Windows may download weights.
- Person tracking, candidate link precision, IDF1 and event precision on real annotated datasets are **not** established. CITIC floor-position GT cannot directly grade camera person bounding-box IDs.
- No live RTSP/VMS/SOC integrations, account roles or audited retention policies are present.

## Source attribution
GTEC-UDC CITIC-MTMC dataset: <https://zenodo.org/records/17512043>. Video dataset license CC BY-NC-SA 4.0; software source license separately specified by its authors. Camera/Ground-Truth explanations: <https://github.com/GTEC-UDC/citic-mtmc-dataset>.
