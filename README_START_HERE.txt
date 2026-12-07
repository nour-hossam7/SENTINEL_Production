SENTINEL VERSION 1.0
Read README_V1_AR.md first for the new room-tracking, security and future RTSP camera setup.

SENTINEL CITIC - READY TO RUN ON WINDOWS
=========================================

ONE-CLICK START
1. Extract the entire ZIP; do NOT run the .bat from inside the compressed archive.
2. Install Python 3.11 x64 (with Python launcher), if not installed.
3. Double-click START_WINDOWS.bat. Internet is required on first run to install packages and download the YOLO detector and (default) ResNet18 pretrained weights.
4. Open http://localhost:8501 if the browser does not launch automatically.
5. Choose capture1 and HallWide, PF, PC (pre-selected).
6. Select 35 seconds Start, 40 seconds Length, sample every 5th frame (defaults) and click RUN ANALYSIS.
7. Check Video Monitor to watch simultaneous 3-camera video with provisional Global IDs, and check Cross-Camera Journeys / Events / Ground Truth / Reports.

FILES ALREADY INCLUDED
- data/CITIC/capture1/HallWide.mp4  (hall)
- data/CITIC/capture1/PC.mp4        (passage)
- data/CITIC/capture1/PF.mp4        (passage)
- data/CITIC/capture1_gt.mot.txt   (ground-floor locations from the dataset's official generation method, using supplied paths.csv and timesyncs.csv)
These are original full-length, synchronized 2021 recordings in the original dataset, not synthetic rectangles.
The dataset authors license video under CC BY-NC-SA 4.0. Noncommercial/share-alike rules apply.

ADD FULL DATASET (OPTIONAL)
If you want all 5 cameras, 3 captures, BLE reference, floor-plan assets and the original release annotations, download/extract the CITIC archive separately and paste the dataset root into the Streamlit sidebar.
You can also upload other camera MP4s with the optional import control.

IMPORTANT SCOPE
This is an offline video-analysis and evidence-review application. It uses real computer-vision inference IF the YOLO models are installed and downloaded. Its cross-camera person matching remains probabilistic and not verified on the supplied footage. It is NOT a proven production security system; it lacks enterprise authentication, live RTSP/VMS/SIEM connectors and measured person Re-ID accuracy. Do not claim cross-camera match precision or military security readiness without validation and approvals.

See README_AR.md and VALIDATION.md for full details.
