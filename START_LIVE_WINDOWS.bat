@echo off
setlocal
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
 echo Run START_WINDOWS.bat once to install dependencies first.
 pause
 exit /b 1
)
echo SENTINEL V1 LOCAL Camera Bridge. Set SENTINEL_CAM_01_URL etc. in your environment first.
echo Read README_V1_AR.md before running. Press Ctrl+C to stop.
.venv\Scripts\python.exe live_bridge.py --config configs\live_cameras.example.json
pause
endlocal
