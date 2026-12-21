@echo off
setlocal
cd /d "%~dp0"
title SENTINEL CITIC - Start Streamlit
where py >nul 2>nul
if errorlevel 1 (
  echo Python Launcher was not found. Install Python 3.11 for Windows, including the py launcher.
  pause
  exit /b 1
)
if not exist .venv\Scripts\python.exe (
  echo [1/3] Creating Python 3.12 environment...
  py -3.12 -m venv .venv
  if errorlevel 1 (
    echo Python 3.12 not found; trying Python 3.11...
    py -3.11 -m venv .venv
  )
  if errorlevel 1 (
    echo Failed. Install Python 3.12 or 3.11 x64 from python.org and retry.
    pause
    exit /b 1
  )
)
call .venv\Scripts\activate.bat
python -c "import streamlit, ultralytics, lap, yaml, cv2, plotly, imageio_ffmpeg" >nul 2>nul
if errorlevel 1 (
  echo [2/3] Installing project packages. First launch requires Internet.
  python -m pip install --upgrade pip
  python -m pip install -r requirements.txt
  if errorlevel 1 (
    echo Dependency install failed. Check internet, antivirus, and Python 3.11 environment.
    pause
    exit /b 1
  )
)
echo [3/3] Starting Streamlit. The three videos are bundled in data\CITIC\capture1.
echo Your browser should open at http://localhost:8501
python -m streamlit run app.py
if errorlevel 1 (
  echo Streamlit closed with an error. Check the output above.
  pause
)
endlocal
