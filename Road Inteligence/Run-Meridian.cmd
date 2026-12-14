@echo off
setlocal
cd /d "%~dp0"
py -3.11 -c "import cv2, numpy, PIL, torch, torchvision; from road_platform import find_ffmpeg; raise SystemExit(not find_ffmpeg())" >nul 2>&1
if errorlevel 1 (
  echo Install Python 3.11 and the project requirements first.
  echo Run: py -3.11 -m pip install -r requirements-runtime.txt
  pause
  exit /b 1
)
if "%~1"=="" (
  py -3.11 road_platform.py --open --device auto
) else (
  py -3.11 road_platform.py %*
)
if errorlevel 1 pause
