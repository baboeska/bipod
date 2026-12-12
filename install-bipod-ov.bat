@echo off
title Bipod Installer

python --version >nul 2>&1
if errorlevel 1 (
    echo Python is not installed or not in PATH.
    echo Please install Python and try again.
    pause
    exit /b 1
)

python -m venv bipod-ov-env
call bipod-ov-env\Scripts\activate.bat

python -m pip install --upgrade pip
pip install numpy pillow tqdm opencv-python supervision av trackers mutagen pyyaml psutil flask

python -c "from ultralytics import YOLO; YOLO('yolo26s.pt').export(format='openvino', imgsz=640, nms=False)"

echo Done!
pause
