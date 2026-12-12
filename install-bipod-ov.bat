@echo off
setlocal
title Bipod OpenVINO Installer

echo =================================================
echo STARTING BIPOD YOLO OPENVINO INSTALLATION
echo =================================================

py -3.12 --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python 3.12 is required.
    pause
    exit /b 1
)

echo Creating venv...
py -3.12 -m venv bipod-ov-env
call bipod-ov-env\Scripts\activate.bat

echo Upgrading pip...
python -m pip install --upgrade pip

echo Installing dependencies...
pip install ultralytics openvino opencv-python tqdm supervision av trackers mutagen pyyaml psutil

echo Exporting YOLO26s to OpenVINO...
python -c "from ultralytics import YOLO; YOLO('yolo26s.pt').export(format='openvino', imgsz=640, nms=False)" || exit /b 1

echo.
echo OpenVINO INSTALL COMPLETE
exit /b 0
