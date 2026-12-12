@echo off
setlocal
title Bipod Vulkan (NCNN) Installer

echo =================================================
echo STARTING BIPOD YOLO VULKAN (NCNN) INSTALLATION
echo =================================================

py -3.12 --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python 3.12 is required.
    pause
    exit /b 1
)

echo Creating venv...
py -3.12 -m venv bipod-vulkan-env
call bipod-vulkan-env\Scripts\activate.bat

echo Upgrading pip...
python -m pip install --upgrade pip

echo Installing dependencies...
pip install ultralytics openvino opencv-python tqdm supervision av trackers mutagen pyyaml psutil flask

echo Exporting YOLO26s to NCNN format...
python -c "from ultralytics import YOLO; YOLO('yolo26s.pt').export(format='ncnn')" || exit /b 1

echo.
echo Vulkan (NCNN) INSTALL COMPLETE
exit /b 0
