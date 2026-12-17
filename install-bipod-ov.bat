@echo off
setlocal
title Bipod OpenVINO Installer

echo =================================================
echo STARTING BIPOD YOLO OPENVINO INSTALLATION
echo =================================================

REM -------------------------------------------------
REM Verify Python 3.12 via the Windows launcher
REM -------------------------------------------------
py -3.12 --version >nul 2>&1
if errorlevel 1 (
    echo.
    echo ERROR: Python 3.12 is required.
    echo Download: https://www.python.org/downloads/release/python-3120/
    pause
    exit /b 1
)

REM -------------------------------------------------
REM Create venv (recreate clean if it exists)
REM -------------------------------------------------
echo.
echo STEP 1: Creating virtual environment...
if exist "bipod-ov-env" (
    echo Existing bipod-ov-env found - removing for a clean install.
    rmdir /s /q bipod-ov-env
)
py -3.12 -m venv bipod-ov-env
if errorlevel 1 (
    echo ERROR: venv creation failed.
    pause
    exit /b 1
)
call bipod-ov-env\Scripts\activate.bat

REM -------------------------------------------------
REM Upgrade pip and install dependencies
REM -------------------------------------------------
echo.
echo STEP 2: Installing dependencies...
python -m pip install --upgrade pip
if errorlevel 1 ( echo ERROR: pip upgrade failed. & pause & exit /b 1 )

pip install opencv-python ultralytics openvino "supervision<0.26" av trackers mutagen pyyaml psutil flask numpy pillow tqdm
if errorlevel 1 ( echo ERROR: dependency install failed. & pause & exit /b 1 )

REM -------------------------------------------------
REM Verification - fail loudly if any import is missing
REM -------------------------------------------------
echo.
echo STEP 3: Verifying imports...
python -c "import openvino, ultralytics, cv2, PIL, supervision, av, trackers, yaml, psutil, mutagen, flask; print('OpenVINO:', openvino.__version__, 'Ultralytics:', ultralytics.__version__)"
if errorlevel 1 ( echo ERROR: import verification failed. & pause & exit /b 1 )

REM -------------------------------------------------
REM Export model
REM -------------------------------------------------
echo.
echo STEP 4: Exporting YOLO26s to OpenVINO...
python -c "from ultralytics import YOLO; YOLO('yolo26s.pt').export(format='openvino', imgsz=640, nms=False)"
if errorlevel 1 ( echo ERROR: model export failed. & pause & exit /b 1 )

echo.
echo =================================================
echo OPENVINO INSTALL COMPLETE
echo =================================================
echo.
echo Activate with: call bipod-ov-env\Scripts\activate.bat
echo Run limage   : python bipod-image.py
echo Run video : python bipod-video.py
echo Run live   : python bipod-live.py
echo Run server : python bipod-server.py
echo.
pause
exit /b 0
