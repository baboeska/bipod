@echo off
setlocal
title Bipod RTX Installer

echo =================================================
echo STARTING BIPOD RF-DETR RTX INSTALLATION
echo =================================================

REM -------------------------------------------------
REM Verify Python 3.12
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
REM Create venv
REM -------------------------------------------------
echo.
echo STEP 1: Creating Virtual Environment...
py -3.12 -m venv bipod-rtx-env
call bipod-rtx-env\Scripts\activate.bat
python -m pip install --upgrade pip

REM -------------------------------------------------
REM Install RF-DETR dependencies (including mutagen)
REM -------------------------------------------------
echo.
echo STEP 2: Installing dependencies...
pip install tqdm opencv-python supervision av trackers mutagen pyyaml psutil

REM -------------------------------------------------
REM Install TensorRT packages
REM -------------------------------------------------
echo.
echo STEP 3: Installing TensorRT support...
pip install "inference-models[trt10]"
pip install "rfdetr[tensorrt]==1.12.0"

REM Match known-good Linux environment (from your original script)
pip install --force-reinstall transformers==5.15.1
pip install --force-reinstall pyDeprecate==0.14.0

REM -------------------------------------------------
REM Force exact PyTorch versions
REM -------------------------------------------------
echo.
echo STEP 4: Installing pinned Torch versions...
pip uninstall -y torch torchvision
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121

REM -------------------------------------------------
REM Verification
REM -------------------------------------------------
echo.
echo STEP 5: Verification
python -c "import torch; print('Torch:',torch.__version__)" || exit /b 1
python -c "import transformers; print('Transformers:',transformers.__version__)" || exit /b 1
python -c "import rfdetr; print('RF-DETR OK')" || exit /b 1
python -c "import torch; print('CUDA:',torch.cuda.is_available())" || exit /b 1

REM -------------------------------------------------
REM Export model
REM -------------------------------------------------
echo.
echo STEP 6: Exporting RF-DETR TensorRT engine
python -c "from rfdetr import RFDETRLarge; m=RFDETRLarge(); print(m.export(format='trt', output_dir='rfdetr_trt_model'))" || exit /b 1

echo.
echo RTX INSTALL COMPLETE
exit /b 0
