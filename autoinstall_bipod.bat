@echo off
setlocal

title Bipod Auto Installer

echo.
echo =================================================
echo           BIPOD AUTO INSTALLER
echo =================================================
echo.

REM -------------------------------------------------
REM Verify installer files exist
REM -------------------------------------------------

if not exist "install-bipod-rtx.bat" (
    echo ERROR: install-bipod-rtx.bat not found.
    pause
    exit /b 1
)

if not exist "install-bipod-ov.bat" (
    echo ERROR: install-bipod-ov.bat not found.
    pause
    exit /b 1
)

REM -------------------------------------------------
REM Detect NVIDIA GPU
REM -------------------------------------------------

echo Checking for NVIDIA GPU...

nvidia-smi -L >nul 2>&1

if errorlevel 1 (
    echo.
    echo No NVIDIA GPU detected.
    echo.
    echo Selecting:
    echo   OpenVINO + YOLO26s
    echo.
    goto INSTALL_OV
)

echo.
echo NVIDIA GPU detected:
for /f "delims=" %%G in ('nvidia-smi -L 2^>nul') do echo   %%G

echo.
echo Selecting:
echo   RF-DETR Large + TensorRT
echo.

goto INSTALL_RTX

:INSTALL_RTX

echo Launching install-bipod-rtx.bat...
echo.

call install-bipod-rtx.bat

if errorlevel 1 (
    echo.
    echo RTX installation failed.
    pause
    exit /b 1
)

goto SUCCESS

:INSTALL_OV

echo Launching install-bipod-ov.bat...
echo.

call install-bipod-ov.bat

if errorlevel 1 (
    echo.
    echo OpenVINO installation failed.
    pause
    exit /b 1
)

goto SUCCESS

:SUCCESS

echo.
echo =================================================
echo        BIPOD INSTALLATION COMPLETE
echo =================================================
echo.
echo You may now close this window.
echo.

pause
exit /b 0