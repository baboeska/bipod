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
    set "BACKEND_VENV=bipod-ov-env"
    goto INSTALL_OV
)

echo.
echo NVIDIA GPU detected:
for /f "delims=" %%G in ('nvidia-smi -L 2^>nul') do echo   %%G

echo.
echo Selecting:
echo   RF-DETR Large + TensorRT
echo.
set "BACKEND_VENV=bipod-rtx-env"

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

REM -------------------------------------------------
REM Generate start-bipod.bat launcher
REM -------------------------------------------------

echo.
echo Generating start-bipod.bat for %BACKEND_VENV%...

REM Back up any existing launcher with a timestamp
if exist start-bipod.bat (
    for /f %%I in ('powershell -NoProfile -Command "Get-Date -Format yyyyMMdd_HHmmss"') do set "STAMP=%%I"
    echo Backing up existing start-bipod.bat to start-bipod.bat.!STAMP!.bak
    move /y start-bipod.bat "start-bipod.bat.!STAMP!.bak" >nul
)

(
echo @echo off
echo cd /d "%%~dp0"
echo start "Bipod Live" cmd /k "call %BACKEND_VENV%\Scripts\activate ^&^& python bipod-live.py"
echo timeout /t 3 ^>nul
echo start "Bipod Server" cmd /k "call %BACKEND_VENV%\Scripts\activate ^&^& python bipod-server.py"
) > start-bipod.bat

if exist start-bipod.bat (
    echo start-bipod.bat created.
) else (
    echo WARNING: could not create start-bipod.bat. Check folder permissions.
)

echo.
echo =================================================
echo        BIPOD INSTALLATION COMPLETE
echo =================================================
echo.
echo Double-click start-bipod.bat to launch the live recorder and web server.
echo Or run it directly:  start-bipod.bat
echo.
echo You may now close this window.
echo.

pause
exit /b 0
