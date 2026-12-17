@echo off
setlocal EnableExtensions

title Bipod Auto Installer
cd /d "%~dp0"

echo.
echo =================================================
echo           BIPOD AUTO INSTALLER
echo =================================================
echo.

REM -------------------------------------------------
REM Verify installer and launcher files exist
REM -------------------------------------------------
for %%F in ("install-bipod-rtx.bat" "install-bipod-ov.bat" "install-bipod-vulkan.bat" "bipod.bat") do (
    if not exist "%%~F" (
        echo ERROR: %%~F not found in "%~dp0".
        pause
        exit /b 1
    )
)

REM -------------------------------------------------
REM Parse optional CLI flags: rtx | ov | vulkan | --no-launch
REM -------------------------------------------------
set "CHOICE="
set "NO_LAUNCH=0"

:PARSE_ARGS
if "%~1"=="" goto ARGS_DONE
if /i "%~1"=="rtx"         set "CHOICE=rtx"
if /i "%~1"=="ov"          set "CHOICE=ov"
if /i "%~1"=="openvino"    set "CHOICE=ov"
if /i "%~1"=="vulkan"      set "CHOICE=vulkan"
if /i "%~1"=="ncnn"        set "CHOICE=vulkan"
if /i "%~1"=="--no-launch" set "NO_LAUNCH=1"
shift
goto PARSE_ARGS

:ARGS_DONE
if defined CHOICE goto DISPATCH

REM -------------------------------------------------
REM Auto-detect GPU and offer Vulkan override
REM -------------------------------------------------
echo Checking for NVIDIA GPU...
nvidia-smi -L >nul 2>&1
if not errorlevel 1 (
    echo.
    echo NVIDIA GPU detected:
    for /f "delims=" %%G in ('nvidia-smi -L 2^>nul') do echo   %%G
    set "DEFAULT_CHOICE=1"
) else (
    echo.
    echo No NVIDIA GPU detected. Defaulting to OpenVINO.
    set "DEFAULT_CHOICE=2"
)

echo.
echo Select backend to install:
echo   [1] RTX    - RF-DETR Large + TensorRT  (install-bipod-rtx.bat    -^> bipod-rtx-env)
echo   [2] OV     - YOLO26s + OpenVINO        (install-bipod-ov.bat     -^> bipod-ov-env)
echo   [3] Vulkan - YOLO26s + NCNN            (install-bipod-vulkan.bat -^> bipod-vulkan-env)
echo.

choice /c 123 /n /t 10 /d %DEFAULT_CHOICE% /m "Choose [1-3] (auto-selecting %DEFAULT_CHOICE% in 10s): "
if errorlevel 3 (
    set "CHOICE=vulkan"
) else if errorlevel 2 (
    set "CHOICE=ov"
) else (
    set "CHOICE=rtx"
)

:DISPATCH
if /i "%CHOICE%"=="rtx" (
    set "INSTALLER=install-bipod-rtx.bat"
    set "BACKEND_VENV=bipod-rtx-env"
    set "LABEL=RF-DETR Large + TensorRT"
) else if /i "%CHOICE%"=="ov" (
    set "INSTALLER=install-bipod-ov.bat"
    set "BACKEND_VENV=bipod-ov-env"
    set "LABEL=YOLO26s + OpenVINO"
) else if /i "%CHOICE%"=="vulkan" (
    set "INSTALLER=install-bipod-vulkan.bat"
    set "BACKEND_VENV=bipod-vulkan-env"
    set "LABEL=YOLO26s + NCNN (Vulkan)"
) else (
    echo ERROR: Unknown backend "%CHOICE%".
    pause
    exit /b 1
)

echo.
echo Selected: %LABEL%
echo Launching %INSTALLER%...
echo.

call "%INSTALLER%"
if errorlevel 1 (
    echo.
    echo ERROR: %LABEL% installation failed.
    pause
    exit /b 1
)

REM -------------------------------------------------
REM Ensure tzdata is installed for Pacific/Auckland on Windows
REM -------------------------------------------------
if exist "%BACKEND_VENV%\Scripts\python.exe" (
    echo.
    echo Ensuring tzdata is installed in %BACKEND_VENV%...
    "%BACKEND_VENV%\Scripts\python.exe" -m pip install --quiet tzdata
)

echo.
echo =================================================
echo        BIPOD INSTALLATION COMPLETE
echo =================================================
echo.
echo Installed venv : %BACKEND_VENV%
echo Launcher       : bipod.bat
echo.

if "%NO_LAUNCH%"=="1" (
    echo Skipping auto-launch (--no-launch set). Run bipod.bat when ready.
    exit /b 0
)

echo Starting bipod.bat...
echo.
call "%~dp0bipod.bat"
exit /b %errorlevel%
