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
if not exist "install-bipod-rtx.bat" ( echo ERROR: install-bipod-rtx.bat not found. & pause & exit /b 1 )
if not exist "install-bipod-ov.bat" ( echo ERROR: install-bipod-ov.bat not found. & pause & exit /b 1 )
if not exist "install-bipod-vulkan.bat" ( echo ERROR: install-bipod-vulkan.bat not found. & pause & exit /b 1 )

REM -------------------------------------------------
REM Detect Hardware
REM -------------------------------------------------
echo Checking for NVIDIA GPU...
nvidia-smi -L >nul 2>&1
if not errorlevel 1 (
    echo.
    echo NVIDIA GPU detected.
    echo Selecting: RF-DETR Large + TensorRT (rtx)
    echo.
    goto INSTALL_RTX
)

REM Basic Vulkan check (requires vulkaninfo in PATH, usually from SDK)
where vulkaninfo >nul 2>&1
if not errorlevel 1 (
    vulkaninfo --summary >nul 2>&1
    if not errorlevel 1 (
        echo.
        echo Vulkan-capable GPU detected.
        echo Selecting: YOLO (NCNN) + Vulkan
        echo.
        goto INSTALL_VULKAN
    )
)

echo.
echo No NVIDIA GPU or Vulkan SDK detected.
echo Selecting: YOLO26s + OpenVINO (ov)
echo.
goto INSTALL_OV

:INSTALL_RTX
call install-bipod-rtx.bat
if errorlevel 1 ( echo. & echo RTX installation failed. & pause & exit /b 1 )
set "VENV=bipod-rtx-env"
goto SUCCESS

:INSTALL_OV
call install-bipod-ov.bat
if errorlevel 1 ( echo. & echo OpenVINO installation failed. & pause & exit /b 1 )
set "VENV=bipod-ov-env"
goto SUCCESS

:INSTALL_VULKAN
call install-bipod-vulkan.bat
if errorlevel 1 ( echo. & echo Vulkan installation failed. & pause & exit /b 1 )
set "VENV=bipod-vulkan-env"
goto SUCCESS

:SUCCESS
echo.
echo =================================================
echo        BIPOD INSTALLATION COMPLETE
echo =================================================
echo.
echo Generating start-bipod.bat for %VENV%...

REM -------------------------------------------------
REM Generate Universal Launcher
REM -------------------------------------------------
(
echo @echo off
echo cd /d "%%~dp0"
echo start "Bipod Live" cmd /k "call %VENV%\Scripts\activate ^&^& python bipod-live.py"
echo timeout /t 3 ^>nul
echo start "Bipod Server" cmd /k "call %VENV%\Scripts\activate ^&^& python bipod-server.py"
) > start-bipod.bat

echo start-bipod.bat created.
echo You may now close this window, or run start-bipod.bat to launch.
echo.
pause
exit /b 0
