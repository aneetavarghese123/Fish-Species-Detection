@echo off
title AquaticAI - Environment Setup (Windows)

echo ============================================================
echo   Fish Detection and Species Classification System
echo   Automated Environment Setup for Target Device
echo ============================================================
echo.

where py >nul 2>&1
if %ERRORLEVEL% EQU 0 (
    goto :USE_PY
)

where python >nul 2>&1
if %ERRORLEVEL% EQU 0 (
    goto :USE_PYTHON
)

echo [ERROR] Python was not found on your system!
echo Please install Python 3.10, 3.11, or 3.12 from https://www.python.org/
exit /b 1

:USE_PY
set PYTHON_CMD=py -3
goto :CREATE_VENV

:USE_PYTHON
set PYTHON_CMD=python
goto :CREATE_VENV

:CREATE_VENV
echo [1/4] Found Python executable: %PYTHON_CMD%
%PYTHON_CMD% --version

REM 2. Create Virtual Environment if not exists
if exist "venv\Scripts\python.exe" goto :VENV_EXISTS

echo [2/4] Creating virtual environment (venv)...
%PYTHON_CMD% -m venv venv
if errorlevel 1 (
    echo [ERROR] Failed to create virtual environment.
    exit /b 1
)
echo [OK] Virtual environment created.
goto :CHECK_GPU

:VENV_EXISTS
echo [2/4] Existing virtual environment found.

:CHECK_GPU
REM 3. GPU Detection and PyTorch Installation
echo.
echo [3/4] Checking for NVIDIA GPU...
where nvidia-smi >nul 2>&1
if errorlevel 1 goto :INSTALL_CPU_TORCH

echo [INFO] NVIDIA GPU detected. Installing PyTorch with CUDA 12.4 acceleration...
venv\Scripts\python.exe -m pip install --upgrade pip
venv\Scripts\pip.exe install torch torchvision --index-url https://download.pytorch.org/whl/cu124
goto :INSTALL_DEPS

:INSTALL_CPU_TORCH
echo [INFO] No NVIDIA GPU detected. Installing standard CPU PyTorch...
venv\Scripts\python.exe -m pip install --upgrade pip
venv\Scripts\pip.exe install torch torchvision

:INSTALL_DEPS
REM 4. Install Dependencies
echo.
echo [4/4] Installing project dependencies from requirements.txt...
venv\Scripts\pip.exe install -r requirements.txt
if errorlevel 1 (
    echo [ERROR] Encountered an error during dependency installation.
    exit /b 1
)

REM Create essential folders if missing
if not exist "static\uploads" mkdir "static\uploads"
if not exist "static\outputs" mkdir "static\outputs"
if not exist "input_videos" mkdir "input_videos"
if not exist "output_videos" mkdir "output_videos"

echo.
echo ============================================================
echo   SETUP COMPLETED SUCCESSFULLY
echo ============================================================
echo.
echo You can now run the web application by double-clicking:
echo   start_webapp.bat
echo.
echo Or run CLI video inference:
echo   venv\Scripts\python.exe pipeline.py --input input_videos\sn.mp4 --weights yolo11_live_fish_best.pt --track
echo.
