@echo off
title AquaticAI - Live Fish Detection Web Dashboard
echo ============================================================
echo   AquaticAI: Fish Detection & Multi-Object Tracking
echo   Launching FastAPI Web Dashboard...
echo ============================================================
echo.

if not exist "venv\Scripts\python.exe" (
    echo [WARN] Virtual environment not found!
    echo Please run setup_windows.bat first to set up the environment.
    echo.
    pause
    exit /b 1
)

:: Ensure static/uploads and static/outputs directories exist
if not exist "static\uploads" mkdir "static\uploads"
if not exist "static\outputs" mkdir "static\outputs"

echo [1/2] Opening browser at http://127.0.0.1:8000 ...
start "" http://127.0.0.1:8000

echo [2/2] Starting server at http://127.0.0.1:8000 ...
echo Press CTRL+C to stop the server at any time.
echo.

.\venv\Scripts\python.exe -m uvicorn web_app:app --host 0.0.0.0 --port 8000

pause
