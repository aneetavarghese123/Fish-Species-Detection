#!/usr/bin/env bash
# AquaticAI - Start Web Application for Linux / macOS
set -e

if [ ! -f "venv/bin/python" ]; then
    echo "[WARN] Virtual environment not found! Run bash setup_linux_mac.sh first."
    exit 1
fi

mkdir -p static/uploads static/outputs

echo "Starting AquaticAI Web Dashboard at http://127.0.0.1:8000 ..."
echo "Press CTRL+C to terminate."
./venv/bin/python -m uvicorn web_app:app --host 0.0.0.0 --port 8000
