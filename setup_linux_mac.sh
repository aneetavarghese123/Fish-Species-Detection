#!/usr/bin/env bash
# AquaticAI - Environment Setup for Linux & macOS
set -e

echo "============================================================"
echo "  Fish Detection & Species Classification System"
echo "  Automated Environment Setup for Linux / macOS"
echo "============================================================"
echo ""

# 1. Check Python
PYTHON_BIN=""
if command -v python3 &>/dev/null; then
    PYTHON_BIN="python3"
elif command -v python &>/dev/null; then
    PYTHON_BIN="python"
else
    echo "[ERROR] Python 3 not found. Please install Python 3.10, 3.11, or 3.12."
    exit 1
fi

echo "[1/4] Found Python: $($PYTHON_BIN --version)"

# 2. Virtual Environment
if [ ! -f "venv/bin/python" ]; then
    echo "[2/4] Creating virtual environment (venv)..."
    $PYTHON_BIN -m venv venv
    echo "[OK] Virtual environment created."
else
    echo "[2/4] Existing virtual environment found."
fi

# 3. GPU / PyTorch Installation
echo ""
echo "[3/4] Installing PyTorch..."
./venv/bin/pip install --upgrade pip

if command -v nvidia-smi &>/dev/null; then
    echo "[INFO] NVIDIA GPU detected! Installing PyTorch with CUDA..."
    ./venv/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
else
    echo "[INFO] No NVIDIA GPU detected. Installing standard CPU PyTorch..."
    ./venv/bin/pip install torch torchvision
fi

# 4. Dependencies
echo ""
echo "[4/4] Installing dependencies from requirements.txt..."
./venv/bin/pip install -r requirements.txt

mkdir -p static/uploads static/outputs input_videos output_videos

echo ""
echo "============================================================"
echo "  SETUP COMPLETED SUCCESSFULLY!"
echo "============================================================"
echo "Run the web dashboard: bash start_webapp.sh"
echo "Or CLI pipeline: ./venv/bin/python pipeline.py --input input_videos/sn.mp4 --weights yolo11_live_fish_best.pt --track"
