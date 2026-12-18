# AquaticAI: Running on Another Device Guide

This package contains everything required to run the **Fish Detection, Species Classification, and ByteTrack Multi-Object Tracking** system on any new computer (Windows, Linux, or macOS).

---

## 📦 What is Included in this Package

- 🌐 **Interactive Web Dashboard (`web_app.py`, `static/`):**
  Full-featured real-time video analytics dashboard with live webcam support, GPU telemetry, video scrubbing, species doughnut charts, unique fish census table, and export options.
- ⚡ **Core AI Detector Engine (`fish_detector.py`):**
  Production-grade YOLO detector with open-set fallback mechanism (known species vs unknown) and ByteTrack trajectory tracking.
- 🎬 **CLI Video Processing Pipeline (`pipeline.py`):**
  Full-length video inference tool with HUD overlays and JSON metadata export.
- 🎯 **Trained AI Model Weights (`.pt`):**
  - `yolo11_live_fish_best.pt` (⭐ **Recommended**): Fine-tuned model for live swimming fish (*Tilapia, Koi, Catfish, Snakehead*), 30–60+ FPS.
  - `yolo11x_bengal_best.pt`: 33-species Bengal freshwater fish model.
  - `yolov8s-world.pt`: YOLO-World open-vocabulary localizer.
  - `yolo11_live_fish_v2_backup.pt`: Baseline live fish model.
- 🧪 **Self-Contained Verification Suite (`mock_test.py`):**
  Zero-dependency synthetic underwater video test suite.
- 🛠️ **1-Click Setup & Launch Scripts:**
  - `setup_windows.bat` & `start_webapp.bat` (Windows)
  - `setup_linux_mac.sh` & `start_webapp.sh` (Linux / macOS)

---

## 💻 System Prerequisites

1. **Python:** Version **3.10**, **3.11**, or **3.12** installed on your system.
   - *Download from:* [python.org](https://www.python.org/downloads/)
   - *Important:* On Windows, make sure to check **"Add Python to PATH"** during installation.
2. **Compute (Optional):**
   - NVIDIA GPU with CUDA drivers (e.g. GTX 1660, RTX 2060/3060/4060 or higher) for real-time 30–60+ FPS inference.
   - CPU is fully supported as an automated fallback.

---

## 🚀 Quick Start (Windows)

### Step 1: Automated Environment Setup
Double-click `setup_windows.bat`.

This script will:
- Check your Python installation.
- Create a clean virtual environment (`venv/`).
- Automatically detect if an NVIDIA GPU is present and install the matching CUDA PyTorch (or CPU PyTorch).
- Install all dependencies from `requirements.txt`.

### Step 2: Launch the Web Dashboard
Double-click `start_webapp.bat`.

- The web dashboard will automatically open in your default browser at:  
  👉 **`http://127.0.0.1:8000`**
- You can connect your live webcam, upload your own videos, or test sample videos!

---

## 🐧 Quick Start (Linux / macOS)

Open your terminal in the extracted folder:

```bash
# 1. Run automated setup
bash setup_linux_mac.sh

# 2. Start the web dashboard
bash start_webapp.sh
```

Then open your browser to: **`http://127.0.0.1:8000`**

---

## 🛠️ Manual Command-Line Setup (Any OS)

If you prefer using the terminal directly:

```bash
# 1. Create virtual environment
python -m venv venv

# 2. Activate virtual environment
# On Windows PowerShell:
.\venv\Scripts\Activate.ps1
# On Windows CMD:
.\venv\Scripts\activate.bat
# On Linux / macOS:
source venv/bin/activate

# 3. Install PyTorch:
# For NVIDIA GPU (CUDA 12.4):
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
# For CPU only:
pip install torch torchvision

# 4. Install dependencies:
pip install -r requirements.txt

# 5. Launch web application:
python -m uvicorn web_app:app --host 0.0.0.0 --port 8000
```

---

## 🎬 Running via Command Line (CLI Pipeline)

Process any video file using `pipeline.py`:

```bash
# Standard inference with fine-tuned live fish model & tracking
python pipeline.py --input input_videos/sn.mp4 --output output_annotated.mp4 --weights yolo11_live_fish_best.pt --track --draw-trails

# Adjust confidence and unknown fallback threshold
python pipeline.py --input my_video.mp4 --output annotated.mp4 --conf 0.25 --unknown-thresh 0.40 --track

# Save frame-by-frame JSON metadata
python pipeline.py --input input_videos/1 T.mp4 --output test.mp4 --save-json metadata.json
```

### Batch Processing
Run inference across all videos in `input_videos/`:
```bash
python batch_live_processor.py
```

---

## 🧪 Verification & Self-Test

To verify that your installation, PyTorch, OpenCV, and YOLO weights are functioning properly:

```bash
python mock_test.py
```

This will automatically synthesize a 3-second underwater video stream, run detection tests, verify tracking, and clean up temporary files.

---

## ❓ Troubleshooting

| Issue | Solution |
|---|---|
| `'python' is not recognized` | Python is not added to system PATH. Reinstall Python and check "Add Python to PATH". |
| Web page says `Unable to connect` | Ensure `uvicorn` is running in your terminal and open `http://127.0.0.1:8000` in your browser. |
| Slow FPS on NVIDIA GPU | Verify PyTorch has CUDA enabled by running: `python -c "import torch; print(torch.cuda.is_available())"`. If it outputs `False`, reinstall PyTorch with the CUDA index-url. |
| Webcam feed is black | Ensure your operating system allows camera permissions for Python/terminal apps. |
