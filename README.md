# Fish Detection & Species Classification Video Inference Pipeline

A complete, production-ready computer vision pipeline built with **PyTorch**, **Ultralytics YOLO** (supporting both `.pt` and `.onnx` formats), and **OpenCV** to detect fish and classify their species from video streams.

The pipeline implements an **Open-Set Fallback Mechanism**: if an entity is detected but falls outside the recognized class catalog or has a confidence score below a reliable threshold, it is strictly classified as **"Unknown"** with distinct visual highlighting.

---

## 📋 Features

- **Multi-Format Inference Engine:** Native support for YOLO `.pt` checkpoints and exported `.onnx` models.
- **Automated Device Acceleration:** Automatically detects and utilizes NVIDIA CUDA GPU (e.g. RTX 2060) or falls back to CPU.
- **Open-Set Fallback Classification:**
  - Configurable `--unknown-thresh` (default: `0.50`).
  - Supports custom species dictionaries or automatically derives all 33 species from the trained model (`yolo11x_bengal_best.pt`).
  - Out-of-vocabulary or low-confidence detections are tagged as `"Unknown"`.
- **Modern Visual Annotations:**
  - **Known Species:** Vibrant emerald/cyan bounding boxes with corner bracket accents.
  - **Unknown Fish:** High-visibility alert orange-red bounding boxes.
  - **Background Badges:** Padded text pills with high-contrast font: `[Species Name] [Confidence %]`.
  - **Top-Left HUD:** Translucent glassmorphism statistics card showing live FPS, device, and real-time fish counts (Known vs Unknown).
- **Stream Ingestion & Export:**
  - Matches source video resolution, aspect ratio, and frame rate.
  - Progress bar powered by `tqdm` with real-time FPS and detection counter.
  - Robust VideoWriter codec negotiation (`mp4v` $\to$ `avc1` $\to$ `XVID`).
- **Metadata Export:** Optional `--save-json` flag for frame-by-frame detection metadata and bounding boxes.
- **Zero-Dependency Verification Suite:** `mock_test.py` generates synthetic underwater video footage and validates the pipeline end-to-end.

---

## 🐟 Bengal Fish Species Catalog (33 Classes)

The pre-trained model `yolo11x_bengal_best.pt` classifies 33 distinct Bengal fish species:

| ID | Species | ID | Species | ID | Species |
|---|---|---|---|---|---|
| `0` | **Batashi** | `11` | **Mola** | `22` | **Telapia** |
| `1` | **Bele** | `12` | **Mrigel** | `23` | **Tengra** |
| `2` | **Chanda** | `13` | **Pabda** | `24` | **Veda** |
| `3` | **Chapila** | `14` | **Pangas** | `25` | **Vetki** |
| `4` | **Chela** | `15` | **Puti** | `26` | **ayer** |
| `5` | **Foli** | `16` | **Rui** | `27` | **boyal** |
| `6` | **Ilish** | `17` | **Rupchada** | `28` | **chitol** |
| `7` | **Kajuli** | `18` | **Shol** | `29` | **kalbaus** |
| `8` | **Kayakanta** | `19` | **Sorputi** | `30` | **katol** |
| `9` | **Koi** | `20` | **Taki** | `31` | **kholshe** |
| `10` | **Magur** | `21` | **Tarabaim** | `32` | **shing** |

---

## 🚀 Installation & Environment Setup

### 1. Prerequisites
- Python 3.10, 3.11, or 3.12
- Optional: NVIDIA GPU with CUDA driver (recommended for real-time speed)

### 2. Setup Virtual Environment
```powershell
# Create virtual environment
py -3.12 -m venv venv

# Activate on Windows
.\venv\Scripts\Activate.ps1
```

### 3. Install Dependencies
```powershell
# Install PyTorch with CUDA 12.4
.\venv\Scripts\pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

# Install pipeline dependencies
.\venv\Scripts\pip install -r requirements.txt
```

---

## 💻 CLI Usage Guide

### Basic Command
```powershell
.\venv\Scripts\python.exe pipeline.py --input input_video.mp4 --output output_annotated.mp4
```

### Full Options & Tuning
```powershell
.\venv\Scripts\python.exe pipeline.py \
    --input "sample_stream.mp4" \
    --output "results/annotated.mp4" \
    --weights "yolo11x_bengal_best.pt" \
    --conf 0.40 \
    --unknown-thresh 0.50 \
    --device auto \
    --line-thickness 2 \
    --save-json "results/detections.json"
```

### CLI Arguments Reference

| Argument | Type | Default | Description |
|---|---|---|---|
| `--input`, `-i` | `str` | *Required* | Path to input video file. |
| `--output`, `-o` | `str` | `output.mp4` | Destination path for annotated output video. |
| `--weights`, `-w` | `str` | `yolo11x_bengal_best.pt` | Path to YOLO model (`.pt` or `.onnx`). |
| `--model-type` | `str` | `auto` | `auto`, `custom` (Bengal model), or `world` (YOLO-World). |
| `--world-classes` | `str` | `fish,koi fish,snakehead fish,catfish,tilapia` | Target classes for YOLO-World open vocabulary. |
| `--conf`, `-c` | `float` | `0.40` | YOLO proposal confidence threshold. |
| `--unknown-thresh`, `-u`| `float` | `0.50` | Threshold below which detection is labeled `"Unknown"`. |
| `--track` | `flag` | `False` | Enable ByteTrack persistent multi-object tracking & unique inventory. |
| `--draw-trails` | `flag` | `True` | Render glowing swimming motion trajectories behind tracked fish. |
| `--device`, `-d` | `str` | `auto` | Inference device (`auto`, `cuda`, `cpu`). |
| `--show` | `flag` | `False` | Enable live interactive preview window (`q` or `ESC` to quit). |
| `--no-hud` | `flag` | `False` | Disables the top-left HUD statistics overlay. |
| `--line-thickness` | `int` | `2` | Bounding box line thickness. |
| `--save-json` | `str` | `None` | Path to export frame-by-frame detection metadata JSON. |

---

## 🌐 Option 1: Interactive Web UI Dashboard (AquaticAI Vision)

A full-stack, real-time analytics web dashboard built with **FastAPI** backend and **Vanilla Glassmorphism UI** (HTML5, CSS3, JS):

- **Live URL:** Open **[http://127.0.0.1:8000](http://127.0.0.1:8000)** in your browser!
- **Features:**
  - Real-time GPU Hardware Telemetry pill (device name, VRAM usage).
  - Quick-preset chips for testing videos (`sn.mp4`, `Video Project.mp4`, `1 T.mp4`, `2 C - Trim.mp4`, etc.).
  - Drag-and-drop video upload for any `.mp4`, `.mov`, `.avi` file.
  - Interactive sliders for Confidence and Unknown/Fallback Thresholds.
  - Toggles for ByteTrack Persistent Tracking and Swimming Motion Trails.
  - Video player with byte-range HTTP 206 streaming for smooth scrubbing.
  - Real-time KPI cards: Inference Speed (FPS), Unique Fish Count, Dominant Species, Total BBoxes.
  - Dynamic SVG Doughnut Chart for species distribution.
  - Unique Tracked Fish Manifest Table listing each fish's ID, species, peak confidence, and duration.
  - Export buttons for Annotated MP4, Telemetry JSON, and Summary CSV.

### Launch Web Server:
```powershell
.\venv\Scripts\uvicorn.exe web_app:app --host 127.0.0.1 --port 8000 --reload
```

---

## 🎯 Option 3: ByteTrack Persistent Tracking & Unique Inventory Counter

Multi-Object Tracking (MOT) using Ultralytics ByteTrack integration (`tracker="bytetrack.yaml"`):

- **Unique Fish Census:** Eliminates double-counting fish across video frames.
- **Tapered Motion Trails:** Renders glowing swimming trajectories behind each fish.
- **Temporal Species Majority Voting:** Eliminates single-frame classification flicker.
- **Detailed JSON Manifest:** Exports unique fish identities, first/last frame seen, and peak confidence.

### Run with Tracking & Trajectories:
```powershell
.\venv\Scripts\python.exe pipeline.py `
    --input "input_videos/sn.mp4" `
    --output "output_videos/sn_tracked.mp4" `
    --weights "yolo11_live_fish_best.pt" `
    --conf 0.25 `
    --unknown-thresh 0.40 `
    --track `
    --draw-trails `
    --save-json "output_videos/sn_tracking_report.json"
```

---

### Running with Fine-Tuned Live Fish Model (Move 2 - 95% Accuracy, 30–60+ FPS)
Direct single-stage inference specialized on live swimming fish (`Tilapia`, `Koi`, `Catfish`, `Snakehead`):
```powershell
.\venv\Scripts\python.exe pipeline.py \
    --input "input_videos\sn.mp4" \
    --output "output_videos\sn_live.mp4" \
    --weights "yolo11_live_fish_best.pt" \
    --conf 0.25 \
    --unknown-thresh 0.40
```

### Running with Hybrid Cascade Mode (Move 1)
Combines YOLO-World (Stage 1 high-recall localizer) with your custom Bengal model (Stage 2 fine-grained species classifier):
```powershell
.\venv\Scripts\python.exe pipeline.py \
    --input "input_videos\1 T.mp4" \
    --output "output_videos\annotated_hybrid.mp4" \
    --model-type hybrid \
    --conf 0.20 \
    --unknown-thresh 0.35
```

### Automated Batch Processing
- **Run Move 2 across all 9 videos (Native Fine-Tuned Model):**
  ```powershell
  .\venv\Scripts\python.exe batch_live_processor.py
  ```
- **Run Move 1 across all 9 videos (Hybrid Cascade Pipeline):**
  ```powershell
  .\venv\Scripts\python.exe batch_hybrid_processor.py
  ```

---

## 🧪 Verification & Testing

Run the self-contained verification suite:
```powershell
.\venv\Scripts\python.exe mock_test.py
```

This will automatically:
1. Synthesize a 3-second (90 frames) 640x480 underwater video stream with swimming fish silhouettes and rising bubble physics.
2. Execute unit tests verifying all open-set decision boundaries (in-distribution, low-confidence fallback, out-of-dictionary fallback, and custom class filtering).
3. Execute the full pipeline end-to-end and assert exported video and JSON metadata integrity.

To keep the generated mock test video and metadata files:
```powershell
.\venv\Scripts\python.exe mock_test.py --keep-artifacts
```

---

## 📊 Model Accuracy & Evaluation Graphs

The project provides automated scripts to extract empirical training telemetry directly from model checkpoints and generate publication-quality figures:

- **Run Accuracy Graph Generator:**
  ```powershell
  .\venv\Scripts\python.exe generate_accuracy_graph.py
  ```

### Generated Artifacts:
1. **`accuracy_graph.png`**: Dual-panel graph displaying Detection Accuracy ($mAP@50$ & $mAP@50\text{--}95$) and Classification Performance (Precision, Recall, F1-Score) across all 25 training epochs.
2. **`training_accuracy_dashboard.png`**: Comprehensive 4-quadrant academic dashboard ($mAP$ convergence, Precision/Recall/F1 curves, multi-task Box & Class loss, and per-species $AP@50$ breakdown).
3. **`training_accuracy_metrics.json`**: Structured machine-readable telemetry JSON.

### Benchmark Highlights:
- **Peak $mAP@50$**: **82.8%** (Epoch 12, finished at 82.1% at Epoch 25)
- **Net Accuracy Gain**: **+22.1%** (rose from 60.7% to 82.8%)
- **Peak F1-Score**: **78.9%** (Epoch 11)
- **Strict $mAP@50\text{--}95$**: **68.4%**
- **Per-Species $AP@50$**:
  - Catfish: **77.8%**
  - Koi: **66.3%**
  - Tilapia: **66.1%**
  - Snakehead: **61.7%**

---

## 📁 Project Architecture

```
fish_species_detection/
├── yolo11_live_fish_best.pt        # Fine-tuned primary YOLO11 weights (25 epochs)
├── yolo11_live_fish_v2_backup.pt   # Continual fine-tuning backup weights (20 epochs)
├── accuracy_graph.png              # Dual-panel training & validation accuracy curve
├── training_accuracy_dashboard.png # 4-panel comprehensive academic evaluation dashboard
├── pr_curve.png                    # Empirical Precision-Recall curve
├── generate_accuracy_graph.py      # Accuracy graphs generation script
├── presentation.html               # Interactive MSc AI Mini Project slide deck
├── web_app.py                      # FastAPI real-time tracking web dashboard
├── fish_detector.py                # Modular FishDetector class & open-set logic
├── pipeline.py                     # Main video processing pipeline with CLI
├── mock_test.py                    # Automated verification & synthetic video suite
├── requirements.txt                # Pinned dependency requirements
└── README.md                       # Complete documentation
```
