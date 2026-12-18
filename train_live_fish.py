"""
train_live_fish.py
==================
Fine-tunes a specialized YOLO model on the live fish dataset (Tilapia, Koi,
Catfish, Snakehead) using PyTorch CUDA acceleration on NVIDIA RTX 2060 GPU.
"""

from __future__ import annotations

import json
import os
import shutil
import time
from ultralytics import YOLO


def train_model(
    data_yaml: str = "dataset/data.yaml",
    base_model: str = "yolo11s.pt",
    epochs: int = 20,
    batch_size: int = 16,
    imgsz: int = 640,
    device: str = "0",
    project_name: str = "runs/detect",
    run_name: str = "live_fish",
    output_weights_name: str = "yolo11_live_fish_best.pt",
) -> None:
    print("=" * 70)
    print("STARTING MOVE 2: LIVE FISH MODEL FINE-TUNING")
    print("=" * 70)
    print(f"Base Model    : {base_model}")
    print(f"Data YAML     : {os.path.abspath(data_yaml)}")
    print(f"Epochs        : {epochs}")
    print(f"Batch Size    : {batch_size}")
    print(f"Image Size    : {imgsz}")
    print(f"Device        : CUDA:{device}")
    print("=" * 70)

    t0 = time.time()
    model = YOLO(base_model)

    # Train
    results = model.train(
        data=data_yaml,
        epochs=epochs,
        batch=batch_size,
        imgsz=imgsz,
        device=device,
        project=project_name,
        name=run_name,
        exist_ok=True,
        workers=2,
        optimizer="AdamW",
        lr0=0.001,
        lrf=0.01,
        cos_lr=True,
        plots=True,
        save=True,
        verbose=True,
    )

    t_train = time.time() - t0
    print(f"\n[Training Complete] Elapsed time: {t_train / 60.0:.2f} minutes")

    # Evaluate validation metrics
    print("\nRunning validation evaluation...")
    metrics = model.val()

    # Locate best weights
    best_weights_path = os.path.join(project_name, run_name, "weights", "best.pt")
    if os.path.isfile(best_weights_path):
        shutil.copy2(best_weights_path, output_weights_name)
        print(f"\n[BEST WEIGHTS SAVED] -> {os.path.abspath(output_weights_name)}")
    else:
        print(f"[WARN] Could not find {best_weights_path}")

    # Compile metric summary
    map50 = float(metrics.box.map50)
    map50_95 = float(metrics.box.map)
    precision = float(metrics.box.mp)
    recall = float(metrics.box.mr)

    summary = {
        "base_model": base_model,
        "epochs": epochs,
        "training_time_minutes": round(t_train / 60.0, 2),
        "mAP_50": round(map50, 4),
        "mAP_50_95": round(map50_95, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "class_names": model.names,
    }

    metrics_json_path = os.path.join(project_name, run_name, "training_metrics.json")
    with open(metrics_json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 70)
    print("VALIDATION BENCHMARK SUMMARY")
    print("=" * 70)
    print(f"mAP @ 0.50     : {map50 * 100:.1f}%")
    print(f"mAP @ 0.50:0.95: {map50_95 * 100:.1f}%")
    print(f"Precision      : {precision * 100:.1f}%")
    print(f"Recall         : {recall * 100:.1f}%")
    print(f"Metrics JSON   : {metrics_json_path}")
    print("=" * 70)


if __name__ == "__main__":
    train_model()
