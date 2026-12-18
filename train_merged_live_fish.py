"""
train_merged_live_fish.py
==========================
Fine-tunes the live fish model initialized from previous best weights (yolo11_live_fish_best.pt)
on the expanded merged dataset (dataset_merged/data.yaml) including new videos from New Data.
Accelerated with PyTorch CUDA 12.4 on NVIDIA GeForce RTX 2060 GPU.
"""
import os
import shutil
import time
import json
from ultralytics import YOLO

def train_merged():
    data_yaml = "dataset_merged/data.yaml"
    base_model = "yolo11_live_fish_best.pt"
    backup_model = "yolo11_live_fish_v2_backup.pt"
    output_weights_name = "yolo11_live_fish_best.pt"
    
    # 1. Create a backup of the current model
    if os.path.isfile(base_model) and not os.path.isfile(backup_model):
        shutil.copy2(base_model, backup_model)
        print(f"Backed up current model to {backup_model}")

    project_name = "runs/detect"
    run_name = "live_fish_merged"

    print("=" * 70)
    print("STARTING MERGED LIVE FISH MODEL TRAINING")
    print("=" * 70)
    print(f"Base Checkpoint : {base_model} (Continual fine-tuning)")
    print(f"Merged Dataset  : {os.path.abspath(data_yaml)}")
    print(f"Epochs          : 25")
    print(f"Batch Size      : 16")
    print(f"Image Size      : 640")
    print(f"Device          : CUDA:0 (NVIDIA RTX 2060)")
    print("=" * 70)

    t0 = time.time()
    model = YOLO(base_model)

    # Train on merged dataset
    results = model.train(
        data=data_yaml,
        epochs=25,
        batch=16,
        imgsz=640,
        device="0",
        project=project_name,
        name=run_name,
        exist_ok=True,
        workers=2,
        optimizer="AdamW",
        lr0=0.0008,
        lrf=0.01,
        cos_lr=True,
        plots=True,
        save=True,
        verbose=True,
    )

    t_train = time.time() - t0
    print(f"\n[Training Completed] Total elapsed time: {t_train / 60.0:.2f} minutes")

    # Run validation
    print("\nEvaluating on validation set...")
    metrics = model.val()

    # Save best weights
    best_pt = os.path.join(project_name, run_name, "weights", "best.pt")
    if os.path.isfile(best_pt):
        shutil.copy2(best_pt, output_weights_name)
        print(f"\n[UPDATED BEST WEIGHTS] Saved to {output_weights_name}")

    map50 = float(metrics.box.map50)
    map50_95 = float(metrics.box.map)
    precision = float(metrics.box.mp)
    recall = float(metrics.box.mr)

    summary = {
        "base_model": base_model,
        "epochs": 25,
        "training_time_minutes": round(t_train / 60.0, 2),
        "mAP_50": round(map50, 4),
        "mAP_50_95": round(map50_95, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "class_names": model.names,
    }

    metrics_path = os.path.join(project_name, run_name, "training_metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 70)
    print("MERGED MODEL VALIDATION SUMMARY")
    print("=" * 70)
    print(f"mAP @ 0.50     : {map50 * 100:.1f}%")
    print(f"mAP @ 0.50:0.95: {map50_95 * 100:.1f}%")
    print(f"Precision      : {precision * 100:.1f}%")
    print(f"Recall         : {recall * 100:.1f}%")
    print(f"Metrics JSON   : {metrics_path}")
    print("=" * 70)

if __name__ == "__main__":
    train_merged()
