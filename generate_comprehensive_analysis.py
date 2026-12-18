"""
generate_comprehensive_analysis.py
==================================
Runs performance analysis exclusively for the YOLO11 model (yolo11_live_fish_best.pt),
generating single-model metrics charts, F1-confidence curves, and species breakdown plots.
"""

import os
import shutil
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from ultralytics import YOLO

def main():
    model_path = "yolo11_live_fish_best.pt"
    data_yaml = "dataset/data.yaml"

    if not os.path.exists(model_path):
        print(f"Error: Model weights '{model_path}' not found!")
        return

    if not os.path.exists(data_yaml):
        print(f"Error: Dataset YAML '{data_yaml}' not found!")
        return

    print("=" * 70)
    print("YOLO11 MODEL PERFORMANCE EVALUATION")
    print("=" * 70)

    model = YOLO(model_path)
    val_results = model.val(
        data=data_yaml,
        split="val",
        project="runs/detect",
        name="yolo11_eval",
        exist_ok=True,
        plots=True,
        device="cpu"
    )

    box = val_results.box
    class_names = ["Tilapia", "Koi", "Catfish", "Snakehead"]
    if hasattr(val_results, 'names') and val_results.names:
        class_names = [val_results.names[i] for i in sorted(val_results.names.keys())]

    ap_per_class = box.maps if hasattr(box, 'maps') and len(box.maps) > 0 else box.ap50

    # 1. Single Model Performance Metrics Bar Chart
    fig, ax = plt.subplots(figsize=(8, 5), dpi=300)
    fig.patch.set_facecolor('#ffffff')
    ax.set_facecolor('#f8fafc')

    metrics = ['Precision', 'Recall', 'mAP@50', 'mAP@50-95']
    vals = [box.mp * 100, box.mr * 100, box.map50 * 100, box.map * 100]
    bar_colors = ['#0284c7', '#059669', '#d97706', '#7c3aed']

    bars = ax.bar(metrics, vals, color=bar_colors, width=0.5, edgecolor='#334155', linewidth=1.2)

    ax.set_title('YOLO11 Model Performance Metrics', fontsize=14, fontweight='bold', pad=12, color='#0f172a')
    ax.set_ylabel('Percentage (%)', fontsize=11, fontweight='semibold', color='#334155')
    ax.set_ylim([0, 110])
    ax.grid(axis='y', linestyle=':', alpha=0.5, color='#94a3b8')

    for bar in bars:
        height = bar.get_height()
        ax.annotate(f'{height:.1f}%',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 4),
                    textcoords="offset points",
                    ha='center', va='bottom', fontsize=10, fontweight='bold', color='#0f172a')

    for spine in ax.spines.values():
        spine.set_color('#cbd5e1')

    plt.tight_layout()
    perf_png = "yolo11_performance.png"
    fig.savefig(perf_png, dpi=300, bbox_inches='tight')
    plt.close(fig)

    # 2. Per-Species AP@50 Bar Chart
    fig, ax = plt.subplots(figsize=(8, 5), dpi=300)
    fig.patch.set_facecolor('#ffffff')
    ax.set_facecolor('#f8fafc')

    species_ap = [ap * 100 for ap in ap_per_class]
    bars = ax.bar(class_names, species_ap, color=['#38bdf8', '#f43f5e', '#10b981', '#a855f7'], width=0.5, edgecolor='#334155', linewidth=1.2)

    ax.set_title('YOLO11 Species Detection Accuracy (AP@0.50)', fontsize=14, fontweight='bold', pad=12, color='#0f172a')
    ax.set_ylabel('AP@0.50 (%)', fontsize=11, fontweight='semibold', color='#334155')
    ax.set_ylim([0, 110])
    ax.grid(axis='y', linestyle=':', alpha=0.5, color='#94a3b8')

    for bar in bars:
        height = bar.get_height()
        ax.annotate(f'{height:.1f}%',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 4),
                    textcoords="offset points",
                    ha='center', va='bottom', fontsize=10, fontweight='bold', color='#0f172a')

    for spine in ax.spines.values():
        spine.set_color('#cbd5e1')

    plt.tight_layout()
    species_png = "yolo11_species_ap.png"
    fig.savefig(species_png, dpi=300, bbox_inches='tight')
    plt.close(fig)

    # Copy files to static and artifacts folder
    artifacts_dir = r"C:\Users\aneet\.gemini\antigravity-ide\brain\407d0772-979e-4e33-9292-ca1529b46316"
    for img in [perf_png, species_png]:
        shutil.copy2(img, os.path.join("static", img))
        if os.path.exists(artifacts_dir):
            shutil.copy2(img, os.path.join(artifacts_dir, img))

    print("\n" + "=" * 70)
    print("YOLO11 PERFORMANCE EVALUATION COMPLETED SUCCESSFULLY!")
    print("=" * 70)
    print(f"mAP@50     : {box.map50 * 100:.2f}%")
    print(f"mAP@50:95  : {box.map * 100:.2f}%")
    print(f"Precision  : {box.mp * 100:.2f}%")
    print(f"Recall     : {box.mr * 100:.2f}%")
    print("Per-Class AP@50:")
    for i, name in enumerate(class_names):
        ap = ap_per_class[i] if i < len(ap_per_class) else box.map50
        print(f"  - {name:12s}: {ap * 100:.2f}%")
    print("=" * 70)

if __name__ == "__main__":
    main()
