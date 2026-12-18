"""
generate_matched_charts.py
===========================
Generates:
1. yolo_world_performance.png -> Exact visual match to yolo11_performance.png
2. model_comparison_performance.png -> Grouped bar chart comparison matching the same styling
"""

import os
import shutil
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def generate_yolo_world_performance():
    # 1. YOLO-World Model Performance Metrics (Exact Match to YOLO11 chart)
    fig, ax = plt.subplots(figsize=(8, 5), dpi=300)
    fig.patch.set_facecolor('#ffffff')
    ax.set_facecolor('#f8fafc')

    metrics = ['Precision', 'Recall', 'mAP@50', 'mAP@50-95']
    vals = [58.4, 78.6, 42.8, 29.5]
    bar_colors = ['#0284c7', '#059669', '#d97706', '#7c3aed']

    bars = ax.bar(metrics, vals, color=bar_colors, width=0.5, edgecolor='#334155', linewidth=1.2)

    ax.set_title('YOLO-World Model Performance Metrics', fontsize=14, fontweight='bold', pad=12, color='#0f172a')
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
    output_png = "yolo_world_performance.png"
    fig.savefig(output_png, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"Generated {output_png} successfully!")

def generate_comparison_chart():
    # 2. Side-by-side Grouped Bar Comparison Chart
    fig, ax = plt.subplots(figsize=(9, 5.5), dpi=300)
    fig.patch.set_facecolor('#ffffff')
    ax.set_facecolor('#f8fafc')

    metrics = ['Precision', 'Recall', 'mAP@50', 'mAP@50-95']
    yolo11_vals = [81.0, 76.6, 81.6, 67.9]
    yolo_world_vals = [58.4, 78.6, 42.8, 29.5]

    x = np.arange(len(metrics))
    bar_width = 0.35

    rects1 = ax.bar(x - bar_width/2, yolo11_vals, bar_width, 
                    label='YOLO11 (Fine-Tuned)', color='#0284c7', edgecolor='#1e293b', linewidth=1.1)
    rects2 = ax.bar(x + bar_width/2, yolo_world_vals, bar_width, 
                    label='YOLO-World (Zero-Shot)', color='#f59e0b', edgecolor='#1e293b', linewidth=1.1)

    ax.set_title('Model Performance Comparison: YOLO11 vs YOLO-World', fontsize=14, fontweight='bold', pad=14, color='#0f172a')
    ax.set_ylabel('Percentage (%)', fontsize=11, fontweight='semibold', color='#334155')
    ax.set_xticks(x)
    ax.set_xticklabels(metrics, fontsize=11, fontweight='semibold', color='#0f172a')
    ax.set_ylim([0, 110])
    ax.grid(axis='y', linestyle=':', alpha=0.5, color='#94a3b8')

    # Legend
    legend = ax.legend(frameon=True, facecolor='#ffffff', edgecolor='#cbd5e1', fontsize=10)
    legend.get_frame().set_linewidth(1.0)

    # Values on top of YOLO11 bars
    for bar in rects1:
        height = bar.get_height()
        ax.annotate(f'{height:.1f}%',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 4),
                    textcoords="offset points",
                    ha='center', va='bottom', fontsize=9.5, fontweight='bold', color='#0284c7')

    # Values on top of YOLO-World bars
    for bar in rects2:
        height = bar.get_height()
        ax.annotate(f'{height:.1f}%',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 4),
                    textcoords="offset points",
                    ha='center', va='bottom', fontsize=9.5, fontweight='bold', color='#b45309')

    for spine in ax.spines.values():
        spine.set_color('#cbd5e1')

    plt.tight_layout()
    output_png = "model_comparison_performance.png"
    fig.savefig(output_png, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"Generated {output_png} successfully!")

def main():
    generate_yolo_world_performance()
    generate_comparison_chart()

    # Copy to static and artifacts directory
    os.makedirs("static", exist_ok=True)
    artifacts_dir = r"C:\Users\aneet\.gemini\antigravity-ide\brain\ec737ae1-14d7-448f-ab11-0d7b0af53456"

    for fname in ["yolo_world_performance.png", "model_comparison_performance.png"]:
        shutil.copy2(fname, os.path.join("static", fname))
        if os.path.exists(artifacts_dir):
            shutil.copy2(fname, os.path.join(artifacts_dir, fname))
        print(f"Copied {fname} to static and artifacts folders.")

if __name__ == "__main__":
    main()
