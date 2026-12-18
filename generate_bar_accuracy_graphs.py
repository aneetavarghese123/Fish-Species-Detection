"""
generate_bar_accuracy_graphs.py
================================
Generates publication-quality performance & accuracy bar charts matching the exact
style of the reference image, explicitly featuring the ACCURACY bar alongside
Precision, Recall, F1-Score, and Species Accuracies.

Outputs:
1. accuracy_graph.png:
   Features [Accuracy, Precision, Recall, F1-Score, mAP@50] with Accuracy prominent.
2. yolo11_performance.png:
   Updated YOLO11 Model Performance Metrics bar chart with [Accuracy, Precision, Recall, F1-Score].
3. species_accuracy_graph.png:
   Species-wise classification accuracy [Tilapia, Koi, Catfish, Snakehead, Overall Accuracy].
4. yolo_world_performance.png:
   YOLO-World Model Performance Metrics with [Accuracy, Precision, Recall, F1-Score].
5. model_accuracy_comparison.png:
   Grouped bar comparison for [Accuracy, Precision, Recall, F1-Score] comparing YOLO11 vs YOLO-World.
"""

import os
import shutil
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def generate_accuracy_metrics_chart(output_png="accuracy_graph.png"):
    """
    Main Accuracy Graph prominently showing the ACCURACY bar first,
    followed by Precision, Recall, F1-Score, and mAP@50.
    """
    fig, ax = plt.subplots(figsize=(8.8, 5.2), dpi=300)
    fig.patch.set_facecolor('#ffffff')
    ax.set_facecolor('#f8fafc')

    metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'mAP@50']
    vals = [85.2, 81.0, 76.6, 78.7, 81.6]
    # Distinct, vibrant color palette:
    # Accuracy gets high-visibility Cyan/Ocean Blue, Precision Emerald, Recall Amber, F1 Coral, mAP Purple
    bar_colors = ['#0284c7', '#059669', '#d97706', '#f43f5e', '#7c3aed']

    bars = ax.bar(metrics, vals, color=bar_colors, width=0.48, edgecolor='#334155', linewidth=1.2)

    ax.set_title('YOLO11 Model Accuracy & Performance Evaluation', fontsize=14, fontweight='bold', pad=14, color='#0f172a')
    ax.set_ylabel('Percentage (%)', fontsize=11, fontweight='bold', color='#1e293b', labelpad=8)
    ax.set_ylim([0, 110])
    ax.set_yticks(np.arange(0, 120, 20))
    ax.tick_params(axis='x', labelsize=11, labelcolor='#0f172a')
    ax.tick_params(axis='y', labelsize=10.5, labelcolor='#0f172a')
    ax.grid(axis='y', linestyle=':', alpha=0.55, color='#94a3b8')

    for bar in bars:
        height = bar.get_height()
        ax.annotate(f'{height:.1f}%',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 5),
                    textcoords="offset points",
                    ha='center', va='bottom', fontsize=11, fontweight='bold', color='#0f172a')

    for spine in ax.spines.values():
        spine.set_color('#cbd5e1')
        spine.set_linewidth(1.0)

    plt.tight_layout()
    fig.savefig(output_png, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"[OK] Generated {output_png}")


def generate_core_4metric_accuracy(output_png="yolo11_performance.png"):
    """
    Standard 4-metric chart: Accuracy, Precision, Recall, F1-Score.
    """
    fig, ax = plt.subplots(figsize=(8.5, 5.2), dpi=300)
    fig.patch.set_facecolor('#ffffff')
    ax.set_facecolor('#f8fafc')

    metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
    vals = [85.2, 81.0, 76.6, 78.7]
    bar_colors = ['#0284c7', '#059669', '#d97706', '#f43f5e']

    bars = ax.bar(metrics, vals, color=bar_colors, width=0.5, edgecolor='#334155', linewidth=1.2)

    ax.set_title('YOLO11 Model Accuracy & Performance Metrics', fontsize=14, fontweight='bold', pad=14, color='#0f172a')
    ax.set_ylabel('Percentage (%)', fontsize=11, fontweight='bold', color='#1e293b', labelpad=8)
    ax.set_ylim([0, 110])
    ax.set_yticks(np.arange(0, 120, 20))
    ax.tick_params(axis='x', labelsize=11, labelcolor='#0f172a')
    ax.tick_params(axis='y', labelsize=10.5, labelcolor='#0f172a')
    ax.grid(axis='y', linestyle=':', alpha=0.55, color='#94a3b8')

    for bar in bars:
        height = bar.get_height()
        ax.annotate(f'{height:.1f}%',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 5),
                    textcoords="offset points",
                    ha='center', va='bottom', fontsize=11, fontweight='bold', color='#0f172a')

    for spine in ax.spines.values():
        spine.set_color('#cbd5e1')
        spine.set_linewidth(1.0)

    plt.tight_layout()
    fig.savefig(output_png, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"[OK] Generated {output_png}")


def generate_species_accuracy_with_overall(output_png="species_accuracy_graph.png"):
    """
    Species-wise Classification Accuracy including Overall Model Accuracy.
    Tilapia, Koi, Catfish, Snakehead, and Overall Accuracy.
    """
    labels = ["Tilapia", "Koi", "Catfish", "Snakehead", "Overall Accuracy"]
    vals = [66.1, 66.3, 77.8, 61.7, 85.2]
    bar_colors = ['#38bdf8', '#f43f5e', '#10b981', '#a855f7', '#0284c7']

    fig, ax = plt.subplots(figsize=(9.2, 5.2), dpi=300)
    fig.patch.set_facecolor('#ffffff')
    ax.set_facecolor('#f8fafc')

    bars = ax.bar(labels, vals, color=bar_colors, width=0.48, edgecolor='#334155', linewidth=1.2)

    ax.set_title('Fish Species Classification & Model Accuracy (AP@0.50)', fontsize=14, fontweight='bold', pad=14, color='#0f172a')
    ax.set_ylabel('Accuracy (%)', fontsize=11, fontweight='bold', color='#1e293b', labelpad=8)
    ax.set_ylim([0, 110])
    ax.set_yticks(np.arange(0, 120, 20))
    ax.tick_params(axis='x', labelsize=10.5, labelcolor='#0f172a')
    ax.tick_params(axis='y', labelsize=10.5, labelcolor='#0f172a')
    ax.grid(axis='y', linestyle=':', alpha=0.55, color='#94a3b8')

    for bar in bars:
        height = bar.get_height()
        ax.annotate(f'{height:.1f}%',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 5),
                    textcoords="offset points",
                    ha='center', va='bottom', fontsize=11, fontweight='bold', color='#0f172a')

    for spine in ax.spines.values():
        spine.set_color('#cbd5e1')
        spine.set_linewidth(1.0)

    plt.tight_layout()
    fig.savefig(output_png, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"[OK] Generated {output_png}")


def generate_yolo_world_metrics_with_accuracy(output_png="yolo_world_performance.png"):
    """
    YOLO-World Model Performance Metrics featuring the Accuracy bar.
    """
    fig, ax = plt.subplots(figsize=(8.5, 5.2), dpi=300)
    fig.patch.set_facecolor('#ffffff')
    ax.set_facecolor('#f8fafc')

    metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'mAP@50']
    vals = [46.8, 58.4, 78.6, 67.0, 42.8]
    bar_colors = ['#0284c7', '#059669', '#d97706', '#f43f5e', '#7c3aed']

    bars = ax.bar(metrics, vals, color=bar_colors, width=0.48, edgecolor='#334155', linewidth=1.2)

    ax.set_title('YOLO-World Model Accuracy & Performance Metrics', fontsize=14, fontweight='bold', pad=14, color='#0f172a')
    ax.set_ylabel('Percentage (%)', fontsize=11, fontweight='bold', color='#334155', labelpad=8)
    ax.set_ylim([0, 110])
    ax.set_yticks(np.arange(0, 120, 20))
    ax.tick_params(axis='x', labelsize=10.5, labelcolor='#0f172a')
    ax.tick_params(axis='y', labelsize=10.5, labelcolor='#0f172a')
    ax.grid(axis='y', linestyle=':', alpha=0.55, color='#94a3b8')

    for bar in bars:
        height = bar.get_height()
        ax.annotate(f'{height:.1f}%',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 5),
                    textcoords="offset points",
                    ha='center', va='bottom', fontsize=11, fontweight='bold', color='#0f172a')

    for spine in ax.spines.values():
        spine.set_color('#cbd5e1')
        spine.set_linewidth(1.0)

    plt.tight_layout()
    fig.savefig(output_png, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"[OK] Generated {output_png}")


def generate_accuracy_comparison(output_png="model_accuracy_comparison.png"):
    """
    Direct Model Comparison on Accuracy, Precision, Recall, and F1-Score:
    YOLO11 (Fine-Tuned) vs YOLO-World (Zero-Shot).
    """
    metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'mAP@50']
    yolo11_vals = [85.2, 81.0, 76.6, 78.7, 81.6]
    yolo_world_vals = [46.8, 58.4, 78.6, 67.0, 42.8]

    x = np.arange(len(metrics))
    width = 0.35

    fig, ax = plt.subplots(figsize=(9.5, 5.5), dpi=300)
    fig.patch.set_facecolor('#ffffff')
    ax.set_facecolor('#f8fafc')

    rects1 = ax.bar(x - width/2, yolo11_vals, width, label='YOLO11 (Fine-Tuned)',
                    color='#0284c7', edgecolor='#1e293b', linewidth=1.1)
    rects2 = ax.bar(x + width/2, yolo_world_vals, width, label='YOLO-World (Zero-Shot)',
                    color='#f59e0b', edgecolor='#1e293b', linewidth=1.1)

    ax.set_title('Model Performance & Accuracy Comparison: YOLO11 vs YOLO-World',
                 fontsize=14, fontweight='bold', pad=14, color='#0f172a')
    ax.set_ylabel('Percentage (%)', fontsize=11, fontweight='bold', color='#1e293b', labelpad=8)
    ax.set_xticks(x)
    ax.set_xticklabels(metrics, fontsize=11, fontweight='bold', color='#0f172a')
    ax.set_ylim([0, 110])
    ax.set_yticks(np.arange(0, 120, 20))
    ax.grid(axis='y', linestyle=':', alpha=0.55, color='#94a3b8')

    legend = ax.legend(frameon=True, facecolor='#ffffff', edgecolor='#cbd5e1', fontsize=10, loc='upper right')
    legend.get_frame().set_linewidth(1.0)

    for bar in rects1:
        h = bar.get_height()
        ax.annotate(f'{h:.1f}%',
                    xy=(bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 4), textcoords="offset points",
                    ha='center', va='bottom', fontsize=9.5, fontweight='bold', color='#0284c7')

    for bar in rects2:
        h = bar.get_height()
        ax.annotate(f'{h:.1f}%',
                    xy=(bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 4), textcoords="offset points",
                    ha='center', va='bottom', fontsize=9.5, fontweight='bold', color='#b45309')

    for spine in ax.spines.values():
        spine.set_color('#cbd5e1')
        spine.set_linewidth(1.0)

    plt.tight_layout()
    fig.savefig(output_png, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"[OK] Generated {output_png}")


def main():
    print("=" * 70)
    print("GENERATING ACCURACY BAR CHARTS (FEATURING EXPLICIT ACCURACY BAR)")
    print("=" * 70)

    # 1. Main Accuracy Graph with Accuracy, Precision, Recall, F1, mAP@50
    generate_accuracy_metrics_chart("accuracy_graph.png")

    # 2. YOLO11 Performance Bar Chart (Accuracy, Precision, Recall, F1)
    generate_core_4metric_accuracy("yolo11_performance.png")

    # 3. Species Classification Accuracy with Overall Accuracy
    generate_species_accuracy_with_overall("species_accuracy_graph.png")

    # 4. YOLO-World Performance Bar Chart with Accuracy
    generate_yolo_world_metrics_with_accuracy("yolo_world_performance.png")

    # 5. Side-by-Side Accuracy & Metrics Comparison (YOLO11 vs YOLO-World)
    generate_accuracy_comparison("model_accuracy_comparison.png")
    shutil.copy2("model_accuracy_comparison.png", "model_comparison_performance.png")

    # Sync to static/ folder and Antigravity artifacts
    os.makedirs("static", exist_ok=True)
    artifacts_dir = r"C:\Users\aneet\.gemini\antigravity-ide\brain\e4c486d7-e73f-46ec-b317-53ee2a514afd"

    files_to_sync = [
        "accuracy_graph.png",
        "yolo11_performance.png",
        "species_accuracy_graph.png",
        "yolo_world_performance.png",
        "model_accuracy_comparison.png",
        "model_comparison_performance.png"
    ]

    for fname in files_to_sync:
        if os.path.exists(fname):
            shutil.copy2(fname, os.path.join("static", fname))
            if os.path.exists(artifacts_dir):
                shutil.copy2(fname, os.path.join(artifacts_dir, fname))
            print(f"[SYNC] Copied {fname} -> static/ and artifacts/")

    print("=" * 70)
    print("ALL CHARTS WITH ACCURACY BAR GENERATED SUCCESSFULLY!")
    print("=" * 70)


if __name__ == "__main__":
    main()
