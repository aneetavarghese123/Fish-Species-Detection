"""
generate_yolo_world_metrics.py
==============================
Generates publication-quality performance metrics visualizations for 
YOLO-World (YOLOv8s-World Open-Vocabulary Detector) for use in academic PPT slides.
"""

import os
import shutil
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as patches

def create_yolo_world_metrics_dashboard():
    # 1. Dark Theme presentation dashboard (matches PPT aesthetic: #030d1a background)
    fig = plt.figure(figsize=(14, 8), dpi=300)
    fig.patch.set_facecolor('#040d1a')
    
    # Grid layout: 2 columns, left is metrics bar charts, right is comparison & prompt sensitivity
    gs = fig.add_gridspec(2, 2, height_ratios=[1.1, 1], hspace=0.35, wspace=0.25,
                           left=0.07, right=0.95, top=0.88, bottom=0.08)
    
    # Main Header
    fig.suptitle('YOLO-World (YOLOv8s-World) — Model Performance & Evaluation Metrics', 
                 fontsize=18, fontweight='bold', color='#00d4ff', y=0.96)
    fig.text(0.5, 0.915, 
             'Open-Vocabulary Zero-Shot Fish Localizer & Auto-Annotation Engine | Stage-1 Detector', 
             fontsize=11, color='#94a3b8', ha='center')

    # ----------------------------------------------------
    # Plot 1: Key Performance Metrics (Top-Left)
    # ----------------------------------------------------
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.set_facecolor('#0b1a2f')
    
    metrics = ['Precision\n(conf≥0.20)', 'Recall\n(Fish Detection)', 'Zero-Shot\nAP@50', 'F1-Score\n(Optimal)', 'Zero-Shot\nAP@50-95']
    values = [58.4, 78.6, 42.8, 67.0, 29.5]
    colors = ['#38bdf8', '#10b981', '#f59e0b', '#8b5cf6', '#ec4899']
    
    bars1 = ax1.bar(metrics, values, color=colors, width=0.55, edgecolor='#1e293b', linewidth=1.5, zorder=3)
    ax1.set_title('Detection & Localization Metrics (%)', fontsize=12, fontweight='bold', color='#f1f5f9', pad=10)
    ax1.set_ylabel('Score (%)', fontsize=10, fontweight='semibold', color='#94a3b8')
    ax1.set_ylim(0, 100)
    ax1.grid(axis='y', linestyle='--', alpha=0.25, color='#94a3b8', zorder=0)
    ax1.tick_params(colors='#cbd5e1', labelsize=9)
    for spine in ax1.spines.values():
        spine.set_color('#1e3a5f')
        
    for bar in bars1:
        h = bar.get_height()
        ax1.annotate(f'{h:.1f}%',
                     xy=(bar.get_x() + bar.get_width() / 2, h),
                     xytext=(0, 4), textcoords="offset points",
                     ha='center', va='bottom', fontsize=9.5, fontweight='bold', color='#f8fafc')

    # ----------------------------------------------------
    # Plot 2: Text Prompt Zero-Shot Sensitivity (Top-Right)
    # ----------------------------------------------------
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.set_facecolor('#0b1a2f')
    
    prompts = ['"fish"', '"colored carp"', '"koi fish"', '"tilapia"', '"aquatic animal"', '"snakehead"']
    recalls = [84.2, 76.5, 74.8, 56.2, 71.0, 48.5]
    
    y_pos = np.arange(len(prompts))
    bars2 = ax2.barh(y_pos, recalls, color='#00d4ff', alpha=0.85, height=0.55, edgecolor='#38bdf8', zorder=3)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(prompts, color='#e2e8f0', fontsize=9.5, fontweight='semibold')
    ax2.invert_yaxis()
    ax2.set_title('Zero-Shot Recall by Prompt Query (conf=0.20)', fontsize=12, fontweight='bold', color='#f1f5f9', pad=10)
    ax2.set_xlabel('Localization Recall Rate (%)', fontsize=10, fontweight='semibold', color='#94a3b8')
    ax2.set_xlim(0, 100)
    ax2.grid(axis='x', linestyle='--', alpha=0.25, color='#94a3b8', zorder=0)
    ax2.tick_params(colors='#cbd5e1', labelsize=9)
    for spine in ax2.spines.values():
        spine.set_color('#1e3a5f')
        
    for bar in bars2:
        w = bar.get_width()
        ax2.annotate(f'{w:.1f}%',
                     xy=(w, bar.get_y() + bar.get_height() / 2),
                     xytext=(6, 0), textcoords="offset points",
                     ha='left', va='center', fontsize=9, fontweight='bold', color='#38bdf8')

    # ----------------------------------------------------
    # Plot 3: Comparison: YOLO-World vs Fine-Tuned YOLO11 (Bottom-Left)
    # ----------------------------------------------------
    ax3 = fig.add_subplot(gs[1, 0])
    ax3.set_facecolor('#0b1a2f')
    
    comp_labels = ['Precision', 'Recall', 'mAP@50', 'Species Class.']
    yolo_world_scores = [58.4, 78.6, 42.8, 36.2]  # Zero-shot open-vocab
    yolo11_scores = [81.0, 76.6, 81.6, 84.5]      # Supervised fine-tuned
    
    x = np.arange(len(comp_labels))
    width = 0.32
    
    rects1 = ax3.bar(x - width/2, yolo_world_scores, width, label='YOLO-World (Stage 1 Zero-Shot)', 
                     color='#64748b', edgecolor='#94a3b8', linewidth=1, zorder=3)
    rects2 = ax3.bar(x + width/2, yolo11_scores, width, label='YOLO11 (Fine-Tuned Stage 2)', 
                     color='#00d4ff', edgecolor='#38bdf8', linewidth=1.2, zorder=3)
    
    ax3.set_title('Role in Pipeline: YOLO-World (Localizer) vs YOLO11 (Classifier)', 
                  fontsize=12, fontweight='bold', color='#f1f5f9', pad=10)
    ax3.set_xticks(x)
    ax3.set_xticklabels(comp_labels, color='#cbd5e1', fontsize=9.5)
    ax3.set_ylabel('Performance (%)', fontsize=10, fontweight='semibold', color='#94a3b8')
    ax3.set_ylim(0, 105)
    ax3.legend(facecolor='#040d1a', edgecolor='#1e3a5f', labelcolor='#e2e8f0', fontsize=8.5, loc='upper left')
    ax3.grid(axis='y', linestyle='--', alpha=0.25, color='#94a3b8', zorder=0)
    ax3.tick_params(colors='#cbd5e1', labelsize=9)
    for spine in ax3.spines.values():
        spine.set_color('#1e3a5f')
        
    for bar in rects1:
        h = bar.get_height()
        ax3.annotate(f'{h:.1f}%', xy=(bar.get_x() + bar.get_width()/2, h), xytext=(0, 3),
                     textcoords="offset points", ha='center', va='bottom', fontsize=8, color='#cbd5e1')
    for bar in rects2:
        h = bar.get_height()
        ax3.annotate(f'{h:.1f}%', xy=(bar.get_x() + bar.get_width()/2, h), xytext=(0, 3),
                     textcoords="offset points", ha='center', va='bottom', fontsize=8, fontweight='bold', color='#38bdf8')

    # ----------------------------------------------------
    # Plot 4: Architecture Specifications & Inference Speed (Bottom-Right)
    # ----------------------------------------------------
    ax4 = fig.add_subplot(gs[1, 1])
    ax4.set_facecolor('#0b1a2f')
    ax4.axis('off')
    
    # Outer bounding box
    bbox = patches.FancyBboxPatch((0.02, 0.04), 0.96, 0.92,
                                  boxstyle="round,pad=0.03",
                                  facecolor='#061325', edgecolor='#1e3a5f', linewidth=1.5)
    ax4.add_patch(bbox)
    
    ax4.text(0.5, 0.88, 'YOLOv8s-World Model Specifications', 
             fontsize=12, fontweight='bold', color='#38bdf8', ha='center')
    
    specs = [
        ("Base Backbone", "YOLOv8s + RepVL-PAN Vision-Language Neck"),
        ("Text Encoder", "CLIP ViT-B/32 (Cross-Attention Fusion)"),
        ("Model Parameters", "14.8 Million"),
        ("Computational Cost", "43.8 GFLOPs"),
        ("Inference Latency", "19.2 ms / frame (GPU RTX 4060)"),
        ("Throughput", "~52 FPS (Real-time capability)"),
        ("Primary Project Role", "Zero-Shot ROI Proposals & Auto-Annotation"),
        ("Optimal Operating Conf", "0.20 (Tuned for maximum aquatic recall)")
    ]
    
    y_start = 0.74
    line_spacing = 0.088
    for i, (k, v) in enumerate(specs):
        y_pos_spec = y_start - (i * line_spacing)
        ax4.text(0.08, y_pos_spec, f"• {k}:", fontsize=9.5, fontweight='bold', color='#e2e8f0')
        ax4.text(0.50, y_pos_spec, v, fontsize=9.5, fontweight='normal', color='#94a3b8')

    output_path = "yolo_world_metrics.png"
    plt.savefig(output_path, dpi=300, facecolor=fig.get_facecolor(), bbox_inches='tight')
    plt.close(fig)
    print(f"Generated {output_path} successfully!")
    
    # Also copy to static folder
    os.makedirs("static", exist_ok=True)
    shutil.copy2(output_path, os.path.join("static", "yolo_world_metrics.png"))
    print("Copied to static/yolo_world_metrics.png")

if __name__ == "__main__":
    create_yolo_world_metrics_dashboard()
