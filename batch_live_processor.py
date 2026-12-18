"""
batch_live_processor.py
=======================
Runs single-stage inference using the newly fine-tuned yolo11_live_fish_best.pt model
across all 9 user videos, evaluating native species identification and speed.
"""

from __future__ import annotations

import csv
import json
import os
import time
from collections import Counter
from typing import Any, Dict, List

import cv2
from tqdm import tqdm

from fish_detector import FishDetector


def process_all_live(
    weights_path: str = "yolo11_live_fish_best.pt",
    input_dir: str = "input_videos",
    output_dir: str = "output_videos",
    conf_thresh: float = 0.25,
    unknown_thresh: float = 0.40,
    sample_frame_dir: str = r"C:\Users\aarya\.gemini\antigravity-ide\brain\93ca0892-f4dd-4c21-87dd-6abde4b2f7cc",
) -> List[Dict[str, Any]]:
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(sample_frame_dir, exist_ok=True)

    print("=" * 70)
    print("INITIALIZING MOVE 2: FINE-TUNED LIVE FISH MODEL BATCH RUN")
    print("=" * 70)
    print(f"Model Weights : {os.path.abspath(weights_path)}")

    # Initialize single-stage native detector
    detector = FishDetector(
        weights_path=weights_path,
        conf_threshold=conf_thresh,
        unknown_threshold=unknown_thresh,
        model_type="custom",
        device="cuda:0",
    )

    video_files = [
        f for f in os.listdir(input_dir)
        if f.lower().endswith((".mp4", ".avi", ".mov", ".mkv"))
    ]
    video_files.sort()

    print(f"Classes recognized natively: {detector.known_classes}\n")

    summary_records: List[Dict[str, Any]] = []

    for idx, filename in enumerate(video_files, 1):
        input_path = os.path.join(input_dir, filename)
        base_name = os.path.splitext(filename)[0].replace(" ", "_")
        output_video_path = os.path.join(output_dir, f"{base_name}_live.mp4")
        output_json_path = os.path.join(output_dir, f"{base_name}_live_detections.json")

        print(f"\n[{idx}/{len(video_files)}] Processing: {filename} -> {os.path.basename(output_video_path)}")

        cap = cv2.VideoCapture(input_path)
        if not cap.isOpened():
            print(f"  [ERROR] Cannot open {input_path}, skipping.")
            continue

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))
        if not writer.isOpened():
            fourcc = cv2.VideoWriter_fourcc(*"avc1")
            writer = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))

        frame_detections: List[Dict[str, Any]] = []
        all_labels: List[str] = []
        all_confidences: List[float] = []

        best_frame_to_save = None
        max_detections_in_frame = -1
        mid_frame_idx = total_frames // 2

        t_start = time.perf_counter()
        pbar = tqdm(total=total_frames, desc=f"  {base_name}", unit="frame")

        frame_count = 0
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            t0 = time.perf_counter()
            detections = detector.detect(frame)
            t1 = time.perf_counter()
            inst_fps = 1.0 / max(t1 - t0, 1e-6)

            frame_dets_data = []
            for d in detections:
                all_labels.append(d.label)
                all_confidences.append(d.confidence)
                frame_dets_data.append({
                    "bbox": list(d.bbox),
                    "raw_label": d.raw_label,
                    "label": d.label,
                    "confidence": round(float(d.confidence), 4),
                    "is_unknown": bool(d.is_unknown),
                })

            frame_detections.append({
                "frame_index": frame_count,
                "timestamp_sec": round(frame_count / fps, 3),
                "detections": frame_dets_data,
            })

            annotated = detector.annotate_frame(frame, detections, fps=inst_fps, show_hud=True)
            writer.write(annotated)

            if len(detections) > max_detections_in_frame or (len(detections) == max_detections_in_frame and frame_count == mid_frame_idx):
                max_detections_in_frame = len(detections)
                best_frame_to_save = annotated.copy()

            frame_count += 1
            pbar.update(1)

        pbar.close()
        cap.release()
        writer.release()
        t_total = time.perf_counter() - t_start
        avg_fps = frame_count / max(t_total, 1e-6)

        # Save representative frame artifact
        if best_frame_to_save is not None:
            sample_img_name = f"{base_name}_live_sample.png"
            sample_img_path = os.path.join(sample_frame_dir, sample_img_name)
            cv2.imwrite(sample_img_path, best_frame_to_save)
            print(f"  [Saved Sample Frame] -> {sample_img_name}")

        json_meta = {
            "video_source": filename,
            "total_frames": frame_count,
            "fps": round(fps, 2),
            "resolution": [width, height],
            "processing_time_sec": round(t_total, 2),
            "average_fps": round(avg_fps, 2),
            "total_detections": len(all_labels),
            "frames": frame_detections,
        }
        with open(output_json_path, "w", encoding="utf-8") as jf:
            json.dump(json_meta, jf, indent=2)

        label_counts = Counter(all_labels)
        top_labels_str = ", ".join([f"{l}: {c}" for l, c in label_counts.most_common(4)]) if label_counts else "None"
        avg_conf = sum(all_confidences) / len(all_confidences) if all_confidences else 0.0

        record = {
            "Video": filename,
            "Frames": frame_count,
            "Duration (s)": round(frame_count / fps, 1),
            "Total Detections": len(all_labels),
            "Top Species Identified": top_labels_str,
            "Avg Confidence": round(avg_conf, 3),
            "Processing FPS": round(avg_fps, 1),
            "Output Video": os.path.basename(output_video_path),
        }
        summary_records.append(record)
        print(f"  Done in {t_total:.1f}s ({avg_fps:.1f} FPS) | Detections: {len(all_labels)} | {top_labels_str}")

    # Write consolidated CSV report
    csv_path = os.path.join(output_dir, "live_batch_summary.csv")
    if summary_records:
        keys = list(summary_records[0].keys())
        with open(csv_path, "w", newline="", encoding="utf-8") as cf:
            writer_csv = csv.DictWriter(cf, fieldnames=keys)
            writer_csv.writeheader()
            writer_csv.writerows(summary_records)
        print(f"\n[SUMMARY EXPORTED] -> {csv_path}")

    # Write consolidated JSON report
    summary_json_path = os.path.join(output_dir, "live_batch_summary.json")
    with open(summary_json_path, "w", encoding="utf-8") as sjf:
        json.dump(summary_records, sjf, indent=2)
    print(f"[SUMMARY EXPORTED] -> {summary_json_path}")

    return summary_records


if __name__ == "__main__":
    records = process_all_live()
    print("\n" + "=" * 70)
    print("MOVE 2 LIVE BATCH RUN COMPLETE ACROSS ALL VIDEOS")
    print("=" * 70)
