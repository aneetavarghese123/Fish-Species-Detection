"""
prepare_dataset.py
==================
Extracts representative frames from the 9 user videos, localizes fish using
Stage 1 localizer, assigns ground truth target species IDs, and creates
a YOLO-formatted dataset for fine-tuning.
"""

from __future__ import annotations

import os
import random
import shutil
from typing import Dict, List, Tuple

import cv2
import yaml
from ultralytics import YOLO

# 4 target species classes
TARGET_CLASSES = ["Tilapia", "Koi", "Catfish", "Snakehead"]
CLASS_TO_ID = {name: idx for idx, name in enumerate(TARGET_CLASSES)}

# Video ground truth mappings
VIDEO_SPECIES_MAP: Dict[str, str] = {
    "1 T.mp4": "Tilapia",
    "Tila.mp4": "Tilapia",
    "1 k - Trim.mp4": "Koi",
    "Video Project.mp4": "Koi",
    "2 C - Trim.mp4": "Catfish",
    "Video Project 2.mp4": "Catfish",
    "sn.mp4": "Snakehead",
    "2 S.mp4": "Snakehead",
    "3 S - Trim.mp4": "Snakehead",
}


def prepare_dataset(
    input_dir: str = "input_videos",
    dataset_dir: str = "dataset",
    frames_per_video: int = 25,
    train_ratio: float = 0.80,
    seed: int = 42,
) -> None:
    random.seed(seed)

    # Clean / setup directory structure
    for split in ["train", "val"]:
        os.makedirs(os.path.join(dataset_dir, "images", split), exist_ok=True)
        os.makedirs(os.path.join(dataset_dir, "labels", split), exist_ok=True)

    print("=" * 70)
    print("STEP 1: INITIALIZING LOCALIZER FOR GROUND TRUTH ANNOTATION")
    print("=" * 70)

    localizer = YOLO("yolov8s-world.pt")
    localizer.set_classes(["colored carp", "fish", "koi fish"])

    total_extracted = 0
    total_annotations = 0

    train_img_count = 0
    val_img_count = 0

    for video_name, species in VIDEO_SPECIES_MAP.items():
        video_path = os.path.join(input_dir, video_name)
        if not os.path.isfile(video_path):
            print(f"[WARN] Video '{video_name}' not found, skipping.")
            continue

        class_id = CLASS_TO_ID[species]
        base_name = os.path.splitext(video_name)[0].replace(" ", "_")

        cap = cv2.VideoCapture(video_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames <= 0:
            cap.release()
            continue

        # Select evenly spaced frame indices
        step = max(1, total_frames // frames_per_video)
        sample_indices = set(range(step // 2, total_frames, step)[:frames_per_video])

        print(f"\nProcessing '{video_name}' -> Target: {species} (Class {class_id}) | {len(sample_indices)} frames")

        frame_idx = 0
        video_frames_processed = 0

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx in sample_indices:
                h, w = frame.shape[:2]

                import torch
                device = 0 if torch.cuda.is_available() else "cpu"
                results = localizer.predict(
                    source=frame,
                    conf=0.20,
                    device=device,
                    verbose=False,
                )[0]

                boxes = []
                if results.boxes is not None and len(results.boxes) > 0:
                    for b in results.boxes:
                        bx = b.xyxy[0].cpu().numpy()
                        x1, y1, x2, y2 = bx
                        # Discard tiny noise
                        if (x2 - x1) < 15 or (y2 - y1) < 15:
                            continue

                        # Convert to normalized YOLO format (x_center, y_center, width, height)
                        xc = float(((x1 + x2) / 2.0) / w)
                        yc = float(((y1 + y2) / 2.0) / h)
                        bw = float((x2 - x1) / w)
                        bh = float((y2 - y1) / h)

                        # Clip to [0, 1]
                        xc = max(0.0, min(1.0, xc))
                        yc = max(0.0, min(1.0, yc))
                        bw = max(0.0, min(1.0, bw))
                        bh = max(0.0, min(1.0, bh))

                        boxes.append(f"{class_id} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")

                # If at least 1 fish is localized, save image & label
                if boxes:
                    # Decide train vs val split
                    split = "train" if random.random() < train_ratio else "val"
                    if split == "train":
                        train_img_count += 1
                    else:
                        val_img_count += 1

                    img_filename = f"{base_name}_f{frame_idx:04d}.jpg"
                    label_filename = f"{base_name}_f{frame_idx:04d}.txt"

                    img_save_path = os.path.join(dataset_dir, "images", split, img_filename)
                    label_save_path = os.path.join(dataset_dir, "labels", split, label_filename)

                    cv2.imwrite(img_save_path, frame, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
                    with open(label_save_path, "w", encoding="utf-8") as lf:
                        lf.write("\n".join(boxes) + "\n")

                    total_extracted += 1
                    total_annotations += len(boxes)
                    video_frames_processed += 1

            frame_idx += 1

        cap.release()
        print(f"  -> Extracted {video_frames_processed} annotated frames from '{video_name}'")

    # Generate data.yaml
    abs_dataset_dir = os.path.abspath(dataset_dir).replace("\\", "/")
    data_yaml = {
        "path": abs_dataset_dir,
        "train": "images/train",
        "val": "images/val",
        "names": {idx: name for idx, name in enumerate(TARGET_CLASSES)},
    }

    yaml_path = os.path.join(dataset_dir, "data.yaml")
    with open(yaml_path, "w", encoding="utf-8") as yf:
        yaml.dump(data_yaml, yf, default_flow_style=False, sort_keys=False)

    print("\n" + "=" * 70)
    print("DATASET PREPARATION COMPLETED")
    print("=" * 70)
    print(f"Total Annotated Images : {total_extracted} (Train: {train_img_count}, Val: {val_img_count})")
    print(f"Total Bounding Boxes   : {total_annotations}")
    print(f"Configuration YAML     : {yaml_path}")
    print("Classes:")
    for idx, name in enumerate(TARGET_CLASSES):
        print(f"  [{idx}] {name}")
    print("=" * 70)


if __name__ == "__main__":
    prepare_dataset()
