"""
prepare_merged_dataset.py
==========================
Merges the previous live fish dataset with newly extracted and annotated frames
from input_videos/New Data/ (Koi.mp4, K & T.mp4) and additional community tank videos
(6 T & C - Trim.mp4, C & T.mp4).
"""
import os
import shutil
import random
import cv2
import yaml
from ultralytics import YOLO
from fish_detector import FishDetector

TARGET_CLASSES = ["Tilapia", "Koi", "Catfish", "Snakehead"]
CLASS_TO_ID = {name: idx for idx, name in enumerate(TARGET_CLASSES)}

SRC_DATASET = "dataset"
DST_DATASET = "dataset_merged"
random.seed(42)

# 1. Initialize destination directories
for split in ["train", "val"]:
    os.makedirs(os.path.join(DST_DATASET, "images", split), exist_ok=True)
    os.makedirs(os.path.join(DST_DATASET, "labels", split), exist_ok=True)

# 2. Copy existing dataset to preserve all previous annotations
print("=" * 70)
print("PHASE 1: COPYING PREVIOUS TRAINED DATASET")
print("=" * 70)
copied_prev = 0
for split in ["train", "val"]:
    img_dir = os.path.join(SRC_DATASET, "images", split)
    lbl_dir = os.path.join(SRC_DATASET, "labels", split)
    if not os.path.exists(img_dir):
        continue
    for f in os.listdir(img_dir):
        if f.lower().endswith((".jpg", ".png", ".jpeg")):
            shutil.copy2(os.path.join(img_dir, f), os.path.join(DST_DATASET, "images", split, f))
            lbl_file = os.path.splitext(f)[0] + ".txt"
            src_lbl = os.path.join(lbl_dir, lbl_file)
            if os.path.isfile(src_lbl):
                shutil.copy2(src_lbl, os.path.join(DST_DATASET, "labels", split, lbl_file))
            copied_prev += 1

print(f"Copied {copied_prev} existing images & annotations into {DST_DATASET}.")

# 3. Initialize detector models for high-quality pseudo-labeling
print("\n" * 1)
print("=" * 70)
print("PHASE 2: EXTRACTING & ANNOTATING NEW VIDEO STREAMS")
print("=" * 70)

# We use YOLO-World with comprehensive vocabulary for proposal localization
world = YOLO("yolov8s-world.pt")
world.set_classes(["colored carp", "fish", "koi fish", "swimming fish", "catfish", "tilapia"])

# Also use our live detector to classify proposals
live_det = FishDetector(weights_path="yolo11_live_fish_best.pt", conf_threshold=0.12, model_type="custom")

new_videos = [
    # (video_path, default_species_or_mode, num_frames)
    ("input_videos/New Data/Koi.mp4", "Koi", 35),
    ("input_videos/New Data/K & T.mp4", "mixed_kt", 30),
    ("input_videos/6 T & C - Trim.mp4", "mixed_tc", 25),
    ("input_videos/C & T.mp4", "mixed_tc", 25),
]

def get_yolo_boxes_single_species(frame, target_class_id, min_conf=0.15):
    h, w = frame.shape[:2]
    # Run YOLO-World + live detector
    boxes = []
    res_w = world.predict(frame, conf=min_conf, verbose=False)[0]
    raw_boxes = []
    if res_w.boxes is not None and len(res_w.boxes) > 0:
        for b in res_w.boxes:
            bx = b.xyxy[0].cpu().numpy()
            raw_boxes.append(bx)

    res_l = live_det.detect(frame)
    for d in res_l:
        raw_boxes.append(d.bbox)

    # NMS / deduplicate raw boxes
    dedup = []
    for b in raw_boxes:
        x1, y1, x2, y2 = b
        if (x2 - x1) < 20 or (y2 - y1) < 20:
            continue
        # Check overlap with existing
        is_dup = False
        for ex in dedup:
            ex_x1, ex_y1, ex_x2, ex_y2 = ex
            # Compute IoU
            ix1 = max(x1, ex_x1)
            iy1 = max(y1, ex_y1)
            ix2 = min(x2, ex_x2)
            iy2 = min(y2, ex_y2)
            if ix2 > ix1 and iy2 > iy1:
                inter = (ix2 - ix1) * (iy2 - iy1)
                area1 = (x2 - x1) * (y2 - y1)
                area2 = (ex_x2 - ex_x1) * (ex_y2 - ex_y1)
                union = area1 + area2 - inter
                if union > 0 and (inter / union) > 0.45:
                    is_dup = True
                    break
        if not is_dup:
            dedup.append(b)

    for b in dedup:
        x1, y1, x2, y2 = b
        xc = float(((x1 + x2) / 2.0) / w)
        yc = float(((y1 + y2) / 2.0) / h)
        bw = float((x2 - x1) / w)
        bh = float((y2 - y1) / h)
        xc = max(0.0, min(1.0, xc))
        yc = max(0.0, min(1.0, yc))
        bw = max(0.0, min(1.0, bw))
        bh = max(0.0, min(1.0, bh))
        boxes.append(f"{target_class_id} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")

    return boxes

def get_yolo_boxes_mixed(frame, mode="mixed_kt"):
    h, w = frame.shape[:2]
    dets = live_det.detect(frame)
    boxes = []
    for d in dets:
        x1, y1, x2, y2 = d.bbox
        if (x2 - x1) < 20 or (y2 - y1) < 20:
            continue

        cid = None
        if mode == "mixed_kt":
            # Classify as Koi or Tilapia
            if d.label == "Koi":
                cid = CLASS_TO_ID["Koi"]
            elif d.label == "Tilapia":
                cid = CLASS_TO_ID["Tilapia"]
            else:
                # If unknown in K&T, check color / aspect ratio:
                # Red/pink fish or elongated silver -> Tilapia
                # Large patterned or orange -> Koi
                crop = frame[max(0, int(y1)):min(h, int(y2)), max(0, int(x1)):min(w, int(x2))]
                if crop.size > 0:
                    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
                    red_mask = (hsv[:, :, 0] < 15) | (hsv[:, :, 0] > 165)
                    sat_mask = hsv[:, :, 1] > 60
                    if (red_mask & sat_mask).mean() > 0.10:
                        cid = CLASS_TO_ID["Koi"]
                    else:
                        cid = CLASS_TO_ID["Tilapia"]
                else:
                    cid = CLASS_TO_ID["Tilapia"]
        elif mode == "mixed_tc":
            # Classify as Tilapia or Catfish
            if d.label == "Catfish":
                cid = CLASS_TO_ID["Catfish"]
            else:
                cid = CLASS_TO_ID["Tilapia"]

        if cid is not None:
            xc = float(((x1 + x2) / 2.0) / w)
            yc = float(((y1 + y2) / 2.0) / h)
            bw = float((x2 - x1) / w)
            bh = float((y2 - y1) / h)
            xc = max(0.0, min(1.0, xc))
            yc = max(0.0, min(1.0, yc))
            bw = max(0.0, min(1.0, bw))
            bh = max(0.0, min(1.0, bh))
            boxes.append(f"{cid} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")

    return boxes

total_new_extracted = 0
total_new_boxes = 0

for v_path, mode, num_frames in new_videos:
    if not os.path.isfile(v_path):
        print(f"[WARN] Video '{v_path}' not found, skipping.")
        continue

    v_base = os.path.splitext(os.path.basename(v_path))[0].replace(" ", "_")
    cap = cv2.VideoCapture(v_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        cap.release()
        continue

    step = max(1, total_frames // num_frames)
    sample_indices = set(range(step // 2, total_frames, step)[:num_frames])

    print(f"Processing '{v_path}' (mode={mode}, {len(sample_indices)} frames)...")
    frame_idx = 0
    vid_extracted = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret or frame is None:
            break

        if frame_idx in sample_indices:
            if mode in ["Koi", "Tilapia", "Catfish", "Snakehead"]:
                cid = CLASS_TO_ID[mode]
                boxes = get_yolo_boxes_single_species(frame, cid)
            else:
                boxes = get_yolo_boxes_mixed(frame, mode)

            if boxes:
                split = "train" if random.random() < 0.80 else "val"
                img_name = f"{v_base}_f{frame_idx:04d}.jpg"
                lbl_name = f"{v_base}_f{frame_idx:04d}.txt"

                img_path = os.path.join(DST_DATASET, "images", split, img_name)
                lbl_path = os.path.join(DST_DATASET, "labels", split, lbl_name)

                cv2.imwrite(img_path, frame, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
                with open(lbl_path, "w", encoding="utf-8") as f:
                    f.write("\n".join(boxes) + "\n")

                vid_extracted += 1
                total_new_extracted += 1
                total_new_boxes += len(boxes)

        frame_idx += 1

    cap.release()
    print(f"  -> Extracted {vid_extracted} frames from '{v_path}'")

# Generate data.yaml
abs_dataset_dir = os.path.abspath(DST_DATASET).replace("\\", "/")
data_yaml = {
    "path": abs_dataset_dir,
    "train": "images/train",
    "val": "images/val",
    "names": {idx: name for idx, name in enumerate(TARGET_CLASSES)},
}

yaml_path = os.path.join(DST_DATASET, "data.yaml")
with open(yaml_path, "w", encoding="utf-8") as yf:
    yaml.dump(data_yaml, yf, default_flow_style=False, sort_keys=False)

train_count = len(os.listdir(os.path.join(DST_DATASET, "images", "train")))
val_count = len(os.listdir(os.path.join(DST_DATASET, "images", "val")))

print("\n" + "=" * 70)
print("MERGED DATASET READY!")
print("=" * 70)
print(f"Dataset Root   : {abs_dataset_dir}")
print(f"Total Images   : {train_count + val_count} (Train: {train_count}, Val: {val_count})")
print(f"Newly Added    : {total_new_extracted} frames, {total_new_boxes} bounding boxes")
print(f"YAML Config    : {yaml_path}")
print("=" * 70)
