"""
mock_test.py
============
Self-contained end-to-end verification script for the Fish Detection Pipeline.

Features:
1. Generates a synthetic 3-second aquatic video (640x480 @ 30 FPS, 90 frames)
   with animated swimming fish, floating bubbles, and underwater gradients.
2. Runs unit tests on the open-set fallback logic and visual annotation engine.
3. Executes the full video processing pipeline end-to-end.
4. Verifies frame ingestion, annotation drawing, and video export integrity.

Usage:
    python mock_test.py [--keep-artifacts]
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from typing import Tuple

import cv2
import numpy as np

from fish_detector import FishDetection, FishDetector
from pipeline import run_pipeline


def generate_synthetic_aquarium_video(
    output_path: str = "mock_fish_input.mp4",
    num_frames: int = 90,
    fps: float = 30.0,
    width: int = 640,
    height: int = 480,
) -> str:
    """
    Generates a 3-second synthetic underwater video with animated swimming
    fish entities, floating bubbles, and illumination gradients.
    """
    print(f"[1/3] Generating synthetic aquarium video: {output_path} ({num_frames} frames @ {fps} FPS)...")

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    if not writer.isOpened():
        fourcc = cv2.VideoWriter_fourcc(*"XVID")
        if not output_path.endswith(".avi"):
            output_path = os.path.splitext(output_path)[0] + ".avi"
        writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    # Pre-generate base vertical gradient (deep navy to turquoise water)
    base_gradient = np.zeros((height, width, 3), dtype=np.uint8)
    for y in range(height):
        # Gradient from top: (180, 100, 10) to bottom: (80, 30, 0) in BGR
        ratio = y / float(height)
        b = int(180 * (1.0 - ratio) + 80 * ratio)
        g = int(100 * (1.0 - ratio) + 30 * ratio)
        r = int(10 * (1.0 - ratio) + 2 * ratio)
        base_gradient[y, :] = (b, g, r)

    # Bubble particles (x, y, radius, speed)
    rng = np.random.RandomState(42)
    bubbles = [
        [rng.randint(20, width - 20), rng.randint(0, height), rng.randint(2, 6), rng.uniform(1.5, 3.5)]
        for _ in range(25)
    ]

    for frame_idx in range(num_frames):
        frame = base_gradient.copy()

        # 1. Update and draw bubbles
        for b in bubbles:
            b[1] -= b[3]  # Rise upward
            b[0] += math.sin(frame_idx * 0.1 + b[2]) * 0.8  # Slight wobble
            if b[1] < 0:
                b[1] = height + rng.randint(5, 20)
                b[0] = rng.randint(20, width - 20)

            bx, by, br = int(b[0]), int(b[1]), int(b[2])
            cv2.circle(frame, (bx, by), br, (230, 240, 255), 1, cv2.LINE_AA)
            cv2.circle(frame, (bx - 1, by - 1), max(1, br // 2), (255, 255, 255), -1, cv2.LINE_AA)

        # 2. Draw Fish 1: Swimming left to right (Silver / Orange Fish)
        t = frame_idx / float(num_frames)
        f1_x = int(-60 + (width + 120) * t)
        f1_y = int(160 + 35 * math.sin(2 * math.pi * t * 2.5))
        _draw_fish_entity(frame, f1_x, f1_y, scale=1.0, direction=1, body_color=(60, 140, 240))

        # 3. Draw Fish 2: Swimming right to left (Cyan / Blue Fish)
        f2_x = int(width + 60 - (width + 120) * t)
        f2_y = int(320 + 25 * math.cos(2 * math.pi * t * 3.0))
        _draw_fish_entity(frame, f2_x, f2_y, scale=0.85, direction=-1, body_color=(200, 180, 50))

        # 4. Draw Submerged Rock / OOD Object (simulates out-of-distribution entity)
        rock_x = int(width * 0.75)
        rock_y = int(height * 0.82)
        cv2.ellipse(frame, (rock_x, rock_y), (45, 25), 0, 0, 360, (50, 60, 70), -1, cv2.LINE_AA)
        cv2.ellipse(frame, (rock_x, rock_y), (45, 25), 0, 0, 360, (30, 40, 50), 2, cv2.LINE_AA)

        # Subtle frame counter watermark
        cv2.putText(
            frame,
            f"SYNTHETIC STREAM - FRAME {frame_idx + 1}/{num_frames}",
            (16, height - 16),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.40,
            (140, 160, 180),
            1,
            cv2.LINE_AA,
        )

        writer.write(frame)

    writer.release()
    print(f"Synthetic video successfully written: {output_path} ({os.path.getsize(output_path)} bytes)")
    return output_path


def _draw_fish_entity(
    frame: np.ndarray,
    cx: int,
    cy: int,
    scale: float,
    direction: int,
    body_color: Tuple[int, int, int],
) -> None:
    """Draws a synthetic fish silhouette with fins, tail, and eye."""
    h, w = frame.shape[:2]
    body_w = int(50 * scale)
    body_h = int(22 * scale)

    # 1. Tail fin (triangle behind body)
    tail_len = int(30 * scale)
    tail_h = int(24 * scale)
    tail_center_x = cx - (direction * (body_w + 2))

    pt_tail_tip = (tail_center_x - direction * tail_len, cy)
    pt_tail_top = (tail_center_x, cy - tail_h // 2)
    pt_tail_bot = (tail_center_x, cy + tail_h // 2)
    tail_pts = np.array([pt_tail_top, pt_tail_tip, pt_tail_bot], dtype=np.int32)
    cv2.fillPoly(frame, [tail_pts], body_color, lineType=cv2.LINE_AA)

    # 2. Body ellipse
    cv2.ellipse(frame, (cx, cy), (body_w, body_h), 0, 0, 360, body_color, -1, cv2.LINE_AA)
    # Darker outline
    outline_color = (max(0, body_color[0] - 40), max(0, body_color[1] - 40), max(0, body_color[2] - 40))
    cv2.ellipse(frame, (cx, cy), (body_w, body_h), 0, 0, 360, outline_color, 1, cv2.LINE_AA)

    # 3. Eye dot
    eye_x = cx + direction * int(body_w * 0.65)
    eye_y = cy - int(body_h * 0.25)
    cv2.circle(frame, (eye_x, eye_y), max(2, int(4 * scale)), (255, 255, 255), -1, cv2.LINE_AA)
    cv2.circle(frame, (eye_x, eye_y), max(1, int(2 * scale)), (0, 0, 0), -1, cv2.LINE_AA)


def test_detector_open_set_logic(weights_path: str = "yolo11x_bengal_best.pt") -> None:
    """Unit test for open-set fallback rules and annotation engine."""
    print("\n[2/3] Running FishDetector open-set unit tests...")

    detector = FishDetector(
        weights_path=weights_path,
        conf_threshold=0.40,
        unknown_threshold=0.50,
        device="cpu",  # Force CPU for rapid deterministic logic tests
    )

    # Verify model loaded class names
    assert len(detector.model_names) > 0, "Detector failed to extract model classes."
    print(f"  [PASS] Successfully extracted {len(detector.model_names)} classes from model.")

    # Rule 1: In-distribution class with confidence >= unknown_thresh (e.g. 0.85 >= 0.50)
    label, is_unknown = detector.classify_detection(class_id=0, confidence=0.85)
    expected_species = detector.model_names[0]
    assert label == expected_species, f"Expected '{expected_species}', got '{label}'"
    assert not is_unknown, "Expected is_unknown=False for high-confidence in-distribution class."
    print(f"  [PASS] Rule 1 Verified: Conf 0.85 for Class 0 -> '{label}' (is_unknown=False)")

    # Rule 2: In-distribution class with confidence < unknown_thresh (e.g. 0.45 < 0.50)
    label, is_unknown = detector.classify_detection(class_id=0, confidence=0.45)
    assert label == "Unknown", f"Expected 'Unknown' for conf < 0.50, got '{label}'"
    assert is_unknown, "Expected is_unknown=True for low-confidence detection."
    print(f"  [PASS] Rule 2 Verified: Conf 0.45 (< 0.50) for Class 0 -> 'Unknown' (is_unknown=True)")

    # Rule 3: Out-of-distribution class ID (e.g. 9999) even with high confidence (0.95)
    label, is_unknown = detector.classify_detection(class_id=9999, confidence=0.95)
    assert label == "Unknown", f"Expected 'Unknown' for out-of-range class ID, got '{label}'"
    assert is_unknown, "Expected is_unknown=True for out-of-range class ID."
    print(f"  [PASS] Rule 3 Verified: Conf 0.95 for Class 9999 -> 'Unknown' (is_unknown=True)")

    # Rule 4: Custom restricted known_classes subset
    allowed_classes = {0: "Batashi", 16: "Rui"}
    restricted_detector = FishDetector(
        weights_path=weights_path,
        conf_threshold=0.40,
        unknown_threshold=0.50,
        known_classes=allowed_classes,
        device="cpu",
    )
    # Class 6 ('Ilish') is in model.names but not in allowed_classes
    label, is_unknown = restricted_detector.classify_detection(class_id=6, confidence=0.90)
    assert label == "Unknown", f"Expected 'Unknown' for excluded class ID 6, got '{label}'"
    assert is_unknown, "Expected is_unknown=True for excluded class ID."
    print(f"  [PASS] Rule 4 Verified: Excluded Class 6 with Conf 0.90 -> 'Unknown' (is_unknown=True)")

    # Test visual annotation drawing on a dummy blank frame
    dummy_frame = np.full((480, 640, 3), 120, dtype=np.uint8)
    sample_detections = [
        FishDetection(
            bbox=(100, 100, 250, 200),
            class_id=0,
            raw_label="Batashi",
            label="Batashi",
            confidence=0.88,
            is_unknown=False,
        ),
        FishDetection(
            bbox=(300, 250, 420, 340),
            class_id=0,
            raw_label="Batashi",
            label="Unknown",
            confidence=0.42,
            is_unknown=True,
        ),
    ]

    annotated = detector.annotate_frame(
        dummy_frame, sample_detections, fps=45.2, show_hud=True
    )
    assert isinstance(annotated, np.ndarray), "Annotated frame is not a numpy array."
    assert annotated.shape == dummy_frame.shape, "Annotated frame shape mismatch."
    # Ensure drawing modified pixels
    assert not np.array_equal(annotated, dummy_frame), "Annotation drew no pixels."
    print("  [PASS] Visual Annotation Engine verified (bounding boxes, badges, HUD).")


def test_e2e_video_pipeline(
    input_video: str,
    output_video: str = "mock_fish_annotated.mp4",
    weights_path: str = "yolo11x_bengal_best.pt",
    metadata_json: str = "mock_detections.json",
) -> None:
    """Runs the full pipeline end-to-end and validates the generated video."""
    print(f"\n[3/3] Executing End-to-End Pipeline on '{input_video}'...")

    summary = run_pipeline(
        input_path=input_video,
        output_path=output_video,
        weights_path=weights_path,
        conf_threshold=0.30,
        unknown_threshold=0.50,
        device="auto",
        show=False,
        show_hud=True,
        line_thickness=2,
        save_json=metadata_json,
    )

    # 1. Verify output video existence and size
    assert os.path.isfile(output_video), f"Output video was not created: '{output_video}'"
    file_size = os.path.getsize(output_video)
    assert file_size > 1024, f"Output video is unexpectedly tiny: {file_size} bytes."
    print(f"  [PASS] Output video verified: {output_video} ({file_size / (1024*1024):.2f} MB)")

    # 2. Verify output video can be read back with cv2
    cap = cv2.VideoCapture(output_video)
    assert cap.isOpened(), "cv2.VideoCapture failed to open the exported output video."

    out_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    out_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out_fps = cap.get(cv2.CAP_PROP_FPS)
    out_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    assert out_w == 640 and out_h == 480, f"Dimension mismatch: expected 640x480, got {out_w}x{out_h}"
    assert out_frames == 90, f"Frame count mismatch: expected 90 frames, got {out_frames}"
    print(f"  [PASS] Exported stream properties match input: {out_w}x{out_h} @ {out_fps:.1f} FPS ({out_frames} frames)")

    # 3. Verify JSON metadata export
    assert os.path.isfile(metadata_json), f"Metadata JSON not found: '{metadata_json}'"
    with open(metadata_json, "r", encoding="utf-8") as f:
        meta = json.load(f)
    assert meta["total_frames"] == 90, "Metadata frame count mismatch."
    assert len(meta["frames"]) == 90, "Metadata frame records count mismatch."
    print(f"  [PASS] Detection metadata JSON verified ({len(meta['frames'])} frames recorded).")

    # 4. Verify summary statistics
    assert summary["total_frames_processed"] == 90, "Summary processed frame count mismatch."
    print(f"  [PASS] Pipeline summary verified: {summary['average_fps']:.1f} avg FPS.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Verification Suite for Fish Detection Pipeline")
    parser.add_argument(
        "--keep-artifacts",
        action="store_true",
        help="Keep generated mock test video and metadata files after test completes.",
    )
    parser.add_argument(
        "--weights",
        type=str,
        default="yolo11x_bengal_best.pt",
        help="Path to trained model weights.",
    )
    args = parser.parse_args()

    mock_input = "mock_fish_input.mp4"
    mock_output = "mock_fish_annotated.mp4"
    mock_json = "mock_detections.json"

    try:
        # Step 1: Create synthetic video
        generate_synthetic_aquarium_video(mock_input, num_frames=90, fps=30.0, width=640, height=480)

        # Step 2: Test open-set fallback logic
        test_detector_open_set_logic(weights_path=args.weights)

        # Step 3: Run end-to-end pipeline test
        test_e2e_video_pipeline(
            input_video=mock_input,
            output_video=mock_output,
            weights_path=args.weights,
            metadata_json=mock_json,
        )

        print("\n" + "=" * 60)
        print(" ALL VERIFICATION TESTS PASSED SUCCESSFULLY! ")
        print("=" * 60 + "\n")

    finally:
        if not args.keep_artifacts:
            print("Cleaning up temporary test artifacts...")
            for f in [mock_input, mock_output, mock_json]:
                if os.path.exists(f):
                    try:
                        os.remove(f)
                    except OSError:
                        pass
            print("Cleanup complete.")
        else:
            print(f"Artifacts retained:\n - {mock_input}\n - {mock_output}\n - {mock_json}")


if __name__ == "__main__":
    main()
