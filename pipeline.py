"""
pipeline.py
===========
Production-ready video inference pipeline for fish detection and species
classification using YOLO (.pt / .onnx) with open-set fallback.

Usage:
    python pipeline.py --input input_video.mp4 --output output_annotated.mp4
                       --weights yolo11x_bengal_best.pt --conf 0.40
                       --unknown-thresh 0.50
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional

import cv2
from tqdm import tqdm

from fish_detector import FishDetection, FishDetector


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Fish Detection and Species Classification Video Inference Pipeline",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Core required / common arguments
    parser.add_argument(
        "--input", "-i",
        type=str,
        required=True,
        help="Path to the input video file.",
    )
    parser.add_argument(
        "--output", "-o",
        type=str,
        default="output.mp4",
        help="Path to export the annotated output video file.",
    )
    parser.add_argument(
        "--weights", "-w",
        type=str,
        default="yolo11_live_fish_best.pt",
        help="Path to pre-trained model weights (.pt or .onnx).",
    )
    parser.add_argument(
        "--conf", "-c",
        type=float,
        default=0.15,
        help="Detection confidence threshold for YOLO proposals.",
    )
    parser.add_argument(
        "--unknown-thresh", "-u",
        type=float,
        default=0.35,
        help="Confidence threshold below which a detection is classified as 'Unknown'.",
    )
    parser.add_argument(
        "--device", "-d",
        type=str,
        default="auto",
        help="Compute device for inference ('auto', 'cuda', 'cuda:0', 'cpu').",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display live preview window while processing video.",
    )
    parser.add_argument(
        "--no-hud",
        action="store_true",
        help="Disable the top-left HUD overlay.",
    )
    parser.add_argument(
        "--line-thickness",
        type=int,
        default=2,
        help="Thickness of bounding box lines.",
    )
    parser.add_argument(
        "--save-json",
        type=str,
        default=None,
        help="Optional path to save frame-by-frame detection metadata to a JSON file.",
    )
    parser.add_argument(
        "--model-type",
        type=str,
        choices=["auto", "custom", "world", "hybrid"],
        default="auto",
        help="Model type: 'auto' (detect from weights name), 'custom' (Bengal .pt/.onnx), 'world' (YOLO-World), or 'hybrid' (Stage-1 localizer + Stage-2 Bengal species classifier).",
    )
    parser.add_argument(
        "--world-classes",
        type=str,
        default="fish,koi fish,snakehead fish,catfish,tilapia",
        help="Comma-separated target vocabulary when using YOLO-World model.",
    )
    parser.add_argument(
        "--track",
        action="store_true",
        help="Enable ByteTrack persistent multi-object tracking and unique fish counting.",
    )
    parser.add_argument(
        "--draw-trails",
        action="store_true",
        default=True,
        help="Render swimming path motion trails behind tracked fish.",
    )

    args = parser.parse_args()

    # If user specifies world model without changing weights, automatically use yolov8s-world.pt
    if args.model_type == "world" and args.weights == "yolo11x_bengal_best.pt":
        args.weights = "yolov8s-world.pt"

    return args


def init_video_writer(
    output_path: str, fps: float, width: int, height: int
) -> cv2.VideoWriter:
    """
    Initializes cv2.VideoWriter with automatic codec fallback:
    Tries 'mp4v' first, then 'avc1', then 'XVID'.
    """
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

    # Codecs to attempt in priority order
    codecs = [
        ("mp4v", ".mp4"),
        ("avc1", ".mp4"),
        ("XVID", ".avi"),
    ]

    for codec_str, ext in codecs:
        fourcc = cv2.VideoWriter_fourcc(*codec_str)
        target_path = output_path
        # If fallback requires .avi and user specified .mp4
        if codec_str == "XVID" and not output_path.lower().endswith(".avi"):
            target_path = os.path.splitext(output_path)[0] + ".avi"

        writer = cv2.VideoWriter(target_path, fourcc, fps, (width, height))
        if writer.isOpened():
            return writer

    raise RuntimeError(
        f"Failed to initialize VideoWriter for '{output_path}' with any supported codec."
    )


def run_pipeline(
    input_path: str,
    output_path: str = "output.mp4",
    weights_path: str = "yolo11x_bengal_best.pt",
    conf_threshold: float = 0.40,
    unknown_threshold: float = 0.50,
    device: str = "auto",
    show: bool = False,
    no_hud: bool = False,
    show_hud: Optional[bool] = None,
    line_thickness: int = 2,
    save_json: Optional[str] = None,
    model_type: str = "auto",
    world_classes: Optional[str] = None,
    track: bool = False,
    draw_trails: bool = True,
) -> Dict[str, Any]:
    """
    Executes the end-to-end video inference pipeline.

    Returns
    -------
    Dict[str, Any]
        Summary statistics dictionary of the completed run.
    """
    if not os.path.isfile(input_path):
        raise FileNotFoundError(f"Input video file not found: '{input_path}'")

    if show_hud is None:
        show_hud = not no_hud

    print(f"\n=======================================================")
    print(f" FISH INFERENCE PIPELINE")
    print(f"=======================================================")
    print(f" Input Video      : {os.path.abspath(input_path)}")
    print(f" Output Video     : {os.path.abspath(output_path)}")
    print(f" Model Weights    : {os.path.abspath(weights_path)}")
    print(f" Model Type       : {model_type}")
    print(f" Detection Conf   : {conf_threshold:.2f}")
    print(f" Unknown Thresh   : {unknown_threshold:.2f}")
    print(f" Compute Device   : {device}")
    print(f" Live Preview     : {'Enabled' if show else 'Disabled'}")
    print(f" HUD Overlay      : {'Enabled' if show_hud else 'Disabled'}")
    print(f" Tracking         : {'Enabled' if track else 'Disabled'}")
    print(f" Motion Trails    : {'Enabled' if draw_trails else 'Disabled'}")
    print(f"=======================================================\n")

    # 1. Initialize detector
    print("Loading model and initializing detector...")
    detector = FishDetector(
        weights_path=weights_path,
        conf_threshold=conf_threshold,
        unknown_threshold=unknown_threshold,
        device=device,
        model_type=model_type,
        world_classes=world_classes,
    )
    print(f"Model loaded successfully on {detector.device.upper()}.")
    print(f"Registered known classes: {len(detector.known_classes)}")

    # 2. Open input video capture
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open input video stream: '{input_path}'")

    src_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    src_fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if src_fps <= 0.0 or src_fps > 240.0:
        src_fps = 30.0  # Fallback default frame rate

    print(f"Stream Properties: {src_width}x{src_height} @ {src_fps:.2f} FPS | Total Frames: {total_frames}")

    # 3. Initialize video writer
    writer = init_video_writer(output_path, src_fps, src_width, src_height)

    # Tracking metrics
    processed_frames = 0
    total_detections_count = 0
    total_known_count = 0
    total_unknown_count = 0
    species_frequency: Dict[str, int] = {}
    json_metadata: List[Dict[str, Any]] = []

    # FPS smoothing (Exponential Moving Average)
    smoothed_fps = 0.0
    alpha = 0.15  # Smoothing factor

    start_wall_time = time.perf_counter()

    # 4. Processing loop with tqdm progress bar
    progress_bar = tqdm(
        total=total_frames if total_frames > 0 else None,
        desc="Processing Video",
        unit="frame",
        dynamic_ncols=True,
    )

    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                break

            t0 = time.perf_counter()

            # Run detection and open-set classification (with tracking if enabled)
            if track:
                detections: List[FishDetection] = detector.detect_and_track(frame, persist=True)
            else:
                detections: List[FishDetection] = detector.detect(frame)

            dt = time.perf_counter() - t0
            instant_fps = (1.0 / dt) if dt > 0 else 0.0
            if smoothed_fps == 0.0:
                smoothed_fps = instant_fps
            else:
                smoothed_fps = (alpha * instant_fps) + ((1.0 - alpha) * smoothed_fps)

            # Update detection statistics
            frame_known = 0
            frame_unknown = 0
            frame_records = []

            for det in detections:
                total_detections_count += 1
                species_frequency[det.label] = species_frequency.get(det.label, 0) + 1

                if det.is_unknown:
                    frame_unknown += 1
                    total_unknown_count += 1
                else:
                    frame_known += 1
                    total_known_count += 1

                if save_json:
                    frame_records.append({
                        "bbox": [int(x) for x in det.bbox],
                        "class_id": int(det.class_id),
                        "raw_label": str(det.raw_label),
                        "label": str(det.label),
                        "confidence": float(round(det.confidence, 4)),
                        "is_unknown": bool(det.is_unknown),
                    })

            if save_json:
                json_metadata.append({
                    "frame_index": processed_frames,
                    "timestamp_sec": round(processed_frames / src_fps, 4),
                    "detections": frame_records,
                })

            # Render annotations on frame
            annotated_frame = detector.annotate_frame(
                frame=frame,
                detections=detections,
                fps=smoothed_fps,
                show_hud=show_hud,
                line_thickness=line_thickness,
                draw_trails=draw_trails,
            )

            # Write frame to output video
            writer.write(annotated_frame)
            processed_frames += 1

            # Optional live preview
            if show:
                cv2.imshow("Fish Detection Pipeline", annotated_frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord("q")):  # ESC or 'q'
                    print("\nProcessing interrupted by user.")
                    break

            # Update CLI progress bar status
            progress_bar.set_postfix({
                "FPS": f"{smoothed_fps:4.1f}",
                "Fish": len(detections),
                "Known": frame_known,
                "Unknown": frame_unknown,
            })
            progress_bar.update(1)

    finally:
        progress_bar.close()
        cap.release()
        writer.release()
        if show:
            cv2.destroyAllWindows()

    total_wall_time = time.perf_counter() - start_wall_time
    avg_fps = (processed_frames / total_wall_time) if total_wall_time > 0 else 0.0

    # Save metadata JSON if requested
    if save_json:
        metadata_payload = {
            "video_source": os.path.abspath(input_path),
            "total_frames": processed_frames,
            "fps": round(src_fps, 2),
            "resolution": [src_width, src_height],
            "unique_inventory": detector.get_unique_inventory() if track else None,
            "frames": json_metadata,
        }
        os.makedirs(os.path.dirname(os.path.abspath(save_json)), exist_ok=True)
        with open(save_json, "w", encoding="utf-8") as jf:
            json.dump(metadata_payload, jf, indent=2)
        print(f"\nDetection metadata exported to: {save_json}")

    output_file_size = (
        os.path.getsize(output_path) if os.path.exists(output_path) else 0
    )

    summary = {
        "input_video": input_path,
        "output_video": output_path,
        "output_size_bytes": output_file_size,
        "total_frames_processed": processed_frames,
        "elapsed_seconds": round(total_wall_time, 2),
        "average_fps": round(avg_fps, 2),
        "total_detections": total_detections_count,
        "total_known_detections": total_known_count,
        "total_unknown_detections": total_unknown_count,
        "species_breakdown": species_frequency,
    }

    # Print summary table
    print(f"\n=======================================================")
    print(f" PIPELINE EXECUTION SUMMARY")
    print(f"=======================================================")
    print(f" Processed Frames : {processed_frames} / {total_frames}")
    print(f" Total Time       : {total_wall_time:.2f} s")
    print(f" Average Speed    : {avg_fps:.1f} FPS")
    print(f" Total Detections : {total_detections_count}")
    print(f"   - Known Fish   : {total_known_count}")
    print(f"   - Unknown Fish : {total_unknown_count}")
    if track:
        inv = detector.get_unique_inventory()
        print(f" Unique Fish Tracked: {inv['total_unique_fish']} individuals")
        if inv["species_breakdown"]:
            print(f" Unique Breakdown   : {inv['species_breakdown']}")
    print(f" Output Video     : {output_path} ({output_file_size / (1024*1024):.2f} MB)")
    if species_frequency:
        print(" Top Detected Species:")
        for sp, count in sorted(species_frequency.items(), key=lambda x: x[1], reverse=True)[:5]:
            print(f"   * {sp}: {count}")
    print(f"=======================================================\n")

    return summary


def main() -> None:
    """CLI entry point."""
    args = parse_args()
    try:
        run_pipeline(
            input_path=args.input,
            output_path=args.output,
            weights_path=args.weights,
            conf_threshold=args.conf,
            unknown_threshold=args.unknown_thresh,
            device=args.device,
            show=args.show,
            no_hud=args.no_hud,
            line_thickness=args.line_thickness,
            save_json=args.save_json,
            model_type=args.model_type,
            world_classes=args.world_classes,
            track=args.track,
            draw_trails=args.draw_trails,
        )
    except Exception as err:
        print(f"\n[ERROR] Pipeline failed: {err}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
