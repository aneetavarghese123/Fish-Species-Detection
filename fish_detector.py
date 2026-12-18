"""
fish_detector.py
================
Modular detector class encapsulating model loading, inference, and open-set
classification logic for fish species detection.

Supports Ultralytics YOLO (.pt) and ONNX (.onnx) formats.
"""

from __future__ import annotations

import os
import time
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union

import cv2
import numpy as np
import torch
from ultralytics import YOLO


@dataclass
class FishDetection:
    """Represents an individual fish detection result."""
    bbox: Tuple[int, int, int, int]  # (x1, y1, x2, y2)
    class_id: int                    # Model raw predicted class index
    raw_label: str                   # Raw class label predicted by the model
    label: str                       # Final resolved label (species name or "Unknown")
    confidence: float                # Detection confidence score [0.0, 1.0]
    is_unknown: bool                 # True if classified as "Unknown", False if known species
    track_id: Optional[int] = None   # Persistent tracking ID across frames (if tracking enabled)


class FishDetector:
    """
    Production-grade Fish Detector and Species Classifier with open-set fallback.

    Parameters
    ----------
    weights_path : str
        Path to pre-trained YOLO weights (.pt or .onnx).
    conf_threshold : float
        Detection confidence threshold for YOLO proposals (default: 0.40).
    unknown_threshold : float
        Confidence threshold below which any detection is categorized as "Unknown" (default: 0.50).
    known_classes : Optional[Union[Dict[int, str], Sequence[str]]]
        Dictionary mapping class_id -> species name, or list of recognized species names.
        If None, automatically inferred from model metadata (model.names).
    device : Optional[str]
        Compute device ('cuda', 'cuda:0', 'cpu', or 'auto'). If 'auto' or None,
        automatically chooses CUDA if available, else CPU.
    """

    # Palette definition (BGR format)
    COLOR_KNOWN_DEFAULT: Tuple[int, int, int] = (46, 204, 113)    # Vibrant Emerald Green
    COLOR_UNKNOWN: Tuple[int, int, int] = (0, 69, 255)            # Vibrant Orange-Red
    COLOR_TEXT_WHITE: Tuple[int, int, int] = (255, 255, 255)
    COLOR_TEXT_DARK: Tuple[int, int, int] = (25, 25, 25)

    # Distinct vibrant colors for known classes (BGR)
    CLASS_PALETTE: List[Tuple[int, int, int]] = [
        (46, 204, 113),   # Emerald
        (255, 170, 0),    # Cyan-Blue
        (0, 200, 230),    # Vibrant Yellow-Gold
        (235, 130, 60),   # Sky Blue
        (180, 105, 255),  # Soft Purple
        (50, 215, 180),   # Aquamarine
        (255, 105, 180),  # Rose Pink
        (100, 230, 70),   # Lime
        (255, 215, 0),    # Golden
        (200, 160, 40),   # Azure
    ]

    # Taxonomic family clusters for fine-grained hybrid mapping
    CATFISH_SPECIES: Set[str] = {
        "shing", "Magur", "Pangas", "Tengra", "boyal", "ayer", "Pabda", "Batashi", "Kayakanta", "Kajuli"
    }
    SNAKEHEAD_SPECIES: Set[str] = {"Shol", "Taki"}
    TILAPIA_SPECIES: Set[str] = {"Telapia", "Sorputi"}
    CARP_SPECIES: Set[str] = {"Rui", "Mrigel", "katol", "kalbaus", "Koi"}

    def __init__(
        self,
        weights_path: str = "yolo11x_bengal_best.pt",
        conf_threshold: float = 0.40,
        unknown_threshold: float = 0.50,
        known_classes: Optional[Union[Dict[int, str], Sequence[str]]] = None,
        device: Optional[str] = None,
        model_type: str = "auto",
        world_classes: Optional[Sequence[str]] = None,
    ) -> None:
        self.weights_path = weights_path
        self.conf_threshold = float(conf_threshold)
        self.unknown_threshold = float(unknown_threshold)
        self.model_type = model_type.lower()

        # Resolve compute device
        if device is None or device.lower() in ("auto", "default"):
            self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device.lower()

        # Validate weights existence
        if not os.path.isfile(self.weights_path):
            raise FileNotFoundError(
                f"Model weights not found at '{os.path.abspath(self.weights_path)}'. "
                "Please verify the file path."
            )

        # Detect model execution mode
        self.is_hybrid_model = (self.model_type == "hybrid")
        self.is_world_model = (
            self.model_type == "world"
            or (self.model_type == "auto" and "world" in os.path.basename(self.weights_path).lower())
        )

        if self.is_hybrid_model:
            # Stage 1: High-recall underwater localizer (YOLO-World)
            world_weights = "yolov8s-world.pt"
            if not os.path.isfile(world_weights):
                world_weights = "yolov8s-world.pt"
            self.stage1_model = YOLO(world_weights, task="detect")
            self.stage1_classes = ["colored carp", "fish", "koi fish"]
            self.stage1_model.set_classes(self.stage1_classes)

            # Stage 2: Specialized fine-grained species classifier
            self.stage2_model = YOLO(self.weights_path, task="detect")
            self.model = self.stage2_model
            self.model_names: Dict[int, str] = {
                int(k): str(v) for k, v in self.stage2_model.names.items()
            }
            self.known_classes: Dict[int, str] = dict(self.model_names)
            self.world_classes = []
        elif self.is_world_model:
            # Load standalone YOLO-World model
            self.model = YOLO(self.weights_path, task="detect")
            if world_classes is None:
                self.world_classes = ["colored carp", "fish", "koi fish", "snakehead fish", "catfish", "tilapia"]
            elif isinstance(world_classes, str):
                self.world_classes = [c.strip() for c in world_classes.split(",") if c.strip()]
            else:
                self.world_classes = list(world_classes)

            self.model.set_classes(self.world_classes)
            self.model_names: Dict[int, str] = {
                idx: name for idx, name in enumerate(self.world_classes)
            }
            self.known_classes: Dict[int, str] = dict(self.model_names)
        else:
            # Standard custom model
            self.model = YOLO(self.weights_path, task="detect")
            self.world_classes = []
            self.model_names: Dict[int, str] = {
                int(k): str(v) for k, v in self.model.names.items()
            }
            self.known_classes: Dict[int, str] = self._configure_known_classes(known_classes)

        # Persistent Multi-Object Tracking State (ByteTrack & Spatial Census)
        self.track_history: Dict[int, deque] = defaultdict(lambda: deque(maxlen=35))
        self.track_species_votes: Dict[int, Counter] = defaultdict(Counter)
        self.track_conf_max: Dict[int, float] = defaultdict(float)
        self.track_first_seen: Dict[int, int] = {}
        self.track_last_seen: Dict[int, int] = {}
        self.current_frame_idx: int = 0
        self._next_spatial_id: int = 1
        self._spatial_centroids: Dict[int, Tuple[int, int]] = {}

        # Track Re-ID & Stabilization Memory to prevent duplicate / fragmented track IDs
        self.raw_to_canonical: Dict[int, int] = {}
        self.canonical_tracks: Dict[int, Dict[str, Any]] = {}
        self.next_canonical_id: int = 1
        self.max_lost_frames: int = 90  # frames to retain lost fish for re-association (~3s)
        self.max_reid_dist: float = 220.0  # max pixel distance for fish re-identification
        self.min_confirmed_frames: int = 3  # filter out transient 1-2 frame false positives

    def reset_tracker(self) -> None:
        """Resets all persistent tracking and inventory memory."""
        self.track_history.clear()
        self.track_species_votes.clear()
        self.track_conf_max.clear()
        self.track_first_seen.clear()
        self.track_last_seen.clear()
        self.current_frame_idx = 0
        self._next_spatial_id = 1
        self._spatial_centroids.clear()
        self.raw_to_canonical.clear()
        self.canonical_tracks.clear()
        self.next_canonical_id = 1

        # Cleanly reset Ultralytics internal ByteTracker state
        for m in [self.model, getattr(self, "stage1_model", None)]:
            if m is not None and hasattr(m, "predictor") and m.predictor is not None:
                for t in getattr(m.predictor, "trackers", []):
                    if hasattr(t, "reset"):
                        try:
                            t.reset()
                        except Exception:
                            pass


    def _configure_known_classes(
        self, known_classes: Optional[Union[Dict[int, str], Sequence[str]]]
    ) -> Dict[int, str]:
        """Normalize and configure the known classes registry."""
        if known_classes is None:
            return dict(self.model_names)

        if isinstance(known_classes, dict):
            return {int(k): str(v) for k, v in known_classes.items()}

        if isinstance(known_classes, (list, tuple, set)):
            # Subset matching by name against model.names
            allowed_names = {str(name).strip().lower() for name in known_classes}
            filtered = {
                idx: name
                for idx, name in self.model_names.items()
                if name.lower() in allowed_names
            }
            return filtered

        raise TypeError(
            f"Unsupported type for known_classes: {type(known_classes)}. "
            "Must be None, Dict[int, str], or Sequence[str]."
        )

    def classify_detection(self, class_id: int, confidence: float) -> Tuple[str, bool]:
        """
        Classifies a detection using open-set fallback logic.

        Decision Rules:
        1. If class_id is not in known_classes -> map strictly to "Unknown".
        2. If confidence is below unknown_threshold -> map strictly to "Unknown".
        3. Otherwise, map to the identified known species name.

        Returns
        -------
        Tuple[str, bool] : (final_label, is_unknown)
        """
        if class_id not in self.known_classes:
            return "Unknown", True

        if confidence < self.unknown_threshold:
            return "Unknown", True

        return self.known_classes[class_id], False

    def _assign_spatial_ids(self, detections: List[FishDetection]) -> None:
        """
        Maintains persistent fish IDs and manifest census using spatial proximity matching
        when ByteTrack is disabled or when detections lack a tracker ID, ensuring unique
        fish manifest data is always computed and populated.
        """
        if not detections:
            return

        used_ids = set()
        for det in detections:
            if det.track_id is not None:
                continue

            x1, y1, x2, y2 = det.bbox
            cx = int((x1 + x2) / 2)
            cy = int((y1 + y2) / 2)
            best_id = None
            min_dist = float("inf")

            # Check existing active centroids seen in recent frames
            for tid, (px, py) in self._spatial_centroids.items():
                if tid in used_ids:
                    continue
                # If seen within last 45 frames
                if self.current_frame_idx - self.track_last_seen.get(tid, 0) <= 45:
                    dist = ((cx - px) ** 2 + (cy - py) ** 2) ** 0.5
                    if dist < 140 and dist < min_dist:
                        min_dist = dist
                        best_id = tid

            if best_id is None:
                best_id = self._next_spatial_id
                self._next_spatial_id += 1
                self.track_first_seen[best_id] = self.current_frame_idx

            used_ids.add(best_id)
            det.track_id = best_id
            self._spatial_centroids[best_id] = (cx, cy)
            self.track_history[best_id].append((cx, cy))
            self.track_species_votes[best_id][det.label] += 1
            self.track_conf_max[best_id] = max(self.track_conf_max[best_id], det.confidence)
            self.track_last_seen[best_id] = self.current_frame_idx

            # Temporal species smoothing
            votes = self.track_species_votes[best_id]
            top_vote, count = votes.most_common(1)[0]
            if count >= 2 and top_vote != "Unknown":
                det.label = top_vote
                det.is_unknown = False

    def detect(self, frame: np.ndarray) -> List[FishDetection]:
        """
        Performs detection and open-set classification on a single video frame.

        Parameters
        ----------
        frame : np.ndarray
            BGR image frame from OpenCV.

        Returns
        -------
        List[FishDetection]
            List of detected fish entities with resolved open-set labels.
        """
        if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
            return []

        if self.is_hybrid_model:
            return self._detect_hybrid(frame)

        h, w = frame.shape[:2]

        # Run inference through YOLO
        results = self.model.predict(
            source=frame,
            conf=self.conf_threshold,
            device=self.device,
            verbose=False,
        )

        detections: List[FishDetection] = []
        if not results:
            return detections

        result = results[0]
        if result.boxes is None or len(result.boxes) == 0:
            return detections

        boxes_xyxy = result.boxes.xyxy.cpu().numpy()
        confidences = result.boxes.conf.cpu().numpy()
        class_ids = result.boxes.cls.cpu().numpy().astype(int)

        for bbox_arr, conf, cls_id in zip(boxes_xyxy, confidences, class_ids):
            # Clip bounding box coordinates to frame boundaries
            x1 = max(0, min(int(round(bbox_arr[0])), w - 1))
            y1 = max(0, min(int(round(bbox_arr[1])), h - 1))
            x2 = max(0, min(int(round(bbox_arr[2])), w - 1))
            y2 = max(0, min(int(round(bbox_arr[3])), h - 1))

            conf_val = float(conf)
            cls_id_val = int(cls_id)
            raw_label = self.model_names.get(cls_id_val, f"Class_{cls_id_val}")

            # Apply open-set fallback logic
            final_label, is_unknown = self.classify_detection(cls_id_val, conf_val)

            detections.append(
                FishDetection(
                    bbox=(x1, y1, x2, y2),
                    class_id=cls_id_val,
                    raw_label=raw_label,
                    label=final_label,
                    confidence=conf_val,
                    is_unknown=is_unknown,
                )
            )

        self.current_frame_idx += 1
        return detections

    def detect_and_track(self, frame: np.ndarray, persist: bool = True) -> List[FishDetection]:
        """
        Performs persistent multi-object tracking (ByteTrack) and species classification.
        Assigns persistent IDs (e.g. Fish #1, Fish #2), records motion trajectories,
        and stabilizes species identification across temporal frames.
        """
        if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
            return []

        self.current_frame_idx += 1
        h, w = frame.shape[:2]

        if self.is_hybrid_model:
            # Stage 1 with ByteTrack tracker
            results = self.stage1_model.track(
                source=frame,
                conf=self.conf_threshold,
                persist=persist,
                tracker="bytetrack.yaml",
                device=self.device,
                verbose=False,
            )
        else:
            results = self.model.track(
                source=frame,
                conf=self.conf_threshold,
                persist=persist,
                tracker="bytetrack.yaml",
                device=self.device,
                verbose=False,
            )

        detections: List[FishDetection] = []
        if not results or results[0].boxes is None or len(results[0].boxes) == 0:
            return detections

        res = results[0]
        boxes_xyxy = res.boxes.xyxy.cpu().numpy()
        confidences = res.boxes.conf.cpu().numpy()
        class_ids = res.boxes.cls.cpu().numpy().astype(int)
        track_ids = res.boxes.id.cpu().numpy().astype(int) if res.boxes.id is not None else [None] * len(boxes_xyxy)

        active_cids_this_frame = set()
        for bbox_arr, conf, cls_id, tid in zip(boxes_xyxy, confidences, class_ids, track_ids):
            x1 = max(0, min(int(round(bbox_arr[0])), w - 1))
            y1 = max(0, min(int(round(bbox_arr[1])), h - 1))
            x2 = max(0, min(int(round(bbox_arr[2])), w - 1))
            y2 = max(0, min(int(round(bbox_arr[3])), h - 1))

            conf_val = float(conf)
            cls_id_val = int(cls_id)
            raw_label = self.model_names.get(cls_id_val, f"Class_{cls_id_val}")
            final_label, is_unknown = self.classify_detection(cls_id_val, conf_val)

            cx = int((x1 + x2) / 2)
            cy = int((y1 + y2) / 2)
            bw = x2 - x1
            bh = y2 - y1
            area = max(bw * bh, 1)

            # Re-ID & Canonical Tracking ID Assignment
            raw_id_val = int(tid) if tid is not None else None
            cid = None

            # 1. Existing raw ID mapping
            if raw_id_val is not None and raw_id_val in self.raw_to_canonical:
                cand_cid = self.raw_to_canonical[raw_id_val]
                if cand_cid not in active_cids_this_frame:
                    cid = cand_cid

            # 2. If no mapping or collision, re-identify with recently lost fish
            if cid is None:
                best_cid = None
                min_dist = float("inf")
                for cand_cid, cinfo in self.canonical_tracks.items():
                    if cand_cid in active_cids_this_frame:
                        continue
                    lost_duration = self.current_frame_idx - cinfo.get("last_frame", 0)
                    if 1 <= lost_duration <= self.max_lost_frames:
                        dist = ((cx - cinfo["last_cx"]) ** 2 + (cy - cinfo["last_cy"]) ** 2) ** 0.5
                        cw = cinfo.get("last_w", bw)
                        ch = cinfo.get("last_h", bh)
                        c_area = max(cw * ch, 1)
                        ratio = area / c_area
                        if dist < self.max_reid_dist and dist < min_dist and 0.3 <= ratio <= 3.3:
                            min_dist = dist
                            best_cid = cand_cid

                if best_cid is not None:
                    cid = best_cid
                else:
                    cid = self.next_canonical_id
                    self.next_canonical_id += 1

                if raw_id_val is not None:
                    self.raw_to_canonical[raw_id_val] = cid

            active_cids_this_frame.add(cid)

            # Update canonical track state
            if cid not in self.canonical_tracks:
                self.canonical_tracks[cid] = {
                    "cid": cid,
                    "first_frame": self.current_frame_idx,
                    "hits": 0,
                }
            cinfo = self.canonical_tracks[cid]
            cinfo["last_cx"] = cx
            cinfo["last_cy"] = cy
            cinfo["last_w"] = bw
            cinfo["last_h"] = bh
            cinfo["last_frame"] = self.current_frame_idx
            cinfo["hits"] += 1

            # Record tracking trajectory & temporal stability
            self._spatial_centroids[cid] = (cx, cy)
            self.track_history[cid].append((cx, cy))
            self.track_species_votes[cid][final_label] += 1
            self.track_conf_max[cid] = max(self.track_conf_max[cid], conf_val)
            if cid not in self.track_first_seen:
                self.track_first_seen[cid] = self.current_frame_idx
            self.track_last_seen[cid] = self.current_frame_idx

            # Majority vote for temporal species smoothing
            top_vote, count = self.track_species_votes[cid].most_common(1)[0]
            if count >= 2 and top_vote != "Unknown":
                final_label = top_vote
                is_unknown = False

            detections.append(
                FishDetection(
                    bbox=(x1, y1, x2, y2),
                    class_id=cls_id_val,
                    raw_label=raw_label,
                    label=final_label,
                    confidence=conf_val,
                    is_unknown=is_unknown,
                    track_id=cid,
                )
            )

        return detections

    def get_unique_inventory(self) -> Dict[str, Any]:
        """
        Computes the unique fish census and species inventory across the entire video.
        Filters out transient noise blips (requires min_confirmed_frames) so that
        the true unique individuals are counted and repeated fish are tracked under stable IDs.
        """
        confirmed_cids = [
            cid for cid, cinfo in self.canonical_tracks.items()
            if cinfo.get("hits", 0) >= self.min_confirmed_frames
        ]
        if not confirmed_cids and self.canonical_tracks:
            confirmed_cids = list(self.canonical_tracks.keys())

        total_unique = len(confirmed_cids)
        species_counts: Dict[str, int] = Counter()
        manifest: List[Dict[str, Any]] = []

        # Sort by most recently seen frame descending, then total frames seen descending
        sorted_cids = sorted(
            confirmed_cids,
            key=lambda cid: (self.track_last_seen.get(cid, 0), sum(self.track_species_votes[cid].values())),
            reverse=True,
        )

        for cid in sorted_cids:
            votes = self.track_species_votes[cid]
            top_species = votes.most_common(1)[0][0] if votes else "Unknown"
            species_counts[top_species] += 1
            manifest.append({
                "track_id": cid,
                "species": top_species,
                "max_confidence": round(float(self.track_conf_max[cid]), 3),
                "total_frames": sum(votes.values()),
                "first_frame": self.track_first_seen.get(cid, 0),
                "last_frame": self.track_last_seen.get(cid, 0),
            })

        return {
            "total_unique_fish": total_unique,
            "species_breakdown": dict(species_counts),
            "manifest": manifest,
        }


    def _detect_hybrid(self, frame: np.ndarray) -> List[FishDetection]:
        """High-recall stage-1 proposal generation + stage-2 species classification cascade."""
        h, w = frame.shape[:2]

        # Stage 1: Fast underwater proposal generation
        results1 = self.stage1_model.predict(
            source=frame,
            conf=self.conf_threshold,
            device=self.device,
            verbose=False,
        )

        detections: List[FishDetection] = []
        if not results1 or results1[0].boxes is None or len(results1[0].boxes) == 0:
            return detections

        res1 = results1[0]
        boxes_xyxy = res1.boxes.xyxy.cpu().numpy()
        confidences1 = res1.boxes.conf.cpu().numpy()
        class_ids1 = res1.boxes.cls.cpu().numpy().astype(int)

        for bbox_arr, s1_conf, s1_cls in zip(boxes_xyxy, confidences1, class_ids1):
            x1 = max(0, min(int(round(bbox_arr[0])), w - 1))
            y1 = max(0, min(int(round(bbox_arr[1])), h - 1))
            x2 = max(0, min(int(round(bbox_arr[2])), w - 1))
            y2 = max(0, min(int(round(bbox_arr[3])), h - 1))

            if (x2 - x1) < 12 or (y2 - y1) < 12:
                continue

            s1_label = self.stage1_classes[s1_cls] if s1_cls < len(self.stage1_classes) else "fish"
            s1_conf_val = float(s1_conf)

            # Crop detected fish with 12% context padding
            pad_x = int((x2 - x1) * 0.12)
            pad_y = int((y2 - y1) * 0.12)
            cx1 = max(0, x1 - pad_x)
            cy1 = max(0, y1 - pad_y)
            cx2 = min(w, x2 + pad_x)
            cy2 = min(h, y2 + pad_y)
            crop = frame[cy1:cy2, cx1:cx2]

            s2_species: Optional[str] = None
            s2_conf: float = 0.0
            s2_cls_id: int = -1

            # Stage 2: Fine-grained species classification
            if crop.size > 0:
                results2 = self.stage2_model.predict(
                    source=crop,
                    conf=0.08,
                    device=self.device,
                    verbose=False,
                )
                if results2 and results2[0].boxes is not None and len(results2[0].boxes) > 0:
                    best_box = max(results2[0].boxes, key=lambda b: float(b.conf))
                    s2_conf = float(best_box.conf)
                    s2_cls_id = int(best_box.cls)
                    s2_species = self.stage2_model.names.get(s2_cls_id, "")

            # Resolve species using taxonomy mapper
            final_label, final_conf, is_unknown = self._resolve_hybrid_label(
                s1_label=s1_label,
                s1_conf=s1_conf_val,
                s2_species=s2_species,
                s2_conf=s2_conf,
            )

            detections.append(
                FishDetection(
                    bbox=(int(x1), int(y1), int(x2), int(y2)),
                    class_id=int(s2_cls_id if s2_cls_id >= 0 else s1_cls),
                    raw_label=str(s2_species if s2_species else s1_label),
                    label=str(final_label),
                    confidence=float(final_conf),
                    is_unknown=bool(is_unknown),
                )
            )

        self.current_frame_idx += 1
        return detections

    def _resolve_hybrid_label(
        self, s1_label: str, s1_conf: float, s2_species: Optional[str], s2_conf: float
    ) -> Tuple[str, float, bool]:
        """Resolves taxonomic identity by fusing Stage 1 proposals with Stage 2 classifications."""
        # 1. Check Stage 2 species predictions against biological families
        if s2_species:
            if s2_species in self.CATFISH_SPECIES and s2_conf >= 0.16:
                return f"Catfish ({s2_species})", max(s1_conf, s2_conf), False
            if s2_species in self.SNAKEHEAD_SPECIES and s2_conf >= 0.15:
                return f"Snakehead ({s2_species})", max(s1_conf, s2_conf), False
            if s2_species in self.TILAPIA_SPECIES and s2_conf >= 0.16:
                return f"Tilapia ({s2_species})", max(s1_conf, s2_conf), False
            if s2_species in self.CARP_SPECIES and s2_conf >= 0.18:
                return f"Koi / Carp ({s2_species})", max(s1_conf, s2_conf), False
            if s2_conf >= 0.65:
                return s2_species, s2_conf, False

        # 2. Stage 1 specific proposals (e.g. colored carp / koi fish -> Koi)
        if s1_label in ("colored carp", "koi fish") and s1_conf >= 0.22:
            return f"Koi ({s1_label.title()})", s1_conf, False

        # 3. Fallback to generic Fish or Unknown based on confidence
        if s1_conf >= self.unknown_threshold:
            return s1_label.title(), s1_conf, False

        return "Unknown", s1_conf, True

    def get_color_for_detection(self, detection: FishDetection) -> Tuple[int, int, int]:
        """Returns BGR color based on known vs unknown status and class ID."""
        if detection.is_unknown:
            return self.COLOR_UNKNOWN
        # Distinct consistent vibrant color per known class
        idx = detection.class_id % len(self.CLASS_PALETTE)
        return self.CLASS_PALETTE[idx]

    def annotate_frame(
        self,
        frame: np.ndarray,
        detections: List[FishDetection],
        fps: float = 0.0,
        show_hud: bool = True,
        line_thickness: int = 2,
        draw_trails: bool = True,
        show_track_ids: bool = True,
    ) -> np.ndarray:
        """
        Draws clean visual annotations on the frame:
        - Vibrant bounding boxes with subtle corner brackets.
        - Background text badges: [Species Name] [Confidence %] (and [ID] if show_track_ids is True).
        - Real-time HUD overlay on top-left corner (processing FPS and fish counts).

        Parameters
        ----------
        frame : np.ndarray
            Input BGR frame.
        detections : List[FishDetection]
            Detected fish entities.
        fps : float
            Current processing frames per second.
        show_hud : bool
            Whether to render the top-left HUD statistics overlay.
        line_thickness : int
            Bounding box line thickness (default: 2).
        draw_trails : bool
            Whether to render swimming path trajectory lines.
        show_track_ids : bool
            Whether persistent tracking IDs are displayed on bounding boxes.

        Returns
        -------
        np.ndarray
            Annotated frame.
        """
        annotated = frame.copy()
        h, w = annotated.shape[:2]

        num_known = 0
        num_unknown = 0

        # Draw detections
        for det in detections:
            if det.is_unknown:
                num_unknown += 1
            else:
                num_known += 1

            x1, y1, x2, y2 = det.bbox
            color = self.get_color_for_detection(det)

            # 1. Draw swimming motion trajectory trails (ByteTrack)
            if draw_trails and show_track_ids and det.track_id is not None and det.track_id in self.track_history:
                trail_points = list(self.track_history[det.track_id])
                if len(trail_points) > 1:
                    for p_idx in range(1, len(trail_points)):
                        pt1 = trail_points[p_idx - 1]
                        pt2 = trail_points[p_idx]
                        # Gradual fade / taper along trajectory history
                        alpha = float(p_idx) / len(trail_points)
                        trail_thick = max(1, int(round(line_thickness * alpha * 1.5)))
                        # Blend trail color toward cyan glow
                        cv2.line(annotated, pt1, pt2, color, thickness=trail_thick, lineType=cv2.LINE_AA)
                    # Glowing centroid dot
                    cv2.circle(annotated, trail_points[-1], 4, (255, 255, 255), -1, lineType=cv2.LINE_AA)

            # 2. Draw main bounding box
            cv2.rectangle(
                annotated,
                (x1, y1),
                (x2, y2),
                color,
                thickness=line_thickness,
                lineType=cv2.LINE_AA,
            )

            # 3. Draw subtle corner accents for modern aesthetic
            box_w = x2 - x1
            box_h = y2 - y1
            corner_len = max(6, min(int(min(box_w, box_h) * 0.20), 20))
            accent_thickness = max(line_thickness + 1, 3)

            # Top-left corner
            cv2.line(annotated, (x1, y1), (x1 + corner_len, y1), color, accent_thickness)
            cv2.line(annotated, (x1, y1), (x1, y1 + corner_len), color, accent_thickness)
            # Top-right corner
            cv2.line(annotated, (x2, y1), (x2 - corner_len, y1), color, accent_thickness)
            cv2.line(annotated, (x2, y1), (x2, y1 + corner_len), color, accent_thickness)
            # Bottom-left corner
            cv2.line(annotated, (x1, y2), (x1 + corner_len, y2), color, accent_thickness)
            cv2.line(annotated, (x1, y2), (x1, y2 - corner_len), color, accent_thickness)
            # Bottom-right corner
            cv2.line(annotated, (x2, y2), (x2 - corner_len, y2), color, accent_thickness)
            cv2.line(annotated, (x2, y2), (x2, y2 - corner_len), color, accent_thickness)

            # 4. Draw Background Text Badge: [ID] [Species Name] [Confidence %]
            if show_track_ids and det.track_id is not None:
                badge_text = f"#{det.track_id} {det.label} {det.confidence:.2f}"
            else:
                badge_text = f"{det.label} {det.confidence:.2f}"
            font_face = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.55
            font_thickness = 1

            (text_w, text_h), baseline = cv2.getTextSize(
                badge_text, font_face, font_scale, font_thickness
            )

            pad_x = 7
            pad_y = 5
            badge_w = text_w + 2 * pad_x
            badge_h = text_h + 2 * pad_y + baseline

            # Place badge directly above bbox, or inside if too close to frame top
            badge_x1 = max(0, x1)
            if y1 - badge_h - 2 >= 0:
                badge_y1 = y1 - badge_h - 2
                badge_y2 = y1 - 2
            else:
                badge_y1 = y1 + 2
                badge_y2 = y1 + badge_h + 2

            badge_x2 = min(w - 1, badge_x1 + badge_w)
            badge_y1 = max(0, badge_y1)
            badge_y2 = min(h - 1, badge_y2)

            # Draw badge background
            cv2.rectangle(
                annotated,
                (badge_x1, badge_y1),
                (badge_x2, badge_y2),
                color,
                thickness=-1,
            )

            # Contrast text: dark text for bright backgrounds, white text for darker
            lum = 0.299 * color[2] + 0.587 * color[1] + 0.114 * color[0]
            text_color = self.COLOR_TEXT_DARK if lum > 175 else self.COLOR_TEXT_WHITE

            text_org_x = badge_x1 + pad_x
            text_org_y = badge_y1 + pad_y + text_h
            cv2.putText(
                annotated,
                badge_text,
                (text_org_x, text_org_y),
                font_face,
                font_scale,
                text_color,
                thickness=font_thickness,
                lineType=cv2.LINE_AA,
            )

        # 4. Draw Top-Left HUD Overlay
        if show_hud:
            annotated = self._render_hud_overlay(
                annotated,
                fps=fps,
                total_detected=len(detections),
                known_count=num_known,
                unknown_count=num_unknown,
                show_track_ids=show_track_ids,
                active_tracked=len([d for d in detections if d.track_id is not None]),
            )

        return annotated

    def _render_hud_overlay(
        self,
        img: np.ndarray,
        fps: float,
        total_detected: int,
        known_count: int,
        unknown_count: int,
        show_track_ids: bool = True,
        active_tracked: int = 0,
    ) -> np.ndarray:
        """Renders a sleek semi-transparent HUD statistics card in the top-left corner."""
        h, w = img.shape[:2]
        hud_w = min(320, int(w * 0.45))
        hud_h = 100
        hud_x1, hud_y1 = 16, 16
        hud_x2, hud_y2 = hud_x1 + hud_w, hud_y1 + hud_h

        # Extract ROI and blend dark tinted overlay
        roi = img[hud_y1:hud_y2, hud_x1:hud_x2]
        if roi.shape[0] > 0 and roi.shape[1] > 0:
            dark_panel = np.zeros_like(roi)
            cv2.addWeighted(dark_panel, 0.65, roi, 0.35, 0, roi)
            img[hud_y1:hud_y2, hud_x1:hud_x2] = roi

            # Card border and accent indicator
            cv2.rectangle(
                img,
                (hud_x1, hud_y1),
                (hud_x2, hud_y2),
                (60, 60, 60),
                1,
                lineType=cv2.LINE_AA,
            )
            # Emerald accent line on left of HUD card
            cv2.line(
                img,
                (hud_x1, hud_y1),
                (hud_x1, hud_y2),
                self.COLOR_KNOWN_DEFAULT,
                3,
                lineType=cv2.LINE_AA,
            )

            # Header
            cv2.putText(
                img,
                "FISH INFERENCE PIPELINE",
                (hud_x1 + 12, hud_y1 + 22),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (0, 220, 255),
                1,
                cv2.LINE_AA,
            )

            # FPS & Device line
            dev_str = self.device.upper()
            cv2.putText(
                img,
                f"FPS: {fps:5.1f}  |  Device: {dev_str}",
                (hud_x1 + 12, hud_y1 + 48),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (220, 220, 220),
                1,
                cv2.LINE_AA,
            )

            # Detections line
            if show_track_ids:
                stats_text = f"Fish Detected: {total_detected}  |  Tracked: {active_tracked}"
            else:
                stats_text = f"Fish Detected: {total_detected} (Detection Mode)"

            cv2.putText(
                img,
                stats_text,
                (hud_x1 + 12, hud_y1 + 76),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )

        return img

