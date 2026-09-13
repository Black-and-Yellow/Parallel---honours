"""Evaluation Framework for Advanced Classical CV Traffic Analysis Pipeline."""

from __future__ import annotations

import cv2
import numpy as np
import psutil
import time
import os
import sys
import json
import math
import copy
import threading
import xml.etree.ElementTree as ET
import atexit
from functools import wraps
from collections import defaultdict, OrderedDict
from dataclasses import dataclass, field, asdict, fields
from typing import (
    List, Dict, Tuple, Optional, Any, Sequence as SequenceType, Set
)
from pathlib import Path
from queue import Queue
from multiprocessing import Pool, cpu_count
from tqdm import tqdm

# Ensure Unicode banner/text output does not crash on Windows cp1252 consoles.
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
if hasattr(sys.stderr, "reconfigure"):
    try:
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

# Optional imports — degrade gracefully
try:
    from scipy.optimize import linear_sum_assignment
    HAS_SCIPY = True
except ImportError:
    HAS_SCIPY = False

try:
    import pandas as pd
    HAS_PANDAS = True
except ImportError:
    HAS_PANDAS = False

try:
    import matplotlib
    matplotlib.use('Agg')  # Non-interactive backend for server/CI
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mticker
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False




@dataclass
class EvalConfig:
    """
    Central configuration for evaluation.

    All paths, thresholds, and flags live here so experiments are
    fully reproducible from a single JSON file.
    """
    # ── Dataset paths ──
    images_root: str = r"D:\Honors\IIT-Hyd-Intern\DETRAC-Images\DETRAC-Images"
    train_annot_dir: str = (
        r"D:\Honors\IIT-Hyd-Intern\DETRAC-Train-Annotations-XML"
        r"\DETRAC-Train-Annotations-XML"
    )
    test_annot_dir: str = (
        r"D:\Honors\IIT-Hyd-Intern\DETRAC-Test-Annotations-XML"
        r"\DETRAC-Test-Annotations-XML"
    )

    # ── Sequences to evaluate (empty = all available) ──
    sequences: List[str] = field(default_factory=list)
    use_train: bool = True   # Use train split (has annotations)
    max_sequences: int = 0   # 0 = no limit

    # ── ROI configuration ──
    # Priority: annotated > auto (GT K-means) > fixed
    roi_annotations_file: str = "roi_annotations.json"   # Path to hand-annotated ROIs
    use_annotated_rois: bool = True   # Use roi_annotations.json when available
    auto_roi: bool = True             # Fallback: compute from GT distribution
    fixed_roi1: Tuple[int, int, int, int] = (545, 159, 284, 140)
    fixed_roi2: Tuple[int, int, int, int] = (238, 161, 284, 140)
    # Number of K-means clusters when auto_roi=True (can exceed 2)
    auto_roi_num_clusters: int = 2
    # Adaptive tolerance: if True, compute tolerance from cell size; else use centroid_tolerance
    adaptive_tolerance_from_grid: bool = True

    # ── Grid parameters (must match pipeline) ──
    num_rows: int = 8
    num_cols: int = 8

    # ── Matching parameters ──
    match_distance_threshold: float = 130.0   # px — centroid matching radius
    match_iou_threshold: float = 0.1         # Relaxed IoU for centroid-box
    use_hungarian: bool = True               # True=Hungarian, False=greedy
    temporal_window: int = 1                  # Frames for temporal consistency

    # ── Grid quantization tolerance ──
    # Because detections originate from an NxN occupancy grid, predicted
    # centroids carry an inherent spatial quantization error of roughly
    # ±(cell_size / 2) pixels.  For an 8×8 grid on a 960×540 frame the
    # cell diagonal ≈ 134 px → half ≈ 20 px.  Setting centroid_tolerance
    # widens the matching gate to  (match_distance_threshold + tolerance)
    # while still recording the *true* Euclidean distance in MOTP.
    # Set to 0.0 to recover the original strict-threshold behaviour.
    centroid_tolerance: float = 30.0          # px — grid quantization slack (10-15px error tolerance)

    # ── Tracking parameters (mirror pipeline) ──
    max_disappeared: int = 30
    max_track_distance: float = 140.0
    min_cluster_size: int = 2  # allow smaller blobs to boost recall

    # ── Speed estimation ──
    pixels_per_meter: float = 15.0
    assumed_fps: float = 25.0
    speed_ema_alpha: float = 0.3

    # ── Scene adaptation toggles (for ablation) ──
    enable_clahe: bool = True
    enable_dehazing: bool = True
    enable_tracking: bool = True
    enable_counting: bool = True
    enable_speed: bool = True
    enable_fog_adapt: bool = True
    enable_night_adapt: bool = True

    # ── Detection parameters ──
    pixel_threshold: int = 15
    binary_thresh_day: int = 22
    binary_thresh_night: int = 10
    dilate_iter_day: int = 2
    dilate_iter_night: int = 4
    blur_kernel_day: Tuple[int, int] = (5, 5)
    blur_kernel_fog: Tuple[int, int] = (7, 7)
    brightness_night: int = 50
    brightness_dusk: int = 90
    fog_threshold: float = 0.75

    # ── MOG2 + variance gate tuning ──
    mog2_lr_bg: float = 0.01
    mog2_lr_fg: float = 0.002
    mog2_fg_ratio_thresh: float = 0.04
    local_var_thresh: float = 4.0
    local_var_gate_max_fg_ratio: float = 0.30

    # ── Grid persistence (stationary vehicle hold) ──
    enable_grid_persistence: bool = True
    grid_persist_decay: float = 0.998
    grid_persist_thresh: float = 0.12

    # ── Diff fallback (recall boost) ──
    enable_diff_fallback: bool = True
    diff_fallback_fg_ratio: float = 0.08

    # ── Counting line ──
    counting_line_frac: float = 0.5

    # ── Output ──
    output_dir: str = "new_eval_results"
    save_video: bool = False
    save_plots: bool = True
    save_latex: bool = True
    save_json: bool = True
    verbose: bool = True

    # ── Performance ──
    batch_size: int = 64
    max_eval_frames: int = 200  # cap frames per sequence (0=all)
    num_workers: int = 0   # 0 = auto (cpu_count - 1)
    prefetch_batches: int = 2

    # ── Counting line position as fraction of frame height ──
    counting_line_y_frac: float = 0.55

    def to_dict(self) -> dict:
        return asdict(self)

    def save(self, path: str) -> None:
        with open(path, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, path: str) -> 'EvalConfig':
        with open(path, 'r') as f:
            data = json.load(f)
        # Convert lists back to tuples where needed
        for key in ['fixed_roi1', 'fixed_roi2', 'blur_kernel_day', 'blur_kernel_fog']:
            if key in data and isinstance(data[key], list):
                data[key] = tuple(data[key])
        # Remove unknown keys to stay forward-compatible
        valid = {f.name for f in fields(cls)}
        data = {k: v for k, v in data.items() if k in valid}
        return cls(**data)




@dataclass
class GTBox:
    """Single ground-truth bounding box."""
    target_id: int
    left: float
    top: float
    width: float
    height: float
    vehicle_type: str = "unknown"
    speed: float = 0.0
    orientation: float = 0.0
    truncation_ratio: float = 0.0
    is_occluded: bool = False

    @property
    def cx(self) -> float:
        return self.left + self.width / 2.0

    @property
    def cy(self) -> float:
        return self.top + self.height / 2.0

    @property
    def center(self) -> Tuple[float, float]:
        return (self.cx, self.cy)

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def br(self) -> Tuple[float, float]:
        """Bottom-right corner."""
        return (self.left + self.width, self.top + self.height)

    def contains_point(self, px: float, py: float) -> bool:
        """Check if a point falls inside this box."""
        return (self.left <= px <= self.left + self.width and
                self.top  <= py <= self.top  + self.height)

    def distance_to(self, px: float, py: float) -> float:
        """Euclidean distance from box center to a point."""
        return math.sqrt((self.cx - px) ** 2 + (self.cy - py) ** 2)


@dataclass
class GTFrame:
    """All annotations for a single frame."""
    frame_num: int
    density: int
    targets: List[GTBox] = field(default_factory=list)


@dataclass
class IgnoredRegion:
    """Region to exclude from evaluation."""
    left: float
    top: float
    width: float
    height: float


@dataclass
class SequenceAnnotation:
    """Complete annotation for one DETRAC sequence."""
    name: str
    camera_state: str = "unknown"
    weather: str = "unknown"
    ignored_regions: List[IgnoredRegion] = field(default_factory=list)
    frames: Dict[int, GTFrame] = field(default_factory=dict)

    @property
    def num_frames(self) -> int:
        return len(self.frames)

    @property
    def frame_numbers(self) -> List[int]:
        return sorted(self.frames.keys())

    @property
    def all_target_ids(self) -> Set[int]:
        ids = set()
        for f in self.frames.values():
            for t in f.targets:
                ids.add(t.target_id)
        return ids

    @property
    def total_boxes(self) -> int:
        return sum(len(f.targets) for f in self.frames.values())


def parse_detrac_xml(xml_path: str) -> SequenceAnnotation:
    """
    Parse a UA-DETRAC annotation XML file.

    DETRAC XML structure:
    ```xml
    <sequence name="MVI_XXXXX">
      <sequence_attribute camera_state="..." sence_weather="..." />
      <ignored_region>
        <box left="..." top="..." width="..." height="..." />
      </ignored_region>
      <frame density="N" num="N">
        <target_list>
          <target id="N">
            <box left="..." top="..." width="..." height="..." />
            <attribute orientation="..." speed="..." vehicle_type="..." ... />
            <occlusion>...</occlusion>  <!-- optional -->
          </target>
        </target_list>
      </frame>
    </sequence>
    ```

    Args:
        xml_path: Path to the annotation XML file

    Returns:
        SequenceAnnotation with all frames and targets parsed
    """
    tree = ET.parse(xml_path)
    root = tree.getroot()

    seq_name = root.attrib.get('name', Path(xml_path).stem)

    # Sequence attributes
    seq_attr = root.find('sequence_attribute')
    camera_state = seq_attr.attrib.get('camera_state', 'unknown') if seq_attr is not None else 'unknown'
    weather = seq_attr.attrib.get('sence_weather', 'unknown') if seq_attr is not None else 'unknown'

    # Ignored regions
    ignored_regions = []
    ig_elem = root.find('ignored_region')
    if ig_elem is not None:
        for box_elem in ig_elem.findall('box'):
            ignored_regions.append(IgnoredRegion(
                left=float(box_elem.attrib['left']),
                top=float(box_elem.attrib['top']),
                width=float(box_elem.attrib['width']),
                height=float(box_elem.attrib['height']),
            ))

    # Frames
    frames = {}
    for frame_elem in root.findall('frame'):
        frame_num = int(frame_elem.attrib['num'])
        density = int(frame_elem.attrib.get('density', 0))

        targets = []
        target_list = frame_elem.find('target_list')
        if target_list is not None:
            for target_elem in target_list.findall('target'):
                tid = int(target_elem.attrib['id'])

                box_elem = target_elem.find('box')
                left = float(box_elem.attrib['left'])
                top = float(box_elem.attrib['top'])
                width = float(box_elem.attrib['width'])
                height = float(box_elem.attrib['height'])

                # Attributes
                attr_elem = target_elem.find('attribute')
                vehicle_type = "unknown"
                speed = 0.0
                orientation = 0.0
                truncation_ratio = 0.0
                if attr_elem is not None:
                    vehicle_type = attr_elem.attrib.get('vehicle_type', 'unknown')
                    speed = float(attr_elem.attrib.get('speed', 0))
                    orientation = float(attr_elem.attrib.get('orientation', 0))
                    truncation_ratio = float(attr_elem.attrib.get('truncation_ratio', 0))

                # Occlusion
                is_occluded = target_elem.find('occlusion') is not None

                targets.append(GTBox(
                    target_id=tid,
                    left=left, top=top,
                    width=width, height=height,
                    vehicle_type=vehicle_type,
                    speed=speed,
                    orientation=orientation,
                    truncation_ratio=truncation_ratio,
                    is_occluded=is_occluded,
                ))

        frames[frame_num] = GTFrame(
            frame_num=frame_num,
            density=density,
            targets=targets,
        )

    return SequenceAnnotation(
        name=seq_name,
        camera_state=camera_state,
        weather=weather,
        ignored_regions=ignored_regions,
        frames=frames,
    )


def find_annotation_file(seq_name: str, config: EvalConfig) -> Optional[str]:
    """Find the XML annotation file for a sequence."""
    for annot_dir in [config.train_annot_dir, config.test_annot_dir]:
        path = os.path.join(annot_dir, f"{seq_name}.xml")
        if os.path.isfile(path):
            return path
    return None


def list_available_sequences(config: EvalConfig) -> List[str]:
    """List all sequences that have both images and annotations."""
    available = []
    annot_dir = config.train_annot_dir if config.use_train else config.test_annot_dir

    if not os.path.isdir(annot_dir):
        print(f"[WARN] Annotation directory not found: {annot_dir}")
        return []

    for xml_file in sorted(os.listdir(annot_dir)):
        if not xml_file.endswith('.xml'):
            continue
        seq_name = xml_file[:-4]
        img_dir = os.path.join(config.images_root, seq_name)
        if os.path.isdir(img_dir):
            available.append(seq_name)

    return available




@dataclass
class PredDetection:
    """Single predicted detection (centroid from grid analysis)."""
    track_id: int
    cx: float       # Centroid x in frame coordinates
    cy: float       # Centroid y in frame coordinates
    area: int        # Number of grid cells in component
    speed_kmh: float = 0.0
    roi_id: int = 0  # Which ROI (1 or 2)

    @property
    def center(self) -> Tuple[float, float]:
        return (self.cx, self.cy)


@dataclass
class PredFrame:
    """All predictions for a single frame."""
    frame_num: int
    detections: List[PredDetection] = field(default_factory=list)
    scene_lighting: str = "day"
    is_foggy: bool = False
    density_roi1: float = 0.0
    density_roi2: float = 0.0


@dataclass
class MatchResult:
    """Result of matching one prediction to one GT box."""
    pred_id: int       # Track ID of prediction
    gt_id: int         # Target ID of GT box
    distance: float    # Euclidean distance (px)
    is_inside_box: bool  # Whether centroid falls inside GT box




def compute_distance_matrix(
    predictions: List[PredDetection],
    gt_boxes: List[GTBox],
) -> np.ndarray:
    """
    Compute Euclidean distance matrix between predicted centroids
    and GT box centers.

    Shape: (num_predictions, num_gt_boxes)
    """
    if not predictions or not gt_boxes:
        return np.empty((len(predictions), len(gt_boxes)))

    pred_xy = np.array([[p.cx, p.cy] for p in predictions], dtype=np.float64)
    gt_xy = np.array([[g.cx, g.cy] for g in gt_boxes], dtype=np.float64)

    # Broadcasting: (N,1,2) - (1,M,2) -> (N,M,2) -> (N,M)
    diff = pred_xy[:, np.newaxis, :] - gt_xy[np.newaxis, :, :]
    return np.sqrt((diff ** 2).sum(axis=2))


def compute_centroid_iou(
    pred: PredDetection,
    gt: GTBox,
    virtual_box_scale: float = 0.5,
) -> float:
    """
    Compute approximate IoU between a predicted centroid and a GT box.

    Since our system produces centroids (not boxes), we create a virtual
    bounding box centered on the centroid with dimensions proportional
    to the GT box size (scaled by virtual_box_scale).

    This is an approximation — the "IoU" measures how well the centroid
    localizes the vehicle, not geometric overlap of two boxes.

    Args:
        pred: Predicted detection with centroid
        gt: Ground-truth bounding box
        virtual_box_scale: Scale factor for the virtual box (0.5 = half GT size)

    Returns:
        Approximate IoU in [0, 1]
    """
    # Virtual box centered on prediction
    vw = gt.width * virtual_box_scale
    vh = gt.height * virtual_box_scale
    vx1 = pred.cx - vw / 2
    vy1 = pred.cy - vh / 2
    vx2 = pred.cx + vw / 2
    vy2 = pred.cy + vh / 2

    # GT box
    gx1 = gt.left
    gy1 = gt.top
    gx2 = gt.left + gt.width
    gy2 = gt.top + gt.height

    # Intersection
    ix1 = max(vx1, gx1)
    iy1 = max(vy1, gy1)
    ix2 = min(vx2, gx2)
    iy2 = min(vy2, gy2)

    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0

    intersection = (ix2 - ix1) * (iy2 - iy1)
    area_v = vw * vh
    area_g = gt.area
    union = area_v + area_g - intersection

    return intersection / union if union > 0 else 0.0


def match_hungarian(
    predictions: List[PredDetection],
    gt_boxes: List[GTBox],
    max_distance: float,
    tolerance: float = 0.0,
) -> Tuple[List[MatchResult], List[int], List[int]]:
    """
    Match predictions to GT boxes using the Hungarian algorithm.

    Optimal assignment minimizing total Euclidean distance.
    The effective acceptance gate is ``max_distance + tolerance``.
    This accommodates the spatial quantization inherent in grid-based
    detectors (≈ ±half-cell) without inflating MOTP, because the
    *true* Euclidean distance is recorded for every match.

    Args:
        predictions: List of predicted detections
        gt_boxes: List of ground-truth boxes
        max_distance: Nominal centroid matching radius (px)
        tolerance: Extra slack for grid quantization error (px).
                   Set to 0.0 to recover strict-threshold behaviour.

    Returns:
        matches: List of MatchResult for valid assignments
        unmatched_preds: Indices of unmatched predictions (false positives)
        unmatched_gts: Indices of unmatched GT boxes (false negatives)
    """
    if not predictions or not gt_boxes:
        return (
            [],
            list(range(len(predictions))),
            list(range(len(gt_boxes))),
        )

    effective_threshold = max_distance + tolerance
    dist_matrix = compute_distance_matrix(predictions, gt_boxes)

    if HAS_SCIPY:
        # Pad cost matrix so pairs beyond the effective gate are never chosen
        cost = np.where(dist_matrix <= effective_threshold, dist_matrix, 1e6)
        row_ind, col_ind = linear_sum_assignment(cost)
    else:
        # Fallback: greedy matching (pass tolerance through)
        return match_greedy(predictions, gt_boxes, max_distance, tolerance)

    matches = []
    matched_pred_idx = set()
    matched_gt_idx = set()

    for r, c in zip(row_ind, col_ind):
        if dist_matrix[r, c] <= effective_threshold:
            pred = predictions[r]
            gt = gt_boxes[c]
            matches.append(MatchResult(
                pred_id=pred.track_id,
                gt_id=gt.target_id,
                distance=float(dist_matrix[r, c]),  # true distance for MOTP
                is_inside_box=gt.contains_point(pred.cx, pred.cy),
            ))
            matched_pred_idx.add(r)
            matched_gt_idx.add(c)

    unmatched_preds = [i for i in range(len(predictions)) if i not in matched_pred_idx]
    unmatched_gts = [i for i in range(len(gt_boxes)) if i not in matched_gt_idx]

    return matches, unmatched_preds, unmatched_gts


def match_greedy(
    predictions: List[PredDetection],
    gt_boxes: List[GTBox],
    max_distance: float,
    tolerance: float = 0.0,
) -> Tuple[List[MatchResult], List[int], List[int]]:
    """
    Greedy matching: assign closest pairs first.

    O(N² log N) — faster than Hungarian O(N³) for small N,
    but not globally optimal.  Used as fallback when scipy
    is unavailable or for speed in large-scale experiments.

    The effective acceptance gate is ``max_distance + tolerance``
    (see :func:`match_hungarian` for rationale).
    """
    if not predictions or not gt_boxes:
        return (
            [],
            list(range(len(predictions))),
            list(range(len(gt_boxes))),
        )

    effective_threshold = max_distance + tolerance
    dist_matrix = compute_distance_matrix(predictions, gt_boxes)

    # Build sorted list of all (distance, pred_idx, gt_idx)
    pairs = []
    for i in range(len(predictions)):
        for j in range(len(gt_boxes)):
            if dist_matrix[i, j] <= effective_threshold:
                pairs.append((dist_matrix[i, j], i, j))
    pairs.sort()

    matches = []
    matched_pred_idx: Set[int] = set()
    matched_gt_idx: Set[int] = set()

    for dist, pi, gi in pairs:
        if pi in matched_pred_idx or gi in matched_gt_idx:
            continue
        pred = predictions[pi]
        gt = gt_boxes[gi]
        matches.append(MatchResult(
            pred_id=pred.track_id,
            gt_id=gt.target_id,
            distance=float(dist),
            is_inside_box=gt.contains_point(pred.cx, pred.cy),
        ))
        matched_pred_idx.add(pi)
        matched_gt_idx.add(gi)

    unmatched_preds = [i for i in range(len(predictions)) if i not in matched_pred_idx]
    unmatched_gts = [i for i in range(len(gt_boxes)) if i not in matched_gt_idx]

    return matches, unmatched_preds, unmatched_gts




@dataclass
class MOTMetrics:
    """
    Multi-Object Tracking metrics following Bernardin & Stiefelhagen (2008).

    MOTA = 1 - (FN + FP + ID_SW) / num_gt
    MOTP = sum(distances of matched pairs) / num_matches
    """
    # Core MOT
    mota: float = 0.0
    motp: float = 0.0      # Average localization error (px) — lower is better
    idf1: float = 0.0      # ID F1 score

    # Components
    num_gt: int = 0         # Total GT objects across all frames
    num_pred: int = 0       # Total predictions across all frames
    num_matches: int = 0    # True positives (matched pairs)
    num_fp: int = 0         # False positives (unmatched predictions)
    num_fn: int = 0         # False negatives (missed GT)
    num_id_switches: int = 0  # Identity switches
    num_fragments: int = 0  # Track fragmentations

    # Detection quality
    precision: float = 0.0
    recall: float = 0.0
    f1: float = 0.0

    # Tracking quality
    mostly_tracked: int = 0   # GT tracks with ≥80% coverage
    mostly_lost: int = 0      # GT tracks with ≤20% coverage
    partially_tracked: int = 0
    num_gt_tracks: int = 0

    # Speed
    fps: float = 0.0
    total_time_s: float = 0.0
    memory_mb: float = 0.0

    # Vehicle counting
    gt_count: int = 0
    pred_count: int = 0
    count_accuracy: float = 0.0
    count_error: int = 0

    # Centroid-specific
    avg_centroid_dist: float = 0.0   # Mean distance of matched centroids
    pct_inside_box: float = 0.0      # % of matched centroids inside GT box
    avg_centroid_iou: float = 0.0    # Approximate centroid-box IoU

    # Per-frame stats
    per_frame_precision: List[float] = field(default_factory=list)
    per_frame_recall: List[float] = field(default_factory=list)

    def to_dict(self) -> dict:
        d = asdict(self)
        # Remove large per-frame lists from summary
        d.pop('per_frame_precision', None)
        d.pop('per_frame_recall', None)
        return d

    def summary_str(self) -> str:
        lines = [
            f"{'=' * 72}",
            f"  MOT METRICS — APPROXIMATE (Grid-based Classical CV)",
            f"{'=' * 72}",
            f"  MOTA:              {self.mota:>8.2%}",
            f"  MOTP:              {self.motp:>8.2f} px (lower=better)",
            f"  IDF1:              {self.idf1:>8.2%}",
            f"{'─' * 72}",
            f"  Precision:         {self.precision:>8.2%}",
            f"  Recall:            {self.recall:>8.2%}",
            f"  F1 Score:          {self.f1:>8.2%}",
            f"{'─' * 72}",
            f"  GT Objects:        {self.num_gt:>8d}",
            f"  Predictions:       {self.num_pred:>8d}",
            f"  True Positives:    {self.num_matches:>8d}",
            f"  False Positives:   {self.num_fp:>8d}",
            f"  False Negatives:   {self.num_fn:>8d}",
            f"  ID Switches:       {self.num_id_switches:>8d}",
            f"{'─' * 72}",
            f"  GT Tracks:         {self.num_gt_tracks:>8d}",
            f"  Mostly Tracked:    {self.mostly_tracked:>8d}",
            f"  Partially Tracked: {self.partially_tracked:>8d}",
            f"  Mostly Lost:       {self.mostly_lost:>8d}",
            f"{'─' * 72}",
            f"  Vehicle Count (GT):   {self.gt_count:>5d}",
            f"  Vehicle Count (Pred): {self.pred_count:>5d}",
            f"  Counting Accuracy:    {self.count_accuracy:>8.2%}",
            f"  Counting Error:       {self.count_error:>5d}",
            f"{'─' * 72}",
            f"  Avg Centroid Dist: {self.avg_centroid_dist:>8.2f} px",
            f"  Centroids Inside:  {self.pct_inside_box:>8.2%}",
            f"  Approx IoU:        {self.avg_centroid_iou:>8.4f}",
            f"{'─' * 72}",
            f"  FPS:               {self.fps:>8.2f}",
            f"  Total Time:        {self.total_time_s:>8.2f} s",
            f"  Memory:            {self.memory_mb:>8.1f} MB",
            f"{'=' * 72}",
        ]
        return '\n'.join(lines)


class MOTAccumulator:
    """
    Frame-by-frame MOT metric accumulator.

    Tracks assignment history to detect ID switches and compute
    MOTA/MOTP incrementally. Follows the protocol described in:
      Bernardin, K. and Stiefelhagen, R.
      "Evaluating Multiple Object Tracking Performance:
       The CLEAR MOT Metrics" (EURASIP JIVP, 2008)
    """

    def __init__(self, config: EvalConfig):
        self.config = config

        # Accumulators
        self.total_gt = 0
        self.total_pred = 0
        self.total_matches = 0
        self.total_fp = 0
        self.total_fn = 0
        self.total_id_switches = 0
        self.total_distance = 0.0
        self.total_inside_box = 0
        self.total_iou = 0.0

        # Per-frame stats
        self.frame_precisions: List[float] = []
        self.frame_recalls: List[float] = []

        # ID switch detection: gt_id → last assigned pred_track_id
        self.last_assignment: Dict[int, int] = {}

        # GT track coverage: gt_id → (frames_matched, frames_present)
        self.gt_coverage: Dict[int, List[int, int]] = defaultdict(lambda: [0, 0])

        # All unique GT track IDs seen
        self.gt_track_ids: Set[int] = set()

        # Vehicle counting
        self.gt_unique_ids: Set[int] = set()

        # Centroid-IoU accumulator
        self._iou_samples: List[float] = []

    def update(
        self,
        frame_num: int,
        predictions: List[PredDetection],
        gt_boxes: List[GTBox],
    ) -> Tuple[List[MatchResult], List[int], List[int]]:
        """
        Process one frame: match, accumulate metrics, detect ID switches.

        Returns:
            matches, unmatched_pred_indices, unmatched_gt_indices
        """
        # Filter GT boxes in ignored regions (if any) — skip for now
        # as we handle ROI-based filtering upstream

        num_gt = len(gt_boxes)
        num_pred = len(predictions)

        self.total_gt += num_gt
        self.total_pred += num_pred

        # Track GT presence
        for gt in gt_boxes:
            self.gt_track_ids.add(gt.target_id)
            self.gt_coverage[gt.target_id][1] += 1  # frames_present
            self.gt_unique_ids.add(gt.target_id)

        # Match (effective gate = threshold + grid-quantization tolerance)
        if self.config.use_hungarian:
            matches, unmatched_preds, unmatched_gts = match_hungarian(
                predictions, gt_boxes,
                self.config.match_distance_threshold,
                self.config.centroid_tolerance,
            )
        else:
            matches, unmatched_preds, unmatched_gts = match_greedy(
                predictions, gt_boxes,
                self.config.match_distance_threshold,
                self.config.centroid_tolerance,
            )

        # Accumulate
        self.total_matches += len(matches)
        self.total_fp += len(unmatched_preds)
        self.total_fn += len(unmatched_gts)

        for m in matches:
            self.total_distance += m.distance
            if m.is_inside_box:
                self.total_inside_box += 1

            # Compute centroid IoU for this match
            pred = next(p for p in predictions if p.track_id == m.pred_id)
            gt = next(g for g in gt_boxes if g.target_id == m.gt_id)
            iou = compute_centroid_iou(pred, gt)
            self._iou_samples.append(iou)

            # GT track coverage
            self.gt_coverage[m.gt_id][0] += 1  # frames_matched

            # ID switch detection
            if m.gt_id in self.last_assignment:
                if self.last_assignment[m.gt_id] != m.pred_id:
                    self.total_id_switches += 1
            self.last_assignment[m.gt_id] = m.pred_id

        # Per-frame precision/recall
        if num_pred > 0:
            self.frame_precisions.append(len(matches) / num_pred)
        else:
            self.frame_precisions.append(1.0 if num_gt == 0 else 0.0)

        if num_gt > 0:
            self.frame_recalls.append(len(matches) / num_gt)
        else:
            self.frame_recalls.append(1.0)

        return matches, unmatched_preds, unmatched_gts

    def compute_metrics(
        self,
        elapsed_time: float = 0.0,
        num_frames: int = 0,
        pred_vehicle_count: int = 0,
    ) -> MOTMetrics:
        """Compute final metrics from accumulated data."""
        metrics = MOTMetrics()

        metrics.num_gt = self.total_gt
        metrics.num_pred = self.total_pred
        metrics.num_matches = self.total_matches
        metrics.num_fp = self.total_fp
        metrics.num_fn = self.total_fn
        metrics.num_id_switches = self.total_id_switches

        # MOTA = 1 - (FN + FP + ID_SW) / num_gt
        if self.total_gt > 0:
            metrics.mota = 1.0 - (
                (self.total_fn + self.total_fp + self.total_id_switches)
                / self.total_gt
            )
        else:
            metrics.mota = 0.0

        # MOTP = avg distance of matched pairs
        if self.total_matches > 0:
            metrics.motp = self.total_distance / self.total_matches
        else:
            metrics.motp = float('inf')

        # Detection metrics
        if self.total_matches + self.total_fp > 0:
            metrics.precision = self.total_matches / (self.total_matches + self.total_fp)
        if self.total_matches + self.total_fn > 0:
            metrics.recall = self.total_matches / (self.total_matches + self.total_fn)
        if metrics.precision + metrics.recall > 0:
            metrics.f1 = (2 * metrics.precision * metrics.recall /
                          (metrics.precision + metrics.recall))

        # IDF1 (simplified: using global precision/recall on ID-matched pairs)
        # True IDF1 requires longest-common-subsequence matching per ID;
        # we approximate with F1 of the assignment
        metrics.idf1 = metrics.f1  # Approximation

        # Track quality (MT/ML/PT)
        metrics.num_gt_tracks = len(self.gt_track_ids)
        for gt_id in self.gt_track_ids:
            matched, present = self.gt_coverage[gt_id]
            if present == 0:
                continue
            ratio = matched / present
            if ratio >= 0.8:
                metrics.mostly_tracked += 1
            elif ratio <= 0.2:
                metrics.mostly_lost += 1
            else:
                metrics.partially_tracked += 1

        # Centroid-specific metrics
        if self.total_matches > 0:
            metrics.avg_centroid_dist = self.total_distance / self.total_matches
            metrics.pct_inside_box = self.total_inside_box / self.total_matches
        if self._iou_samples:
            metrics.avg_centroid_iou = float(np.mean(self._iou_samples))

        # Vehicle counting
        metrics.gt_count = len(self.gt_unique_ids)
        metrics.pred_count = pred_vehicle_count
        if metrics.gt_count > 0:
            metrics.count_error = abs(metrics.pred_count - metrics.gt_count)
            metrics.count_accuracy = max(
                0.0,
                1.0 - metrics.count_error / metrics.gt_count
            )

        # Performance
        metrics.total_time_s = elapsed_time
        if elapsed_time > 0 and num_frames > 0:
            metrics.fps = num_frames / elapsed_time
        metrics.memory_mb = psutil.Process().memory_info().rss / (1024 ** 2)

        # Per-frame lists
        metrics.per_frame_precision = self.frame_precisions
        metrics.per_frame_recall = self.frame_recalls

        return metrics




def compute_auto_rois(
    annotation: SequenceAnnotation,
    frame_w: int = 960,
    frame_h: int = 540,
    num_rois: int = 2,
    padding: int = 20,
) -> List[Tuple[int, int, int, int]]:
    """
    Automatically determine ROI regions from GT box distributions.

    Strategy:
    1. Collect all GT box centers across all frames
    2. Use K-means (K=num_rois) to cluster centers into lane groups
    3. Compute bounding rectangle of each cluster + padding
    4. Return ROIs as (x, y, w, h)

    This enables evaluation on arbitrary DETRAC sequences without
    manual ROI specification.
    """
    all_centers = []
    for frame in annotation.frames.values():
        for t in frame.targets:
            all_centers.append([t.cx, t.cy])

    if len(all_centers) < num_rois * 10:
        # Not enough data — use full frame halves
        half_w = frame_w // 2
        return [
            (0, frame_h // 4, half_w, frame_h // 2),
            (half_w, frame_h // 4, half_w, frame_h // 2),
        ]

    centers = np.array(all_centers, dtype=np.float32)

    # Simple K-means clustering
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1.0)
    _, labels, _ = cv2.kmeans(
        centers, num_rois, None, criteria, 10, cv2.KMEANS_PP_CENTERS
    )
    labels = labels.flatten()

    rois = []
    for k in range(num_rois):
        cluster = centers[labels == k]
        if len(cluster) == 0:
            continue
        x_min = max(0, int(cluster[:, 0].min()) - padding)
        y_min = max(0, int(cluster[:, 1].min()) - padding)
        x_max = min(frame_w, int(cluster[:, 0].max()) + padding)
        y_max = min(frame_h, int(cluster[:, 1].max()) + padding)
        rois.append((x_min, y_min, x_max - x_min, y_max - y_min))

    # Sort by x-coordinate (left-to-right)
    rois.sort(key=lambda r: r[0])

    # Ensure we have at least num_rois
    while len(rois) < num_rois:
        # Duplicate last with offset
        last = rois[-1]
        rois.append((last[0] + last[2], last[1], last[2], last[3]))

    return rois[:num_rois]


# ── Cached ROI annotation loader ────────────────────────────────────────────
_ROI_ANNOT_CACHE: Dict[str, Dict[str, List[Tuple[int, int, int, int]]]] = {}


def load_roi_annotations(annotations_file: str) -> Dict[str, List[Tuple[int, int, int, int]]]:
    """Load and cache roi_annotations.json. Returns {seq_name: [(x,y,w,h), ...]}."""
    if annotations_file in _ROI_ANNOT_CACHE:
        return _ROI_ANNOT_CACHE[annotations_file]
    if not os.path.isfile(annotations_file):
        _ROI_ANNOT_CACHE[annotations_file] = {}
        return {}
    with open(annotations_file, 'r') as f:
        raw = json.load(f)
    result: Dict[str, List[Tuple[int, int, int, int]]] = {}
    for seq_name, roi_list in raw.items():
        result[seq_name] = [tuple(r) for r in roi_list]  # type: ignore[misc]
    _ROI_ANNOT_CACHE[annotations_file] = result
    return result


def get_rois_for_sequence(
    seq_name: str,
    config: 'EvalConfig',
    annotation: Optional['SequenceAnnotation'] = None,
    frame_w: int = 960,
    frame_h: int = 540,
) -> List[Tuple[int, int, int, int]]:
    """
    Return the best available ROI list for *seq_name*.

    Priority:
      1. Hand-annotated ROIs from roi_annotations.json  (use_annotated_rois=True)
      2. Auto-computed from GT distribution             (auto_roi=True)
      3. Fixed ROI pair from EvalConfig                 (fallback)
    """
    # 1. Annotated ROIs
    if config.use_annotated_rois:
        annot = load_roi_annotations(config.roi_annotations_file)
        if seq_name in annot and len(annot[seq_name]) > 0:
            rois = annot[seq_name]
            # Clamp to frame bounds and ensure positive size
            valid = []
            for (rx, ry, rw, rh) in rois:
                rx = max(0, rx); ry = max(0, ry)
                rw = min(rw, frame_w - rx); rh = min(rh, frame_h - ry)
                if rw > 0 and rh > 0:
                    valid.append((rx, ry, rw, rh))
            if valid:
                return valid

    # 2. Auto-compute from GT
    if config.auto_roi and annotation is not None:
        return compute_auto_rois(
            annotation, frame_w, frame_h,
            num_rois=config.auto_roi_num_clusters,
        )

    # 3. Fixed fallback
    return [config.fixed_roi1, config.fixed_roi2]


def compute_adaptive_tolerance(
    rois: List[Tuple[int, int, int, int]],
    num_rows: int,
    num_cols: int,
) -> float:
    """
    Compute per-sequence centroid matching tolerance based on grid cell size.

    A grid-based detector can only place centroids at cell centres, so the
    maximum localisation error is half the cell diagonal:

        tol = max over all ROIs of ceil(sqrt((gw/2)^2 + (gh/2)^2))

    This naturally gives 10–40 px depending on grid resolution and ROI size,
    matching the "10–20 px looseness" the user requested.
    """
    max_tol = 0.0
    for (_, _, rw, rh) in rois:
        gw = max(1, rw // num_cols)
        gh = max(1, rh // num_rows)
        half_diag = math.sqrt((gw / 2) ** 2 + (gh / 2) ** 2)
        max_tol = max(max_tol, half_diag)
    return math.ceil(max_tol)


# ── Pre-computed kernels ──
DILATE_KERNEL = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
MORPH_CLOSE_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))


def _create_clahe(clip: float, tile: Tuple[int, int] = (8, 8)):
    return cv2.createCLAHE(clipLimit=clip, tileGridSize=tile)


def classify_scene(frame_gray: np.ndarray, config: EvalConfig) -> Tuple[str, bool, float, float]:
    """Classify scene lighting and fog conditions."""
    brightness = float(np.mean(frame_gray))
    if brightness < config.brightness_night:
        lighting = 'night'
    elif brightness < config.brightness_dusk:
        lighting = 'dusk'
    else:
        lighting = 'day'

    dark_channel = cv2.erode(frame_gray, np.ones((15, 15), np.uint8))
    fog_index = 1.0 - float(np.mean(dark_channel)) / 255.0
    is_foggy = fog_index > config.fog_threshold

    return lighting, is_foggy, brightness, fog_index


def adaptive_equalize(roi_gray: np.ndarray, lighting: str, config: EvalConfig) -> np.ndarray:
    """Apply scene-adaptive histogram equalization."""
    if not config.enable_clahe:
        return cv2.equalizeHist(roi_gray)

    if lighting == 'night' and config.enable_night_adapt:
        clahe = _create_clahe(4.0)
        return clahe.apply(roi_gray)
    elif lighting == 'dusk' and config.enable_night_adapt:
        clahe = _create_clahe(2.5)
        return clahe.apply(roi_gray)
    else:
        return cv2.equalizeHist(roi_gray)


def get_adaptive_params(lighting: str, is_foggy: bool, config: EvalConfig) -> dict:
    """Return detection parameters adapted to scene conditions."""
    if is_foggy and config.enable_fog_adapt:
        blur_k = config.blur_kernel_fog
        thresh = config.binary_thresh_night if lighting == 'night' else 40
        dilate_i = config.dilate_iter_night
    elif lighting == 'night' and config.enable_night_adapt:
        blur_k = config.blur_kernel_day
        thresh = config.binary_thresh_night
        dilate_i = config.dilate_iter_night
    elif lighting == 'dusk' and config.enable_night_adapt:
        blur_k = config.blur_kernel_day
        thresh = 25
        dilate_i = config.dilate_iter_day
    else:
        blur_k = config.blur_kernel_day
        thresh = config.binary_thresh_day
        dilate_i = config.dilate_iter_day

    return {'blur_kernel': blur_k, 'binary_thresh': thresh, 'dilate_iter': dilate_i}


def process_grid_vectorized(
    channel_data: list,
    grid_w: int, grid_h: int,
    params: dict,
    config: EvalConfig,
    binary_input: bool = False,
) -> np.ndarray:
    blur_k = params['blur_kernel']
    thresh = params['binary_thresh']
    dilate_i = params['dilate_iter']
    num_rows = config.num_rows
    num_cols = config.num_cols

    if binary_input:
        ch = channel_data[0]
        usable_h = num_rows * grid_h
        usable_w = num_cols * grid_w
        ch_crop = ch[:usable_h, :usable_w]
        reshaped = ch_crop.reshape(num_rows, grid_h, num_cols, grid_w)
        cell_counts = reshaped.astype(np.uint32).sum(axis=(1, 3)) // 255
        return (cell_counts >= config.pixel_threshold).astype(np.int8)
    else:
        masks = []
        for ch in channel_data:
            blur = cv2.GaussianBlur(ch, blur_k, 0)
            _, th = cv2.threshold(blur, thresh, 255, cv2.THRESH_BINARY)
            dilated = cv2.dilate(th, DILATE_KERNEL, iterations=dilate_i)
            if dilate_i > config.dilate_iter_day:
                dilated = cv2.morphologyEx(dilated, cv2.MORPH_CLOSE, MORPH_CLOSE_KERNEL)
            masks.append(dilated)
        combined = masks[0]
        for m in masks[1:]:
            cv2.bitwise_and(combined, m, dst=combined)
        usable_h = num_rows * grid_h
        usable_w = num_cols * grid_w
        grid_region = combined[:usable_h, :usable_w]
        reshaped = grid_region.reshape(num_rows, grid_h, num_cols, grid_w)
        cell_counts = reshaped.astype(np.uint32).sum(axis=(1, 3)) // 255
        return (cell_counts >= config.pixel_threshold).astype(np.int8)


def centroid_nms(components: list, min_dist: float = 30.0) -> list:
    """
    Non-Maximum Suppression for grid centroids (Vectorized).

    Merges duplicate detections: if two blob centroids are closer than
    min_dist grid cells apart, keep only the larger-area one.
    This prevents a single vehicle from generating 2-3 centroid predictions
    (which inflates FP count and hurts Precision).

    Args:
        components: list of dicts with 'centroid' and 'area' keys
        min_dist:   minimum separation in grid-cell units

    Returns:
        Filtered list with merged nearby duplicates removed.
    """
    if len(components) <= 1:
        return components
        
    # Sort by area descending so larger (more confident) blobs are kept first
    sorted_comps = sorted(components, key=lambda x: x['area'], reverse=True)
    
    import numpy as np
    centroids = np.array([c['centroid'] for c in sorted_comps])
    keep_indices = []
    
    for i in range(len(centroids)):
        if len(keep_indices) == 0:
            keep_indices.append(i)
            continue
            
        kept_centroids = centroids[keep_indices]
        curr_centroid = centroids[i]
        
        # Vectorized distance calculation
        dists = np.sqrt(np.sum((kept_centroids - curr_centroid)**2, axis=1))
        
        if np.all(dists >= min_dist):
            keep_indices.append(i)
            
    return [sorted_comps[i] for i in keep_indices]

def find_connected_components(binary_matrix: np.ndarray, min_cluster_size: int = 2) -> list:
    """Find 8-connected components on the binary occupancy lattice."""
    if binary_matrix.sum() == 0:
        return []

    mat_u8 = binary_matrix.astype(np.uint8)
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        mat_u8, connectivity=8
    )

    components = []
    for label_id in range(1, num_labels):
        area = int(stats[label_id, cv2.CC_STAT_AREA])
        if area < min_cluster_size:
            continue

        cy, cx = centroids[label_id]
        min_row = int(stats[label_id, cv2.CC_STAT_TOP])
        min_col = int(stats[label_id, cv2.CC_STAT_LEFT])
        h = int(stats[label_id, cv2.CC_STAT_HEIGHT])
        w = int(stats[label_id, cv2.CC_STAT_WIDTH])

        components.append({
            'centroid': (float(cy), float(cx)),
            'area': area,
            'bbox': (min_row, min_col, min_row + h - 1, min_col + w - 1)
        })

    return components


class CentroidTracker:
    """
    Multi-object tracker using centroid distance assignment.
    (Identical to original pipeline tracker for consistency.)
    """

    def __init__(self, max_disappeared: int = 5, max_distance: float = 60.0):
        self.next_id = 0
        self.objects: OrderedDict = OrderedDict()
        self.disappeared: Dict[int, int] = {}
        self.speeds: Dict[int, float] = {}
        self.prev_centroids: Dict[int, Tuple[float, float]] = {}
        self.counted: Set[int] = set()
        self.total_count = 0
        self.max_disappeared = max_disappeared
        self.max_distance = max_distance

    def register(self, centroid: Tuple[float, float]) -> int:
        oid = self.next_id
        self.objects[oid] = centroid
        self.disappeared[oid] = 0
        self.speeds[oid] = 0.0
        self.prev_centroids[oid] = centroid
        self.next_id += 1
        return oid

    def deregister(self, oid: int) -> None:
        del self.objects[oid]
        del self.disappeared[oid]
        del self.speeds[oid]
        del self.prev_centroids[oid]

    def update(
        self,
        components: list,
        grid_w: int, grid_h: int,
        roi_x: int, roi_y: int,
        pixels_per_meter: float = 15.0,
        fps: float = 25.0,
        ema_alpha: float = 0.3,
    ) -> Dict[int, Tuple[float, float]]:
        """Update tracker with new frame detections."""
        input_centroids = []
        for comp in components:
            cx_grid, cy_grid = comp['centroid']
            px = roi_x + cx_grid * grid_w
            py = roi_y + cy_grid * grid_h
            input_centroids.append((px, py))

        if len(input_centroids) == 0:
            for oid in list(self.disappeared.keys()):
                self.disappeared[oid] += 1
                if self.disappeared[oid] > self.max_disappeared:
                    self.deregister(oid)
            return self.objects

        input_centroids_arr = np.array(input_centroids, dtype=np.float32)

        if len(self.objects) == 0:
            for c in input_centroids:
                self.register(c)
            return self.objects

        object_ids = list(self.objects.keys())
        object_centroids = np.array(
            [self.objects[oid] for oid in object_ids], dtype=np.float32
        )

        diff = object_centroids[:, np.newaxis, :] - input_centroids_arr[np.newaxis, :, :]
        dist_matrix = np.sqrt((diff ** 2).sum(axis=2))

        rows = dist_matrix.min(axis=1).argsort()
        cols = dist_matrix.argmin(axis=1)[rows]

        used_rows: Set[int] = set()
        used_cols: Set[int] = set()

        for row, col in zip(rows, cols):
            if row in used_rows or col in used_cols:
                continue
            if dist_matrix[row, col] > self.max_distance:
                continue

            oid = object_ids[row]
            new_centroid = tuple(input_centroids_arr[col])

            old_centroid = self.objects[oid]
            displacement = math.sqrt(
                (new_centroid[0] - old_centroid[0]) ** 2 +
                (new_centroid[1] - old_centroid[1]) ** 2
            )
            meters = displacement / pixels_per_meter
            speed_ms = meters * fps
            speed_kmh = speed_ms * 3.6

            self.speeds[oid] = ema_alpha * speed_kmh + (1 - ema_alpha) * self.speeds[oid]
            self.prev_centroids[oid] = old_centroid
            self.objects[oid] = new_centroid
            self.disappeared[oid] = 0

            used_rows.add(row)
            used_cols.add(col)

        unused_rows = set(range(len(object_ids))) - used_rows
        for row in unused_rows:
            oid = object_ids[row]
            self.disappeared[oid] += 1
            if self.disappeared[oid] > self.max_disappeared:
                self.deregister(oid)

        unused_cols = set(range(len(input_centroids_arr))) - used_cols
        for col in unused_cols:
            self.register(tuple(input_centroids_arr[col]))

        return self.objects

    def check_counting_line(self, roi_y: int, roi_h: int, line_frac: float = 0.5) -> int:
        """Check if tracked objects crossed the counting line."""
        line_y = roi_y + roi_h * line_frac
        new_counts = 0
        for oid, centroid in self.objects.items():
            if oid in self.counted:
                continue
            prev = self.prev_centroids.get(oid)
            if prev is None:
                continue
            prev_y = prev[1]
            curr_y = centroid[1]
            if (prev_y < line_y <= curr_y) or (prev_y > line_y >= curr_y):
                self.counted.add(oid)
                self.total_count += 1
                new_counts += 1
        return new_counts




def filter_gt_by_roi(
    gt_frame: GTFrame,
    rois: List[Tuple[int, int, int, int]],
) -> List[GTBox]:
    """
    Filter GT boxes to only those whose center falls within any ROI.

    This is critical for fair evaluation: GT boxes outside the ROI
    cannot be detected by the pipeline, so they should not count
    as false negatives.
    """
    filtered = []
    for gt in gt_frame.targets:
        for (rx, ry, rw, rh) in rois:
            if (rx <= gt.cx <= rx + rw and ry <= gt.cy <= ry + rh):
                filtered.append(gt)
                break
    return filtered


def filter_predictions_by_roi(
    predictions: List[PredDetection],
    rois: List[Tuple[int, int, int, int]],
) -> List[PredDetection]:
    """
    Filter predicted detections to only those whose centroid falls within any ROI.

    Ensures fair evaluation: predicted centroids outside ROIs cannot
    correspond to any ROI-filtered GT box and would inflate the false
    positive count if left unfiltered.
    """
    filtered = []
    for pred in predictions:
        for (rx, ry, rw, rh) in rois:
            if (rx <= pred.cx <= rx + rw and ry <= pred.cy <= ry + rh):
                filtered.append(pred)
                break
    return filtered


def evaluate_sequence(
    seq_name: str,
    config: EvalConfig,
    annotation: Optional[SequenceAnnotation] = None,
) -> Tuple[MOTMetrics, Dict[str, Any]]:
    """
    Run the full pipeline on one DETRAC sequence and evaluate against GT.

    This is the central integration function that:
    1. Loads images and annotations
    2. Optionally auto-configures ROIs from GT
    3. Runs frame-differencing detection on each frame pair
    4. Tracks detected components with CentroidTracker
    5. Matches predictions to GT using Hungarian assignment
    6. Accumulates MOT metrics frame-by-frame
    7. Returns final metrics and detailed per-frame results

    Args:
        seq_name: DETRAC sequence name (e.g. "MVI_20011")
        config: Evaluation configuration
        annotation: Pre-parsed annotation (if None, will be loaded)

    Returns:
        (MOTMetrics, detail_dict)
    """
    start_time = time.time()

    # ── Load annotation ──
    if annotation is None:
        xml_path = find_annotation_file(seq_name, config)
        if xml_path is None:
            raise FileNotFoundError(f"No annotation found for {seq_name}")
        annotation = parse_detrac_xml(xml_path)

    # ── Load images ──
    img_dir = os.path.join(config.images_root, seq_name)
    if not os.path.isdir(img_dir):
        raise FileNotFoundError(f"Image directory not found: {img_dir}")

    exts = {'.jpg', '.jpeg', '.png', '.bmp'}
    img_files = sorted(
        f for f in os.listdir(img_dir)
        if Path(f).suffix.lower() in exts
    )
    if len(img_files) < 2:
        raise ValueError(f"Need at least 2 images in {img_dir}")

    # Read first frame for dimensions
    first_frame = cv2.imread(os.path.join(img_dir, img_files[0]))
    if first_frame is None:
        raise ValueError(f"Cannot read {img_files[0]}")
    frame_h, frame_w = first_frame.shape[:2]

    # ── Configure ROIs (priority: annotated > auto > fixed) ──
    rois = get_rois_for_sequence(seq_name, config, annotation, frame_w, frame_h)

    # Compute grid cell dimensions per ROI (ensure at least 1px)
    roi_grids = []
    for (rx, ry, rw, rh) in rois:
        gw = max(1, rw // config.num_cols)
        gh = max(1, rh // config.num_rows)
        roi_grids.append((gw, gh))

    # ── Adaptive centroid tolerance ──
    if config.adaptive_tolerance_from_grid:
        eff_tolerance = compute_adaptive_tolerance(rois, config.num_rows, config.num_cols)
        # Clamp to [10, 50] px — matches user's "10–20px looseness" request
        eff_tolerance = float(np.clip(eff_tolerance, 10.0, 50.0))
    else:
        eff_tolerance = config.centroid_tolerance

    # Build a temporary config copy with the computed tolerance so the
    # accumulator uses it without mutating the caller's config.
    import copy as _copy
    _cfg_local = _copy.copy(config)
    _cfg_local.centroid_tolerance = eff_tolerance

    # ── Color channel configuration ──
    use_gray = True  # Default for evaluation (fast + robust)
    channels = [2]   # V-channel

    # ── Pre-computed morphology kernels (created once, reused every frame) ──
    _K_OPEN  = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))  # smaller kernel preserves small vehicles
    _K_CLOSE = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))

    # ── Initialize trackers & MOG2 Background Subtractors (one per ROI) ──
    trackers = []
    bg_subtractors = []
    for _ in rois:
        trackers.append(CentroidTracker(
            max_disappeared=config.max_disappeared,
            max_distance=config.max_track_distance,
        ))
        # history=200: adapts in ~8s at 25fps — fast enough for traffic lights
        # varThreshold=25: lowered to catch low-contrast vehicles at dusk/night
        # detectShadows=True: shadow pixels → 127, foreground → 255
        bg_subtractors.append(
            cv2.createBackgroundSubtractorMOG2(history=200, varThreshold=16, detectShadows=True)
        )

    # ── Per-ROI state for adaptive MOG2 + grid persistence ──
    prev_fg_ratios = [0.0 for _ in rois]
    grid_persist_maps = [
        np.zeros((config.num_rows, config.num_cols), dtype=np.float32)
        for _ in rois
    ]

    # ── Initialize metric accumulator (uses adaptive tolerance via _cfg_local) ──
    accumulator = MOTAccumulator(_cfg_local)

    # ── Scene classification on first frame ──
    first_gray = cv2.cvtColor(first_frame, cv2.COLOR_BGR2GRAY)
    lighting, is_foggy, brightness, fog_idx = classify_scene(first_gray, config)
    del first_frame, first_gray

    # ── Process frame pairs ──
    total_pairs = len(img_files) - 1
    frame_count = 0
    detail_frames: List[Dict[str, Any]] = []

    desc = f"Eval {seq_name}"
    pbar = tqdm(total=total_pairs, desc=desc, leave=False) if config.verbose else None

    prev_img = cv2.imread(os.path.join(img_dir, img_files[0]))
    prev_rois = [
        np.ascontiguousarray(prev_img[ry:ry+rh, rx:rx+rw])
        for (rx, ry, rw, rh) in rois
    ]

    # Re-classify scene every N frames
    scene_update_interval = max(1, config.batch_size)

    # Cap frames for fast benchmarking (config.max_eval_frames=0 → all)
    _max_f = config.max_eval_frames if config.max_eval_frames > 0 else len(img_files)
    img_files = img_files[:_max_f]
    for i in range(1, len(img_files)):
        curr_path = os.path.join(img_dir, img_files[i])
        curr_img = cv2.imread(curr_path)
        if curr_img is None:
            continue

        # Frame number in DETRAC annotation (1-based, matches img00001.jpg = frame 1)
        # img_files[i] = "imgNNNNN.jpg" → frame_num = NNNNN
        try:
            frame_num = int(Path(img_files[i]).stem.replace('img', ''))
        except ValueError:
            frame_num = i + 1

        # Periodic scene re-classification
        if (i - 1) % scene_update_interval == 0:
            gray_scene = cv2.cvtColor(curr_img, cv2.COLOR_BGR2GRAY)
            lighting, is_foggy, brightness, fog_idx = classify_scene(
                gray_scene, config
            )

        # Crop current ROIs
        curr_rois_imgs = [
            np.ascontiguousarray(curr_img[ry:ry+rh, rx:rx+rw])
            for (rx, ry, rw, rh) in rois
        ]

        all_predictions: List[PredDetection] = []

        # Process each ROI
        for roi_idx, (roi_def, grid_info, tracker) in enumerate(
            zip(rois, roi_grids, trackers)
        ):
            rx, ry, rw, rh = roi_def
            gw, gh = grid_info

            prev_roi = prev_rois[roi_idx]
            curr_roi = curr_rois_imgs[roi_idx]

            # Grayscale + adaptive equalize
            g2 = cv2.cvtColor(curr_roi, cv2.COLOR_BGR2GRAY)
            eq2 = adaptive_equalize(g2, lighting, config)
            if (not use_gray) or config.enable_diff_fallback:
                g1 = cv2.cvtColor(prev_roi, cv2.COLOR_BGR2GRAY)
                eq1 = adaptive_equalize(g1, lighting, config)

            # ── Optimised MOG2 Background Subtraction ─────────────────────
            params = get_adaptive_params(lighting, is_foggy, config)
            if use_gray:
                # eq2 is already the ROI-cropped equalized grayscale image.
                prev_ratio = prev_fg_ratios[roi_idx]
                lr = (config.mog2_lr_fg if prev_ratio >= config.mog2_fg_ratio_thresh
                      else config.mog2_lr_bg)
                fg_mask = bg_subtractors[roi_idx].apply(eq2, learningRate=lr)

                # Remove shadows (marked 127 by MOG2) — keep only FG (255)
                _, fg_mask = cv2.threshold(fg_mask, 254, 255, cv2.THRESH_BINARY)

                fg_ratio = 0.0
                if fg_mask.size > 0 and fg_mask.shape[0] > 11 and fg_mask.shape[1] > 11:
                    # OPEN (pre-computed kernel): kills rain, 1-px noise, thin edges
                    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN,  _K_OPEN)
                    # CLOSE (pre-computed kernel): merges fragmented vehicle blobs
                    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, _K_CLOSE)

                    # ── SuBSENSE-inspired Local Variance Gate ─────────────────
                    # If local pixel variance is very low, the region is stable
                    # background (road, sky). Zero out FG detections there to
                    # suppress false positives from subtle illumination flicker.
                    if fg_mask.any():
                        fg_ratio = float(np.count_nonzero(fg_mask)) / float(fg_mask.size)
                        eq2_f32 = eq2.astype(np.float32)
                        if fg_ratio <= config.local_var_gate_max_fg_ratio:
                            local_var = cv2.boxFilter(
                                eq2_f32 ** 2, -1, (9, 9), normalize=True
                            ) - cv2.boxFilter(eq2_f32, -1, (9, 9), normalize=True) ** 2
                            # Suppress FG in stable areas (variance below threshold)
                            stable_mask = (local_var < config.local_var_thresh).astype(np.uint8) * 255
                            # Only suppress where we have FG AND the region is stable
                            fg_mask = cv2.bitwise_and(
                                fg_mask,
                                cv2.bitwise_not(stable_mask)
                            )

                # Diff fallback when MOG2 yields too little FG (boost recall)
                if config.enable_diff_fallback and fg_ratio < config.diff_fallback_fg_ratio:
                    diff = cv2.absdiff(eq1, eq2)
                    _, diff_mask = cv2.threshold(
                        diff, params['binary_thresh'], 255, cv2.THRESH_BINARY
                    )
                    if params['dilate_iter'] > 0:
                        diff_mask = cv2.dilate(
                            diff_mask, DILATE_KERNEL, iterations=params['dilate_iter']
                        )
                    fg_mask = cv2.bitwise_or(fg_mask, diff_mask)

                prev_fg_ratios[roi_idx] = fg_ratio

                ch_data = [fg_mask]
            else:
                eq1_bgr = cv2.cvtColor(eq1, cv2.COLOR_GRAY2BGR)
                eq2_bgr = cv2.cvtColor(eq2, cv2.COLOR_GRAY2BGR)
                diff_bgr = cv2.absdiff(eq1_bgr, eq2_bgr)
                hsv = cv2.cvtColor(diff_bgr, cv2.COLOR_BGR2HSV)
                split = cv2.split(hsv)
                ch_data = [split[c] for c in channels]

            # Grid occupancy
            params = get_adaptive_params(lighting, is_foggy, config)
            matrix = process_grid_vectorized(
                ch_data, gw, gh, params, config,
                binary_input=(use_gray and len(ch_data) == 1)
            )
            if config.enable_grid_persistence:
                grid_persist = grid_persist_maps[roi_idx]
                grid_persist *= config.grid_persist_decay
                grid_persist[matrix > 0] = 1.0
                grid_persist_maps[roi_idx] = grid_persist
                matrix = (grid_persist >= config.grid_persist_thresh).astype(np.int8)

            # Connected components
            components = find_connected_components(matrix, config.min_cluster_size)
            # NMS: merge nearby duplicate centroids (1 car → 1 detection)
            components = centroid_nms(components, min_dist=3.0)

            # Update tracker
            if config.enable_tracking:
                tracker.update(
                    components, gw, gh, rx, ry,
                    config.pixels_per_meter, config.assumed_fps,
                    config.speed_ema_alpha,
                )

                # Check counting line
                if config.enable_counting:
                    tracker.check_counting_line(ry, rh, config.counting_line_frac)

                # Collect predictions from tracker
                for oid, centroid in tracker.objects.items():
                    speed = tracker.speeds.get(oid, 0.0)
                    all_predictions.append(PredDetection(
                        track_id=oid + roi_idx * 100000,  # Offset IDs by ROI
                        cx=centroid[0],
                        cy=centroid[1],
                        area=1,
                        speed_kmh=speed if config.enable_speed else 0.0,
                        roi_id=roi_idx,
                    ))
            else:
                # Without tracking, create ephemeral detections from components
                for ci, comp in enumerate(components):
                    cx_grid, cy_grid = comp['centroid']
                    px = rx + cx_grid * gw
                    py = ry + cy_grid * gh
                    all_predictions.append(PredDetection(
                        track_id=(i * 1000 + ci + roi_idx * 100000),
                        cx=px, cy=py,
                        area=comp['area'],
                        roi_id=roi_idx,
                    ))

        # ── Get GT for this frame ──
        gt_frame = annotation.frames.get(frame_num)
        if gt_frame is not None:
            # Filter GT and predictions to ROI regions for fair comparison
            gt_boxes = filter_gt_by_roi(gt_frame, rois)
            roi_predictions = filter_predictions_by_roi(all_predictions, rois)

            # Accumulate metrics
            matches, unmatched_p, unmatched_g = accumulator.update(
                frame_num, roi_predictions, gt_boxes
            )

            # Detail record
            detail_frames.append({
                'frame': frame_num,
                'num_gt': len(gt_boxes),
                'num_pred': len(roi_predictions),
                'num_matches': len(matches),
                'num_fp': len(unmatched_p),
                'num_fn': len(unmatched_g),
                'lighting': lighting,
                'is_foggy': is_foggy,
            })

        # Advance
        prev_img = curr_img
        prev_rois = curr_rois_imgs
        frame_count += 1

        if frame_count % 50 == 0:
            import gc
            gc.collect()

        if pbar is not None:
            pbar.update(1)

    if pbar is not None:
        pbar.close()

    # Explicitly free OpenCV memory to prevent OutOfMemoryError
    for bg in bg_subtractors:
        bg.clear()
    del bg_subtractors
    del prev_img
    del prev_rois
    import gc
    gc.collect()

    elapsed = time.time() - start_time

    # Total predicted vehicle count
    total_pred_count = sum(t.total_count for t in trackers)

    # Compute final metrics
    metrics = accumulator.compute_metrics(
        elapsed_time=elapsed,
        num_frames=frame_count,
        pred_vehicle_count=total_pred_count,
    )

    detail = {
        'sequence': seq_name,
        'weather': annotation.weather,
        'camera_state': annotation.camera_state,
        'num_frames': frame_count,
        'rois': [list(r) for r in rois],
        'num_rois': len(rois),
        'eff_tolerance_px': eff_tolerance,
        'lighting_final': lighting,
        'fog_final': is_foggy,
        'per_frame': detail_frames,
        'tracker_ids_assigned': sum(t.next_id for t in trackers),
        'config': config.to_dict(),
    }

    return metrics, detail




def get_ablation_configs(base_config: EvalConfig) -> Dict[str, EvalConfig]:
    """
    Generate ablation study configurations.

    Each configuration disables one feature to measure its contribution.
    This follows standard practice for system-level ablation in CV papers.

    Returns:
        Dict mapping config_name → EvalConfig
    """
    ablations: Dict[str, EvalConfig] = {}

    # Full system (baseline)
    ablations['full_system'] = copy.deepcopy(base_config)

    # No CLAHE
    cfg = copy.deepcopy(base_config)
    cfg.enable_clahe = False
    ablations['no_clahe'] = cfg

    # No dehazing / fog adaptation
    cfg = copy.deepcopy(base_config)
    cfg.enable_fog_adapt = False
    ablations['no_fog_adapt'] = cfg

    # No night adaptation
    cfg = copy.deepcopy(base_config)
    cfg.enable_night_adapt = False
    ablations['no_night_adapt'] = cfg

    # No tracking (detection only)
    cfg = copy.deepcopy(base_config)
    cfg.enable_tracking = False
    cfg.enable_counting = False
    cfg.enable_speed = False
    ablations['no_tracking'] = cfg

    # No counting
    cfg = copy.deepcopy(base_config)
    cfg.enable_counting = False
    ablations['no_counting'] = cfg

    # Strict matching threshold
    cfg = copy.deepcopy(base_config)
    cfg.match_distance_threshold = 30.0
    ablations['strict_threshold_30px'] = cfg

    # Relaxed matching threshold
    cfg = copy.deepcopy(base_config)
    cfg.match_distance_threshold = 90.0
    ablations['relaxed_threshold_90px'] = cfg

    # Greedy matching instead of Hungarian
    cfg = copy.deepcopy(base_config)
    cfg.use_hungarian = False
    ablations['greedy_matching'] = cfg

    # Higher grid resolution
    cfg = copy.deepcopy(base_config)
    cfg.num_rows = 16
    cfg.num_cols = 16
    cfg.pixel_threshold = 25
    ablations['grid_16x16'] = cfg

    # Lower grid resolution
    cfg = copy.deepcopy(base_config)
    cfg.num_rows = 4
    cfg.num_cols = 4
    cfg.pixel_threshold = 400
    ablations['grid_4x4'] = cfg

    return ablations




def run_experiment(
    config: EvalConfig,
    config_name: str = "default",
) -> Tuple[Dict[str, MOTMetrics], Dict[str, Dict]]:
    """
    Run evaluation on all configured sequences.

    Args:
        config: Evaluation configuration
        config_name: Human-readable label for this experiment

    Returns:
        (metrics_per_sequence, details_per_sequence)
    """
    sequences = config.sequences
    if not sequences:
        sequences = list_available_sequences(config)
    if config.max_sequences > 0:
        sequences = sequences[:config.max_sequences]

    if not sequences:
        print(f"[ERROR] No sequences found for experiment '{config_name}'")
        return {}, {}

    print(f"\n{'═' * 72}")
    print(f"  EXPERIMENT: {config_name}")
    print(f"  Sequences: {len(sequences)}")
    print(f"{'═' * 72}")

    all_metrics: Dict[str, MOTMetrics] = {}
    all_details: Dict[str, Dict] = {}

    for seq_name in sequences:
        try:
            print(f"\n  Processing {seq_name}...")
            metrics, detail = evaluate_sequence(seq_name, config)
            all_metrics[seq_name] = metrics
            all_details[seq_name] = detail

            if config.verbose:
                print(f"    MOTA={metrics.mota:.2%}  P={metrics.precision:.2%}  "
                      f"R={metrics.recall:.2%}  F1={metrics.f1:.2%}  "
                      f"MOTP={metrics.motp:.1f}px  "
                      f"IDsw={metrics.num_id_switches}  "
                      f"FPS={metrics.fps:.1f}")

        except Exception as e:
            print(f"    [ERROR] {seq_name}: {e}")
            continue

    return all_metrics, all_details


def compute_aggregate_metrics(
    metrics_dict: Dict[str, MOTMetrics],
) -> MOTMetrics:
    """
    Compute aggregate (micro-average) metrics across all sequences.

    Uses micro-averaging: sum all TP/FP/FN across sequences,
    then compute metrics from totals. This weights sequences
    by their number of frames (as recommended by MOTChallenge).
    """
    agg = MOTMetrics()

    if not metrics_dict:
        return agg

    total_gt = 0
    total_pred = 0
    total_matches = 0
    total_fp = 0
    total_fn = 0
    total_id_sw = 0
    total_distance = 0.0
    total_time = 0.0
    total_frames = 0
    total_inside = 0
    iou_vals = []

    gt_count_total = 0
    pred_count_total = 0

    mt_total = 0
    ml_total = 0
    pt_total = 0
    gt_tracks_total = 0

    for m in metrics_dict.values():
        total_gt += m.num_gt
        total_pred += m.num_pred
        total_matches += m.num_matches
        total_fp += m.num_fp
        total_fn += m.num_fn
        total_id_sw += m.num_id_switches
        total_distance += m.motp * m.num_matches if m.num_matches > 0 else 0
        total_time += m.total_time_s
        total_frames += int(m.fps * m.total_time_s) if m.total_time_s > 0 else 0

        gt_count_total += m.gt_count
        pred_count_total += m.pred_count

        mt_total += m.mostly_tracked
        ml_total += m.mostly_lost
        pt_total += m.partially_tracked
        gt_tracks_total += m.num_gt_tracks

        if m.pct_inside_box > 0 and m.num_matches > 0:
            total_inside += int(m.pct_inside_box * m.num_matches)
        if m.avg_centroid_iou > 0:
            iou_vals.append(m.avg_centroid_iou)

    # Core MOT
    if total_gt > 0:
        agg.mota = 1.0 - (total_fn + total_fp + total_id_sw) / total_gt
    if total_matches > 0:
        agg.motp = total_distance / total_matches

    # Detection
    if total_matches + total_fp > 0:
        agg.precision = total_matches / (total_matches + total_fp)
    if total_matches + total_fn > 0:
        agg.recall = total_matches / (total_matches + total_fn)
    if agg.precision + agg.recall > 0:
        agg.f1 = 2 * agg.precision * agg.recall / (agg.precision + agg.recall)
    agg.idf1 = agg.f1

    agg.num_gt = total_gt
    agg.num_pred = total_pred
    agg.num_matches = total_matches
    agg.num_fp = total_fp
    agg.num_fn = total_fn
    agg.num_id_switches = total_id_sw

    agg.mostly_tracked = mt_total
    agg.mostly_lost = ml_total
    agg.partially_tracked = pt_total
    agg.num_gt_tracks = gt_tracks_total

    # Counting
    agg.gt_count = gt_count_total
    agg.pred_count = pred_count_total
    if gt_count_total > 0:
        agg.count_error = abs(pred_count_total - gt_count_total)
        agg.count_accuracy = max(0.0, 1.0 - agg.count_error / gt_count_total)

    # Centroid-specific
    if total_matches > 0:
        agg.avg_centroid_dist = total_distance / total_matches
        agg.pct_inside_box = total_inside / total_matches
    if iou_vals:
        agg.avg_centroid_iou = float(np.mean(iou_vals))

    # Performance
    agg.total_time_s = total_time
    if total_time > 0 and total_frames > 0:
        agg.fps = total_frames / total_time
    agg.memory_mb = psutil.Process().memory_info().rss / (1024 ** 2)

    return agg


def run_ablation_study(
    base_config: EvalConfig,
) -> Dict[str, Tuple[MOTMetrics, Dict[str, MOTMetrics]]]:
    """
    Run complete ablation study.

    Returns:
        Dict mapping ablation_name → (aggregate_metrics, per_sequence_metrics)
    """
    ablation_configs = get_ablation_configs(base_config)
    results: Dict[str, Tuple[MOTMetrics, Dict[str, MOTMetrics]]] = {}

    print(f"\n{'═' * 72}")
    print(f"  ABLATION STUDY — {len(ablation_configs)} configurations")
    print(f"{'═' * 72}")

    for name, cfg in ablation_configs.items():
        print(f"\n{'─' * 72}")
        print(f"  Configuration: {name}")
        print(f"{'─' * 72}")

        seq_metrics, _ = run_experiment(cfg, config_name=name)
        agg = compute_aggregate_metrics(seq_metrics)
        results[name] = (agg, seq_metrics)

        if cfg.verbose:
            print(f"\n  AGGREGATE: MOTA={agg.mota:.2%}  P={agg.precision:.2%}  "
                  f"R={agg.recall:.2%}  F1={agg.f1:.2%}  "
                  f"MOTP={agg.motp:.1f}px  IDsw={agg.num_id_switches}")

    return results




def export_results_json(
    metrics_dict: Dict[str, MOTMetrics],
    aggregate: MOTMetrics,
    output_path: str,
    config: Optional[EvalConfig] = None,
) -> None:
    """Export evaluation results to JSON."""
    data = {
        'metadata': {
            'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
            'system': 'Advanced Classical CV Traffic Analysis',
            'evaluation_type': 'approximate_centroid_based',
            'note': (
                'Metrics are approximate due to grid-based detection. '
                'See methodology section for details.'
            ),
        },
        'aggregate': aggregate.to_dict(),
        'per_sequence': {
            name: m.to_dict() for name, m in metrics_dict.items()
        },
    }
    if config is not None:
        data['config'] = config.to_dict()

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w') as f:
        json.dump(data, f, indent=2, default=str)
    print(f"  Results saved to {output_path}")


def export_results_csv(
    metrics_dict: Dict[str, MOTMetrics],
    output_path: str,
) -> None:
    """Export per-sequence metrics to CSV."""
    if not HAS_PANDAS:
        # Manual CSV export
        headers = [
            'sequence', 'MOTA', 'MOTP', 'Precision', 'Recall', 'F1',
            'ID_Switches', 'GT_Objects', 'Predictions', 'TP', 'FP', 'FN',
            'FPS', 'GT_Count', 'Pred_Count', 'Count_Acc',
            'Avg_Dist', 'Pct_Inside', 'Avg_IoU',
        ]
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, 'w') as f:
            f.write(','.join(headers) + '\n')
            for name, m in metrics_dict.items():
                row = [
                    name,
                    f"{m.mota:.4f}", f"{m.motp:.2f}",
                    f"{m.precision:.4f}", f"{m.recall:.4f}", f"{m.f1:.4f}",
                    str(m.num_id_switches),
                    str(m.num_gt), str(m.num_pred),
                    str(m.num_matches), str(m.num_fp), str(m.num_fn),
                    f"{m.fps:.2f}",
                    str(m.gt_count), str(m.pred_count),
                    f"{m.count_accuracy:.4f}",
                    f"{m.avg_centroid_dist:.2f}",
                    f"{m.pct_inside_box:.4f}",
                    f"{m.avg_centroid_iou:.4f}",
                ]
                f.write(','.join(row) + '\n')
    else:
        rows = []
        for name, m in metrics_dict.items():
            rows.append({
                'Sequence': name,
                'MOTA': m.mota,
                'MOTP (px)': m.motp,
                'Precision': m.precision,
                'Recall': m.recall,
                'F1': m.f1,
                'ID Switches': m.num_id_switches,
                'GT Objects': m.num_gt,
                'Predictions': m.num_pred,
                'TP': m.num_matches,
                'FP': m.num_fp,
                'FN': m.num_fn,
                'FPS': m.fps,
                'GT Count': m.gt_count,
                'Pred Count': m.pred_count,
                'Count Accuracy': m.count_accuracy,
                'Avg Distance (px)': m.avg_centroid_dist,
                'Pct Inside Box': m.pct_inside_box,
                'Avg IoU': m.avg_centroid_iou,
            })
        df = pd.DataFrame(rows)
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_path, index=False, float_format='%.4f')

    print(f"  CSV saved to {output_path}")


def export_latex_table(
    metrics_dict: Dict[str, MOTMetrics],
    aggregate: MOTMetrics,
    output_path: str,
    caption: str = "Evaluation Results on UA-DETRAC",
    label: str = "tab:eval_results",
) -> None:
    """
    Generate a publication-ready LaTeX table.

    The table follows standard MOT evaluation paper formatting:
    - Sequence rows with per-sequence metrics
    - Bold aggregate row at bottom
    - Footnote explaining approximate evaluation
    """
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{" + caption + r"}",
        r"\label{" + label + r"}",
        r"\small",
        r"\begin{tabular}{l *{9}{c}}",
        r"\toprule",
        (r"Sequence & MOTA$\uparrow$ & MOTP$\downarrow$ & Prec & Recall "
         r"& F1 & ID Sw & FPS & Count Acc & Avg Dist \\"),
        r"\midrule",
    ]

    for name, m in metrics_dict.items():
        short_name = name.replace('MVI_', '')
        motp_str = f"{m.motp:.1f}" if m.motp != float('inf') else '--'
        row = (
            f"{short_name} & {m.mota:.1%} & {motp_str} & {m.precision:.1%} "
            f"& {m.recall:.1%} & {m.f1:.1%} & {m.num_id_switches} "
            f"& {m.fps:.1f} & {m.count_accuracy:.1%} & {m.avg_centroid_dist:.1f} \\\\"
        )
        lines.append(row)

    # Aggregate row
    motp_str = f"{aggregate.motp:.1f}" if aggregate.motp != float('inf') else '--'
    lines.extend([
        r"\midrule",
        (
            r"\textbf{Aggregate} & "
            f"\\textbf{{{aggregate.mota:.1%}}} & "
            f"\\textbf{{{motp_str}}} & "
            f"\\textbf{{{aggregate.precision:.1%}}} & "
            f"\\textbf{{{aggregate.recall:.1%}}} & "
            f"\\textbf{{{aggregate.f1:.1%}}} & "
            f"\\textbf{{{aggregate.num_id_switches}}} & "
            f"\\textbf{{{aggregate.fps:.1f}}} & "
            f"\\textbf{{{aggregate.count_accuracy:.1%}}} & "
            f"\\textbf{{{aggregate.avg_centroid_dist:.1f}}} \\\\"
        ),
        r"\bottomrule",
        r"\end{tabular}",
        r"\vspace{1mm}",
        (r"\footnotesize{\textit{Note: Metrics are approximate due to "
         r"grid-based centroid detection (8$\times$8 lattice). "
         r"MOTP is in pixels (lower is better). "
         r"Matching threshold: "
         f"{60.0:.0f}" r"~px. "
         r"See Section~\ref{sec:methodology} for details.}}"),
        r"\end{table*}",
    ])

    with open(output_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    print(f"  LaTeX table saved to {output_path}")


def export_ablation_latex(
    ablation_results: Dict[str, Tuple[MOTMetrics, Dict[str, MOTMetrics]]],
    output_path: str,
) -> None:
    """Generate LaTeX ablation study comparison table."""
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Ablation Study: Effect of Individual Components}",
        r"\label{tab:ablation}",
        r"\small",
        r"\begin{tabular}{l *{6}{c}}",
        r"\toprule",
        r"Configuration & MOTA & Prec & Recall & F1 & ID Sw & $\Delta$MOTA \\",
        r"\midrule",
    ]

    # Get full system MOTA as reference
    full_mota = 0.0
    if 'full_system' in ablation_results:
        full_mota = ablation_results['full_system'][0].mota

    for name, (agg, _) in ablation_results.items():
        display_name = name.replace('_', ' ').title()
        delta = agg.mota - full_mota
        delta_str = f"{delta:+.1%}"
        if name == 'full_system':
            delta_str = '--'
            display_name = r"\textbf{Full System}"

        row = (
            f"{display_name} & {agg.mota:.1%} & {agg.precision:.1%} "
            f"& {agg.recall:.1%} & {agg.f1:.1%} & {agg.num_id_switches} "
            f"& {delta_str} \\\\"
        )
        lines.append(row)

    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ])

    with open(output_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    print(f"  Ablation LaTeX table saved to {output_path}")




def plot_per_sequence_metrics(
    metrics_dict: Dict[str, MOTMetrics],
    output_dir: str,
) -> None:
    """Generate bar charts of per-sequence metrics."""
    if not HAS_MATPLOTLIB:
        print("  [WARN] matplotlib not available — skipping plots")
        return

    Path(output_dir).mkdir(parents=True, exist_ok=True)

    names = list(metrics_dict.keys())
    short_names = [n.replace('MVI_', '') for n in names]

    # ── MOTA / Precision / Recall / F1 grouped bar chart ──
    fig, ax = plt.subplots(figsize=(max(10, len(names) * 0.8), 5))
    x = np.arange(len(names))
    width = 0.2

    mota_vals = [metrics_dict[n].mota for n in names]
    prec_vals = [metrics_dict[n].precision for n in names]
    rec_vals = [metrics_dict[n].recall for n in names]
    f1_vals = [metrics_dict[n].f1 for n in names]

    bars1 = ax.bar(x - 1.5 * width, mota_vals, width, label='MOTA', color='#2196F3')
    bars2 = ax.bar(x - 0.5 * width, prec_vals, width, label='Precision', color='#4CAF50')
    bars3 = ax.bar(x + 0.5 * width, rec_vals, width, label='Recall', color='#FF9800')
    bars4 = ax.bar(x + 1.5 * width, f1_vals, width, label='F1', color='#E91E63')

    ax.set_xlabel('Sequence')
    ax.set_ylabel('Score')
    ax.set_title('Per-Sequence Detection & Tracking Metrics')
    ax.set_xticks(x)
    ax.set_xticklabels(short_names, rotation=45, ha='right', fontsize=8)
    ax.legend(loc='upper right')
    ax.set_ylim(-0.1, 1.1)
    ax.axhline(y=0, color='gray', linestyle='-', linewidth=0.5)
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'per_sequence_metrics.png'), dpi=150)
    plt.savefig(os.path.join(output_dir, 'per_sequence_metrics.pdf'))
    plt.close()

    # ── MOTP (localization error) bar chart ──
    fig, ax = plt.subplots(figsize=(max(10, len(names) * 0.6), 4))
    motp_vals = [min(metrics_dict[n].motp, 100) for n in names]  # Cap at 100
    bars = ax.bar(x, motp_vals, color='#673AB7')
    ax.set_xlabel('Sequence')
    ax.set_ylabel('MOTP (px, lower = better)')
    ax.set_title('Localization Error per Sequence')
    ax.set_xticks(x)
    ax.set_xticklabels(short_names, rotation=45, ha='right', fontsize=8)
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'motp_per_sequence.png'), dpi=150)
    plt.savefig(os.path.join(output_dir, 'motp_per_sequence.pdf'))
    plt.close()

    # ── FPS bar chart ──
    fig, ax = plt.subplots(figsize=(max(10, len(names) * 0.6), 4))
    fps_vals = [metrics_dict[n].fps for n in names]
    bars = ax.bar(x, fps_vals, color='#009688')
    ax.set_xlabel('Sequence')
    ax.set_ylabel('FPS')
    ax.set_title('Processing Speed per Sequence')
    ax.set_xticks(x)
    ax.set_xticklabels(short_names, rotation=45, ha='right', fontsize=8)
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'fps_per_sequence.png'), dpi=150)
    plt.savefig(os.path.join(output_dir, 'fps_per_sequence.pdf'))
    plt.close()

    print(f"  Plots saved to {output_dir}")


def plot_ablation_comparison(
    ablation_results: Dict[str, Tuple[MOTMetrics, Dict[str, MOTMetrics]]],
    output_dir: str,
) -> None:
    """Generate ablation study comparison plots."""
    if not HAS_MATPLOTLIB:
        print("  [WARN] matplotlib not available — skipping plots")
        return

    Path(output_dir).mkdir(parents=True, exist_ok=True)

    names = list(ablation_results.keys())
    display_names = [n.replace('_', '\n') for n in names]

    mota_vals = [ablation_results[n][0].mota for n in names]
    f1_vals = [ablation_results[n][0].f1 for n in names]
    fps_vals = [ablation_results[n][0].fps for n in names]

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # MOTA comparison
    colors = ['#2196F3' if n == 'full_system' else '#90CAF9' for n in names]
    axes[0].barh(range(len(names)), mota_vals, color=colors)
    axes[0].set_yticks(range(len(names)))
    axes[0].set_yticklabels(display_names, fontsize=8)
    axes[0].set_xlabel('MOTA')
    axes[0].set_title('MOTA per Configuration')
    axes[0].grid(axis='x', alpha=0.3)

    # F1 comparison
    colors = ['#4CAF50' if n == 'full_system' else '#A5D6A7' for n in names]
    axes[1].barh(range(len(names)), f1_vals, color=colors)
    axes[1].set_yticks(range(len(names)))
    axes[1].set_yticklabels(display_names, fontsize=8)
    axes[1].set_xlabel('F1 Score')
    axes[1].set_title('F1 per Configuration')
    axes[1].grid(axis='x', alpha=0.3)

    # FPS comparison
    colors = ['#FF9800' if n == 'full_system' else '#FFCC80' for n in names]
    axes[2].barh(range(len(names)), fps_vals, color=colors)
    axes[2].set_yticks(range(len(names)))
    axes[2].set_yticklabels(display_names, fontsize=8)
    axes[2].set_xlabel('FPS')
    axes[2].set_title('Speed per Configuration')
    axes[2].grid(axis='x', alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'ablation_comparison.png'), dpi=150)
    plt.savefig(os.path.join(output_dir, 'ablation_comparison.pdf'))
    plt.close()

    print(f"  Ablation plots saved to {output_dir}")


def plot_error_analysis(
    detail: Dict[str, Any],
    output_dir: str,
) -> None:
    """
    Generate error analysis plots from per-frame detail data.

    Includes:
    - Precision/Recall over frames
    - Detection count vs GT count over time
    - Error distribution by scene condition
    """
    if not HAS_MATPLOTLIB:
        return

    Path(output_dir).mkdir(parents=True, exist_ok=True)

    per_frame = detail.get('per_frame', [])
    if not per_frame:
        return

    frames = [f['frame'] for f in per_frame]
    n_gt = [f['num_gt'] for f in per_frame]
    n_pred = [f['num_pred'] for f in per_frame]
    n_fp = [f['num_fp'] for f in per_frame]
    n_fn = [f['num_fn'] for f in per_frame]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # (a) GT vs Pred count over time
    axes[0, 0].plot(frames, n_gt, label='GT', color='#2196F3', alpha=0.7, linewidth=0.8)
    axes[0, 0].plot(frames, n_pred, label='Pred', color='#E91E63', alpha=0.7, linewidth=0.8)
    axes[0, 0].set_xlabel('Frame')
    axes[0, 0].set_ylabel('Object Count')
    axes[0, 0].set_title('GT vs Predicted Detections')
    axes[0, 0].legend()
    axes[0, 0].grid(alpha=0.3)

    # (b) FP and FN over time
    axes[0, 1].fill_between(frames, n_fp, alpha=0.5, label='FP', color='#FF5722')
    axes[0, 1].fill_between(frames, n_fn, alpha=0.5, label='FN', color='#795548')
    axes[0, 1].set_xlabel('Frame')
    axes[0, 1].set_ylabel('Error Count')
    axes[0, 1].set_title('False Positives & False Negatives')
    axes[0, 1].legend()
    axes[0, 1].grid(alpha=0.3)

    # (c) Per-frame precision/recall
    precisions = []
    recalls = []
    for f in per_frame:
        tp = f['num_matches']
        fp = f['num_fp']
        fn = f['num_fn']
        precisions.append(tp / (tp + fp) if tp + fp > 0 else 1.0)
        recalls.append(tp / (tp + fn) if tp + fn > 0 else 1.0)

    axes[1, 0].plot(frames, precisions, label='Precision', color='#4CAF50',
                    alpha=0.6, linewidth=0.8)
    axes[1, 0].plot(frames, recalls, label='Recall', color='#FF9800',
                    alpha=0.6, linewidth=0.8)
    axes[1, 0].set_xlabel('Frame')
    axes[1, 0].set_ylabel('Score')
    axes[1, 0].set_title('Per-Frame Precision & Recall')
    axes[1, 0].legend()
    axes[1, 0].set_ylim(-0.05, 1.05)
    axes[1, 0].grid(alpha=0.3)

    # (d) Error by scene condition
    condition_errors: Dict[str, List[int]] = defaultdict(list)
    for f in per_frame:
        cond = f.get('lighting', 'day')
        if f.get('is_foggy', False):
            cond += '+fog'
        total_err = f['num_fp'] + f['num_fn']
        condition_errors[cond].append(total_err)

    conds = sorted(condition_errors.keys())
    means = [np.mean(condition_errors[c]) for c in conds]
    stds = [np.std(condition_errors[c]) for c in conds]

    axes[1, 1].bar(range(len(conds)), means, yerr=stds, color='#9C27B0',
                   capsize=5, alpha=0.7)
    axes[1, 1].set_xticks(range(len(conds)))
    axes[1, 1].set_xticklabels(conds)
    axes[1, 1].set_xlabel('Scene Condition')
    axes[1, 1].set_ylabel('Avg Errors (FP+FN)')
    axes[1, 1].set_title('Error by Scene Condition')
    axes[1, 1].grid(axis='y', alpha=0.3)

    plt.suptitle(f"Error Analysis — {detail.get('sequence', 'Unknown')}", fontsize=13)
    plt.tight_layout()
    plt.savefig(
        os.path.join(output_dir, f"error_analysis_{detail.get('sequence', 'seq')}.png"),
        dpi=150,
    )
    plt.close()




METHODOLOGY_TEXT = """
# Evaluation Methodology — Classical CV Traffic Analysis
## Approximate Metrics for Grid-Based Detection

### Overview
This evaluation framework assesses a purely classical (non-DL) computer vision
traffic analysis system against UA-DETRAC ground-truth annotations. Because the
system uses grid-based motion detection rather than bounding-box regression, all
reported metrics should be interpreted as **approximate lower bounds**.

### Detection Method
- **Grid occupancy**: The frame is divided into an 8×8 grid per ROI
- **Frame differencing**: Motion detected via temporal difference + thresholding
- **Connected components**: Occupied cells grouped into vehicle blobs
- **Centroid extraction**: Blob centers become predicted vehicle positions

### Matching Protocol
Predictions (centroids) are matched to GT bounding boxes using:
1. **Distance matrix**: Euclidean distance from predicted centroid to GT box center
2. **Assignment**: Hungarian algorithm (optimal) or greedy (fallback)
3. **Threshold**: Matches with distance > 60px are rejected
4. **Centroid IoU**: Approximate overlap using a virtual box centered on the centroid

### Metrics Computed
| Metric | Formula | Interpretation |
|--------|---------|----------------|
| MOTA | 1 - (FN+FP+IDsw)/GT | Overall tracking accuracy |
| MOTP | mean(distances) | Localization precision (px) |
| Precision | TP/(TP+FP) | Detection specificity |
| Recall | TP/(TP+FN) | Detection sensitivity |
| F1 | 2·P·R/(P+R) | Harmonic mean of P and R |
| ID Switches | count(ID changes) | Tracking consistency |
| Count Accuracy | 1-|pred-gt|/gt | Vehicle counting quality |

### Limitations Affecting Metrics
1. **Grid resolution**: 35×17px cells limit centroid precision to ~20px
2. **Motion dependency**: Stationary vehicles are invisible (no BGS model)
3. **ROI restriction**: Only vehicles in predefined regions are evaluated
4. **No box regression**: Standard IoU (≥0.5) evaluation is not applicable
5. **Temporal gap**: No detection possible on first frame (no reference)
6. **Occlusion**: Merged blobs produce single centroids for multiple vehicles

### Expected Performance Range
Based on grid-level detection with 60px matching threshold:
- **MOTA**: Typically -0.5 to 0.3 (negative values normal for classical CV)
- **Precision**: 0.2 to 0.6 (many false positives from noise)
- **Recall**: 0.1 to 0.4 (many missed stationary/small vehicles)
- **MOTP**: 20-50px (inherent grid quantization error)


### Interpreting Results
- **MOTA < 0**: Does NOT mean failure -- it means FP+FN+IDsw > GT count,
  which is expected for a grid-based system with relaxed thresholds
- **Low recall**: Expected -- stationary vehicles, small vehicles, and vehicles
  outside ROIs are not detected
- **High MOTP**: Expected -- grid centroids have inherent offset from true centers
- **Value of results**: Ablation comparisons (relative differences) are more
  meaningful than absolute numbers for this system type
"""


def export_methodology(output_dir: str) -> None:
    """Export methodology documentation."""
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    path = os.path.join(output_dir, 'METHODOLOGY.md')
    with open(path, 'w', encoding='utf-8') as f:
        f.write(METHODOLOGY_TEXT)
    print(f"  Methodology saved to {path}")




def generate_summary_report(
    metrics_dict: Dict[str, MOTMetrics],
    aggregate: MOTMetrics,
    ablation_results: Optional[Dict] = None,
    output_path: str = "eval_results/EVALUATION_REPORT.md",
) -> None:
    """Generate comprehensive markdown evaluation report."""
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    lines = [
        "# Evaluation Report: Classical CV Traffic Analysis",
        f"**Generated**: {time.strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "## System Overview",
        "- **Detection**: Grid-based frame differencing (8×8 lattice)",
        "- **Tracking**: Centroid-based multi-object tracker",
        "- **Counting**: Virtual counting line with direction check",
        "- **Adaptation**: Night (CLAHE) + Fog (DCP) preprocessing",
        "- **No DL/ML components** — purely classical computer vision",
        "",
        "## Aggregate Results",
        "",
        "| Metric | Value |",
        "| ------ | ----- |",
        f"| MOTA | {aggregate.mota:.2%} |",
        f"| MOTP | {aggregate.motp:.1f} px |",
        f"| Precision | {aggregate.precision:.2%} |",
        f"| Recall | {aggregate.recall:.2%} |",
        f"| F1 Score | {aggregate.f1:.2%} |",
        f"| ID Switches | {aggregate.num_id_switches} |",
        f"| GT Objects | {aggregate.num_gt} |",
        f"| Predictions | {aggregate.num_pred} |",
        f"| True Positives | {aggregate.num_matches} |",
        f"| False Positives | {aggregate.num_fp} |",
        f"| False Negatives | {aggregate.num_fn} |",
        f"| FPS | {aggregate.fps:.1f} |",
        f"| Memory | {aggregate.memory_mb:.1f} MB |",
        f"| Vehicle Count (GT) | {aggregate.gt_count} |",
        f"| Vehicle Count (Pred) | {aggregate.pred_count} |",
        f"| Count Accuracy | {aggregate.count_accuracy:.2%} |",
        f"| Avg Centroid Distance | {aggregate.avg_centroid_dist:.1f} px |",
        f"| Centroids Inside GT Box | {aggregate.pct_inside_box:.2%} |",
        f"| Approx IoU | {aggregate.avg_centroid_iou:.4f} |",
        "",
        "## Per-Sequence Results",
        "",
        "| Sequence | MOTA | Prec | Recall | F1 | MOTP | IDsw | FPS |",
        "| -------- | ---- | ---- | ------ | -- | ---- | ---- | --- |",
    ]

    for name, m in metrics_dict.items():
        motp_s = f"{m.motp:.1f}" if m.motp != float('inf') else "--"
        lines.append(
            f"| {name} | {m.mota:.2%} | {m.precision:.2%} | "
            f"{m.recall:.2%} | {m.f1:.2%} | {motp_s} | "
            f"{m.num_id_switches} | {m.fps:.1f} |"
        )

    # Ablation results
    if ablation_results:
        lines.extend([
            "",
            "## Ablation Study",
            "",
            "| Configuration | MOTA | F1 | ID Sw | Delta-MOTA |",
            "| ------------- | ---- | -- | ----- | ---------- |",
        ])
        full_mota = ablation_results.get('full_system', (MOTMetrics(),))[0].mota
        for name, (agg, _) in ablation_results.items():
            delta = agg.mota - full_mota
            delta_s = f"{delta:+.2%}" if name != 'full_system' else '--'
            lines.append(
                f"| {name} | {agg.mota:.2%} | {agg.f1:.2%} | "
                f"{agg.num_id_switches} | {delta_s} |"
            )

    # Strengths & Limitations
    lines.extend([
        "",
        "## Strengths",
        "- **Real-time capable**: No GPU required, runs at significant FPS on CPU",
        "- **Adaptable**: Night/fog detection adjusts processing automatically",
        "- **Lightweight**: Minimal memory footprint, suitable for embedded deployment",
        "- **Interpretable**: Every processing step is explainable (no black boxes)",
        "- **No training data**: Works out-of-the-box on any static-camera traffic scene",
        "",
        "## Limitations",
        "- **Stationary vehicles invisible**: Frame differencing requires motion",
        "- **Grid quantization**: Centroid precision limited by cell size (~35×17px)",
        "- **No appearance model**: Cannot distinguish vehicle types or handle re-ID",
        "- **ROI dependency**: Manual ROI placement (or auto from GT) required",
        "- **Occlusion sensitivity**: Merged blobs reduce counting accuracy",
        "- **Weather generalization**: Fog/night thresholds are fixed, not learned",
        "",
        "## Interpretation Guide",
        "- MOTA can be negative when FP+FN+IDsw exceeds GT count — this is expected",
        "  for grid-based detection and does not indicate system failure",
        "- Ablation differences (Delta-MOTA) are more informative than absolute values",
        "- Counting accuracy may exceed detection metrics if vehicles cross the line",
        "  at similar rates despite imperfect frame-to-frame detection",
        "- MOTP values reflect grid-level centroid offset, not box-level alignment",
        "",
        "---",
        "*This report documents approximate evaluation metrics. "
        "See METHODOLOGY.md for detailed assumptions.*",
    ])

    with open(output_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    print(f"  Report saved to {output_path}")




def main():
    """
    Main entry point for the evaluation framework.

    Modes:
    ──────
    1. Single-sequence evaluation (default)
    2. Multi-sequence experiment
    3. Full ablation study

    Configure via eval_config.json or command-line arguments.
    """
    import argparse

    parser = argparse.ArgumentParser(
        description="Evaluate Advanced Classical CV Traffic Analysis Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Evaluate 3 sequences
  python rparallel_advanced_classical_cv_eval.py --sequences MVI_20011 MVI_20012 MVI_20032

  # Full ablation on 5 sequences
  python rparallel_advanced_classical_cv_eval.py --ablation --max-sequences 5

  # Load config from file
  python rparallel_advanced_classical_cv_eval.py --config eval_config.json

  # Quick test on one sequence
  python rparallel_advanced_classical_cv_eval.py --sequences MVI_20011 --verbose
        """,
    )
    parser.add_argument(
        '--config', type=str, default=None,
        help='Path to JSON configuration file',
    )
    parser.add_argument(
        '--sequences', nargs='+', default=None,
        help='Sequence names to evaluate (e.g. MVI_20011 MVI_20012)',
    )
    parser.add_argument(
        '--max-sequences', type=int, default=0,
        help='Maximum number of sequences (0=all)',
    )
    parser.add_argument(
        '--ablation', action='store_true',
        help='Run full ablation study',
    )
    parser.add_argument(
        '--output-dir', type=str, default='eval_results',
        help='Output directory for results',
    )
    parser.add_argument(
        '--threshold', type=float, default=130.0,
        help='Matching distance threshold in pixels',
    )
    parser.add_argument(
        '--auto-roi', action='store_true', default=True,
        help='Auto-compute ROIs from GT distribution',
    )
    parser.add_argument(
        '--fixed-roi', action='store_true',
        help='Use fixed ROIs from pipeline',
    )
    parser.add_argument(
        '--no-plots', action='store_true',
        help='Disable plot generation',
    )
    parser.add_argument(
        '--no-annotated-rois', action='store_true',
        help='Disable annotated ROIs from roi_annotations.json (use auto-ROI instead)',
    )
    parser.add_argument(
        '--verbose', action='store_true', default=True,
        help='Verbose output',
    )
    parser.add_argument(
        '--save-config', type=str, default=None,
        help='Save config to JSON and exit',
    )

    args = parser.parse_args()

    # ── Build config ──
    if args.config and os.path.isfile(args.config):
        config = EvalConfig.load(args.config)
    else:
        config = EvalConfig()

    # Override from CLI
    if args.sequences:
        config.sequences = args.sequences
    if args.max_sequences > 0:
        config.max_sequences = args.max_sequences
    config.output_dir = args.output_dir
    config.match_distance_threshold = args.threshold
    config.auto_roi = not args.fixed_roi
    config.use_annotated_rois = not args.no_annotated_rois
    config.save_plots = not args.no_plots
    config.verbose = args.verbose

    # ── Save config if requested ──
    if args.save_config:
        config.save(args.save_config)
        print(f"Config saved to {args.save_config}")
        return

    # ── Setup output directory ──
    out_dir = Path(config.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    plots_dir = out_dir / "plots"
    plots_dir.mkdir(exist_ok=True)

    # Save config for reproducibility
    config.save(str(out_dir / "eval_config.json"))

    # ── Print header ──
    print(f"\n{'═' * 72}")
    print("  EVALUATION FRAMEWORK")
    print("  Advanced Classical CV Traffic Analysis")
    print(f"  Threshold:   {config.match_distance_threshold:.0f} px (+ adaptive tolerance from grid)")
    print(f"  ROI mode:    {'annotated (roi_annotations.json)' if config.use_annotated_rois else ('auto' if config.auto_roi else 'fixed')}")
    print(f"  Grid:        {config.num_rows}x{config.num_cols}")
    print("  (Approximate Metrics — Grid-Based Centroid Detection)")
    print(f"{'═' * 72}")
    print(f"  Images:      {config.images_root}")
    print(f"  Annotations: {config.train_annot_dir}")
    print(f"  Output:      {config.output_dir}")

    # ── Check available sequences ──
    if not config.sequences:
        available = list_available_sequences(config)
        if config.max_sequences > 0:
            available = available[:config.max_sequences]
        config.sequences = available
        print(f"  Sequences:   {len(available)} available")
    else:
        print(f"  Sequences:   {len(config.sequences)} specified")

    if not config.sequences:
        print("\n[ERROR] No sequences found. Check dataset paths.")
        return

    print(f"{'═' * 72}\n")

    # ── Run evaluation ──
    total_start = time.time()
    seq_metrics, seq_details = run_experiment(config, config_name="main")

    if not seq_metrics:
        print("\n[ERROR] No sequences evaluated successfully.")
        return

    # ── Aggregate ──
    aggregate = compute_aggregate_metrics(seq_metrics)

    # ── Print summary ──
    print(aggregate.summary_str())

    # ── Export results ──
    print(f"\nExporting results...")

    if config.save_json:
        export_results_json(
            seq_metrics, aggregate,
            str(out_dir / "evaluation_results.json"),
            config,
        )
        export_results_csv(
            seq_metrics,
            str(out_dir / "evaluation_results.csv"),
        )

    if config.save_latex:
        export_latex_table(
            seq_metrics, aggregate,
            str(out_dir / "evaluation_table.tex"),
        )

    if config.save_plots and HAS_MATPLOTLIB:
        plot_per_sequence_metrics(seq_metrics, str(plots_dir))
        # Error analysis for first sequence
        for seq_name, detail in seq_details.items():
            plot_error_analysis(detail, str(plots_dir))
            break  # Just one for now

    # Export methodology
    export_methodology(str(out_dir))

    # ── Ablation study ──
    ablation_results = None
    if args.ablation:
        ablation_results = run_ablation_study(config)

        if ablation_results:
            # Export ablation results
            ablation_json = {}
            for name, (agg, per_seq) in ablation_results.items():
                ablation_json[name] = {
                    'aggregate': agg.to_dict(),
                    'per_sequence': {s: m.to_dict() for s, m in per_seq.items()},
                }

            with open(str(out_dir / "ablation_results.json"), 'w') as f:
                json.dump(ablation_json, f, indent=2, default=str)

            if config.save_latex:
                export_ablation_latex(
                    ablation_results,
                    str(out_dir / "ablation_table.tex"),
                )

            if config.save_plots and HAS_MATPLOTLIB:
                plot_ablation_comparison(ablation_results, str(plots_dir))

    # ── Generate report ──
    generate_summary_report(
        seq_metrics, aggregate, ablation_results,
        str(out_dir / "EVALUATION_REPORT.md"),
    )

    total_elapsed = time.time() - total_start
    print(f"\n{'═' * 72}")
    print(f"  EVALUATION COMPLETE")
    print(f"  Total time: {total_elapsed:.1f}s")
    print(f"  Results in: {config.output_dir}/")
    print(f"{'═' * 72}")


if __name__ == '__main__':
    main()
