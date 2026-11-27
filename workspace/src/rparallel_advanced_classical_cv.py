"""
Advanced Classical Computer Vision Traffic Analysis Pipeline.
Fast grid-based detection with scene adaptation (Night/Fog).
"""

import cv2
import numpy as np
import psutil
import time
import os
import json
import threading
from functools import wraps
from collections import defaultdict, OrderedDict
from tqdm import tqdm
from multiprocessing import Pool, cpu_count
import atexit
from pathlib import Path
from queue import Queue
import math



LOG_DIR = Path("comparison_report/profile_logs")
LOG_DIR.mkdir(parents=True, exist_ok=True)

# ── Detection thresholds (day mode defaults) ──
PIXEL_THRESHOLD     = 150           # Cells need ≥150 white px to count as occupied (was 100)
BLUR_KERNEL_DAY     = (5, 5)
BLUR_KERNEL_FOG     = (7, 7)
BINARY_THRESH_DAY   = 90            # Higher → fewer false positives in day (was 75)
BINARY_THRESH_NIGHT = 30            # Lower threshold for night visibility
DILATE_ITER_DAY     = 2             # Reduced dilation to avoid over-merging (was 3)
DILATE_ITER_NIGHT   = 4             # Extra dilation for sparse night features

# ── Scene classification thresholds ──
BRIGHTNESS_NIGHT = 50              # V-channel mean < 50 → night
BRIGHTNESS_DUSK = 90               # 50 ≤ mean < 90 → dusk
FOG_THRESHOLD = 0.75               # Dark Channel Prior fog index > 0.75 → fog

# ── CLAHE parameters for night/dusk ──
CLAHE_CLIP_NIGHT = 4.0
CLAHE_CLIP_DUSK = 2.5
CLAHE_TILE = (8, 8)

# ── Tracking parameters ──
MAX_DISAPPEARED = 5                # Frames before losing a track
MAX_DISTANCE = 60                  # Max pixel distance for centroid matching
MIN_CLUSTER_SIZE = 2               # Min cells in connected component to track

# ── Speed estimation ──
PIXELS_PER_METER = 15.0            # Calibration: pixels per real-world meter
SPEED_EMA_ALPHA = 0.3              # Exponential moving average smoothing
ASSUMED_FPS = 25.0                 # Frame rate for speed conversion

# ── Counting line position (fraction of ROI height from top) ──
COUNTING_LINE_FRAC = 0.5           # Line at 50% of ROI height

# ── Drawing ──
COLOR_OCCUPIED = (0, 255, 0)
COLOR_EMPTY = (0, 0, 255)
COLOR_TRACK = (255, 255, 0)        # Cyan for tracked bboxes
COLOR_COUNT_LINE = (0, 165, 255)   # Orange counting line
RECT_THICKNESS = 2

# ── Pipeline parameters ──
WRITER_QUEUE_SIZE = 128
PREFETCH_BATCHES = 2
DEFAULT_BATCH_SIZE = 64

# ── Pre-computed morphological kernels ──
DILATE_KERNEL = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
MORPH_CLOSE_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

# ── CLAHE objects (pre-created, thread-safe as they're read-only config) ──
CLAHE_NIGHT = cv2.createCLAHE(clipLimit=CLAHE_CLIP_NIGHT, tileGridSize=CLAHE_TILE)
CLAHE_DUSK = cv2.createCLAHE(clipLimit=CLAHE_CLIP_DUSK, tileGridSize=CLAHE_TILE)




_timing_stack = threading.local()


def _current_stack():
    if not hasattr(_timing_stack, 'frames'):
        _timing_stack.frames = []
    return _timing_stack.frames


timing_stats = defaultdict(lambda: {
    'total_time': 0.0, 'call_count': 0,
    'min_time': float('inf'), 'max_time': 0.0
})


def time_function(func):
    """Decorator: measures exclusive wall-clock time."""
    @wraps(func)
    def wrapper(*args, **kwargs):
        stack = _current_stack()
        frame = {'start': time.perf_counter(), 'child_time': 0.0}
        stack.append(frame)
        try:
            return func(*args, **kwargs)
        finally:
            end = time.perf_counter()
            f = stack.pop()
            elapsed = end - f['start']
            exclusive = max(0.0, elapsed - f['child_time'])
            s = timing_stats[func.__name__]
            s['total_time'] += exclusive
            s['call_count'] += 1
            s['min_time'] = min(s['min_time'], exclusive)
            s['max_time'] = max(s['max_time'], exclusive)
            if stack:
                stack[-1]['child_time'] += elapsed
    return wrapper


def _safe_serializable_stats(stats_dict):
    out = {}
    for name, s in stats_dict.items():
        mt = s['min_time']
        out[name] = {
            'total_time': float(s['total_time']),
            'call_count': int(s['call_count']),
            'min_time': float(mt) if mt != float('inf') else None,
            'max_time': float(s['max_time'])
        }
    return out


def dump_timing_stats_to_file_on_exit():
    try:
        with open(LOG_DIR / f"prof_{os.getpid()}.json", "w") as f:
            json.dump(_safe_serializable_stats(timing_stats), f)
    except Exception:
        pass


atexit.register(dump_timing_stats_to_file_on_exit)




with open("user_input_data.json", "r") as _f:
    _config = json.load(_f)

VIDEO_PATH = _config["video"]
COLOR_CHANNEL = _config["color_channel"]
NUM_ROWS = _config["grids"]["rows"]
NUM_COLS = _config["grids"]["cols"]
TOTAL_CELLS = NUM_ROWS * NUM_COLS

# ── ROI loading: prefer roi_annotations.json, fall back to hardcoded defaults ──
_ROI_DEFAULTS = [(545, 159, 284, 140), (238, 161, 284, 140)]

def _load_rois_from_json(video_path, roi_file="roi_annotations.json"):
    """Load ROIs for the current sequence from roi_annotations.json."""
    if not os.path.isfile(roi_file):
        return _ROI_DEFAULTS
    with open(roi_file, "r") as _rf:
        _all = json.load(_rf)
    seq_name = Path(video_path).name  # Works for both dirs and video files
    rois = _all.get(seq_name)
    if not rois:
        print(f"[ROI] No annotation for '{seq_name}', using defaults.")
        return _ROI_DEFAULTS
    # Pad to at least 2 ROIs with defaults
    result = [tuple(r) for r in rois[:2]]
    while len(result) < 2:
        result.append(_ROI_DEFAULTS[len(result)])
    return result

_loaded_rois = _load_rois_from_json(VIDEO_PATH)
ROI1 = _loaded_rois[0]
ROI2 = _loaded_rois[1]
print(f"[ROI] ROI1={ROI1}  ROI2={ROI2}")

GRID_W1 = ROI1[2] // NUM_COLS
GRID_H1 = ROI1[3] // NUM_ROWS
GRID_W2 = ROI2[2] // NUM_COLS
GRID_H2 = ROI2[3] // NUM_ROWS

CHANNEL_MAP = {
    'H': [0], 'S': [1], 'V': [2],
    'H+S': [0, 1], 'H+V': [0, 2], 'S+V': [1, 2],
    'H+S+V': [0, 1, 2], 'gray': 'gray'
}
CHANNELS = CHANNEL_MAP[COLOR_CHANNEL]
_USE_GRAYSCALE_FASTPATH = (CHANNELS == 'gray' or CHANNELS == [2])




@time_function
def classify_scene(frame_bgr_or_gray):
    """
    Classify scene lighting and weather conditions.

    Lighting: mean V-channel intensity.
    Fog: proper Dark Channel Prior (He et al., 2011).
      - Patch size 15×15 (per task spec)
      - Atmospheric light estimated from top 0.1% brightest dark-channel pixels
      - fog_index = 1 - dark_mean / A  (higher = more fog)
    """
    # Accept either BGR or grayscale input
    if len(frame_bgr_or_gray.shape) == 3:
        frame_gray = cv2.cvtColor(frame_bgr_or_gray, cv2.COLOR_BGR2GRAY)
        frame_bgr  = frame_bgr_or_gray
    else:
        frame_gray = frame_bgr_or_gray
        frame_bgr  = cv2.cvtColor(frame_gray, cv2.COLOR_GRAY2BGR)

    # Lighting classification via mean intensity
    brightness = float(np.mean(frame_gray))
    if brightness < BRIGHTNESS_NIGHT:
        lighting = 'night'
    elif brightness < BRIGHTNESS_DUSK:
        lighting = 'dusk'
    else:
        lighting = 'day'

    # ── Proper Dark Channel Prior fog detection ──────────────────────────
    # Step 1: dark channel = per-pixel minimum across BGR channels
    img_f = frame_bgr.astype(np.float32) / 255.0
    dark = np.min(img_f, axis=2)  # shape (H, W)

    # Step 2: local minimum via erosion with 15×15 patch
    _dcp_kernel = np.ones((15, 15), np.uint8)
    dark_eroded = cv2.erode(dark, _dcp_kernel)  # shape (H, W)

    # Step 3: atmospheric light A — mean of top 0.1% brightest dark pixels
    num_pixels = dark_eroded.size
    num_top = max(int(num_pixels * 0.001), 1)
    flat = dark_eroded.ravel()
    top_indices = np.argpartition(flat, -num_top)[-num_top:]
    # Use the corresponding pixels in the original image to get A
    flat_bgr = img_f.reshape(-1, 3)
    A_rgb = flat_bgr[top_indices].mean(axis=0)          # shape (3,)
    A = float(np.max(A_rgb))                             # scalar brightness of A
    A = max(A, 0.01)                                     # prevent div-by-zero

    # Step 4: fog_index = 1 - dark_mean / A
    dark_mean = float(np.mean(dark_eroded))
    fog_index = 1.0 - dark_mean / A
    fog_index = float(np.clip(fog_index, 0.0, 1.0))

    is_foggy = fog_index > FOG_THRESHOLD
    return lighting, is_foggy, brightness, fog_index


@time_function
def dehaze_dcp(img_bgr, omega=0.95, t_min=0.1, radius=40):
    """Single-image dehazing using Dark Channel Prior."""
    img = img_bgr.astype(np.float64) / 255.0

    # Dark channel: minimum across color channels, then local minimum
    dark = np.min(img, axis=2)
    kernel = np.ones((15, 15), np.uint8)
    dark = cv2.erode(dark.astype(np.float32), kernel).astype(np.float64)

    # Atmospheric light estimation: mean of top 0.1% brightest in dark channel
    num_pixels = dark.size
    num_top = max(int(num_pixels * 0.001), 1)
    flat_dark = dark.ravel()
    indices = np.argpartition(flat_dark, -num_top)[-num_top:]
    # Use corresponding pixels from original image
    flat_img = img.reshape(-1, 3)
    A = flat_img[indices].mean(axis=0)
    A = np.clip(A, 0.01, 1.0)  # Prevent division issues

    # Transmission estimation
    normalized = img / A[np.newaxis, np.newaxis, :]
    dark_norm = np.min(normalized, axis=2)
    dark_norm = cv2.erode(dark_norm.astype(np.float32), kernel).astype(np.float64)
    t_map = 1.0 - omega * dark_norm

    # Guided filter refinement (using grayscale guide)
    guide = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    t_refined = cv2.ximgproc.guidedFilter(
        guide, t_map.astype(np.float32), radius, 1e-3
    ) if hasattr(cv2, 'ximgproc') else cv2.GaussianBlur(
        t_map.astype(np.float32), (radius * 2 + 1, radius * 2 + 1), 0
    )
    t_refined = np.clip(t_refined.astype(np.float64), t_min, 1.0)

    # Scene recovery
    J = np.empty_like(img)
    for c in range(3):
        J[:, :, c] = (img[:, :, c] - A[c]) / t_refined + A[c]
    J = np.clip(J * 255, 0, 255).astype(np.uint8)

    return J




@time_function
def adaptive_equalize(roi_gray, lighting):
    """Apply histogram equalization adapted to scene conditions."""
    if lighting == 'night':
        return CLAHE_NIGHT.apply(roi_gray)
    elif lighting == 'dusk':
        return CLAHE_DUSK.apply(roi_gray)
    else:
        return cv2.equalizeHist(roi_gray)


def get_adaptive_params(lighting, is_foggy):
    """
    Return detection parameters adapted to scene conditions.

    The threshold and morphological parameters are tuned based on
    empirical analysis across DETRAC sequences with varying conditions:
    - Night: Lower threshold captures dimmer foreground pixels
    - Fog: Larger blur kernel suppresses haze-induced noise
    - Combined: Both adjustments applied simultaneously

    Returns:
        dict with keys: blur_kernel, binary_thresh, dilate_iter
    """
    if is_foggy:
        blur_k   = BLUR_KERNEL_FOG
        thresh   = BINARY_THRESH_NIGHT if lighting == 'night' else 55
        dilate_i = DILATE_ITER_NIGHT
    elif lighting == 'night':
        blur_k   = BLUR_KERNEL_DAY
        thresh   = BINARY_THRESH_NIGHT
        dilate_i = DILATE_ITER_NIGHT
    elif lighting == 'dusk':
        blur_k   = BLUR_KERNEL_DAY
        thresh   = 55                   # was 40 — tightened to reduce dusk FPs
        dilate_i = DILATE_ITER_DAY
    else:  # day
        blur_k   = BLUR_KERNEL_DAY
        thresh   = BINARY_THRESH_DAY    # 90
        dilate_i = DILATE_ITER_DAY      # 2

    return {
        'blur_kernel': blur_k,
        'binary_thresh': thresh,
        'dilate_iter': dilate_i
    }




@time_function
def find_connected_components(binary_matrix):
    """Find 8-connected components on the binary occupancy lattice."""
    if binary_matrix.sum() == 0:
        return []

    # Use OpenCV connected components on uint8 matrix
    mat_u8 = binary_matrix.astype(np.uint8)
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        mat_u8, connectivity=8
    )

    components = []
    for label_id in range(1, num_labels):  # Skip background (0)
        area = int(stats[label_id, cv2.CC_STAT_AREA])
        if area < MIN_CLUSTER_SIZE:
            continue

        cells = list(zip(*np.where(labels == label_id)))
        cy, cx = centroids[label_id]  # Note: OpenCV returns (x, y) but for
        # a matrix operation it's (col_centroid, row_centroid)
        # connectedComponentsWithStats centroids are (x, y) = (col, row)

        min_row = int(stats[label_id, cv2.CC_STAT_TOP])
        min_col = int(stats[label_id, cv2.CC_STAT_LEFT])
        h = int(stats[label_id, cv2.CC_STAT_HEIGHT])
        w = int(stats[label_id, cv2.CC_STAT_WIDTH])

        components.append({
            'cells': cells,
            'centroid': (float(cy), float(cx)),  # (x_centroid, y_centroid) from OpenCV
            'area': area,
            'bbox': (min_row, min_col, min_row + h - 1, min_col + w - 1)
        })

    return components




class CentroidTracker:
    """
    Multi-object tracker using centroid distance assignment.

    Algorithm:
    ──────────
    1. For each new frame, extract centroids of detected components.
    2. Compute cost matrix: Euclidean distance between existing track
       centroids and new detection centroids.
    3. Solve assignment using the Hungarian algorithm (Kuhn-Munkres)
       via a greedy approximation for speed (O(N²) vs O(N³)).
    4. Unmatched detections → create new tracks.
    5. Unmatched tracks → increment disappeared counter.
    6. Remove tracks that exceeded max_disappeared patience.

    This approach is inspired by SORT (Bewley et al., 2016) but
    operates on grid-cell centroids rather than pixel bounding boxes,
    making it suitable for lattice-based detection systems.

    Motion model: None (pure centroid proximity). Sufficient for
    low-speed traffic with ~25 FPS capture rate where inter-frame
    displacement is small relative to vehicle size.

    Attributes:
        next_id: Next available track ID
        objects: OrderedDict {id: centroid}
        disappeared: dict {id: frames_since_last_seen}
        speeds: dict {id: current_speed_kmh}
        prev_centroids: dict {id: previous_centroid} for speed calc
        counted: set of IDs that crossed the counting line
    """

    def __init__(self, max_disappeared=MAX_DISAPPEARED, max_distance=MAX_DISTANCE):
        self.next_id = 0
        self.objects = OrderedDict()
        self.disappeared = {}
        self.speeds = {}
        self.prev_centroids = {}
        self.counted = set()
        self.total_count = 0

        self.max_disappeared = max_disappeared
        self.max_distance = max_distance

    def register(self, centroid):
        """Register a new tracked object."""
        oid = self.next_id
        self.objects[oid] = centroid
        self.disappeared[oid] = 0
        self.speeds[oid] = 0.0
        self.prev_centroids[oid] = centroid
        self.next_id += 1
        return oid

    def deregister(self, oid):
        """Remove a tracked object."""
        del self.objects[oid]
        del self.disappeared[oid]
        del self.speeds[oid]
        del self.prev_centroids[oid]

    def update(self, components, grid_w, grid_h, roi_x, roi_y):
        """
        Update tracker with new frame detections.

        Args:
            components: List of component dicts from find_connected_components()
            grid_w, grid_h: Grid cell size in pixels
            roi_x, roi_y: ROI origin in frame coordinates

        Returns:
            dict: {track_id: (pixel_centroid_x, pixel_centroid_y)}
        """
        # Convert grid centroids to pixel coordinates within the frame
        input_centroids = []
        for comp in components:
            # comp['centroid'] from connectedComponentsWithStats is (x, y) = (col, row)
            cx_grid, cy_grid = comp['centroid']
            px = roi_x + cx_grid * grid_w
            py = roi_y + cy_grid * grid_h
            input_centroids.append((px, py))

        # If no detections, mark all existing objects as disappeared
        if len(input_centroids) == 0:
            for oid in list(self.disappeared.keys()):
                self.disappeared[oid] += 1
                if self.disappeared[oid] > self.max_disappeared:
                    self.deregister(oid)
            return self.objects

        input_centroids = np.array(input_centroids, dtype=np.float32)

        # If no existing objects, register all new detections
        if len(self.objects) == 0:
            for c in input_centroids:
                self.register(tuple(c))
            return self.objects

        # Compute distance matrix between existing and new centroids
        object_ids = list(self.objects.keys())
        object_centroids = np.array(
            [self.objects[oid] for oid in object_ids], dtype=np.float32
        )

        # Euclidean distance matrix: shape (M_existing, N_new)
        diff = object_centroids[:, np.newaxis, :] - input_centroids[np.newaxis, :, :]
        dist_matrix = np.sqrt((diff ** 2).sum(axis=2))

        # Greedy assignment (O(N²) — faster than Hungarian for small N)
        # Sort all (existing, new) pairs by distance
        rows = dist_matrix.min(axis=1).argsort()
        cols = dist_matrix.argmin(axis=1)[rows]

        used_rows = set()
        used_cols = set()

        for row, col in zip(rows, cols):
            if row in used_rows or col in used_cols:
                continue
            if dist_matrix[row, col] > self.max_distance:
                continue

            oid = object_ids[row]
            new_centroid = tuple(input_centroids[col])

            # Update speed estimate
            old_centroid = self.objects[oid]
            displacement = math.sqrt(
                (new_centroid[0] - old_centroid[0]) ** 2 +
                (new_centroid[1] - old_centroid[1]) ** 2
            )
            # Convert pixel displacement to km/h
            meters = displacement / PIXELS_PER_METER
            speed_ms = meters * ASSUMED_FPS  # meters per second
            speed_kmh = speed_ms * 3.6

            # EMA smoothing
            self.speeds[oid] = (
                SPEED_EMA_ALPHA * speed_kmh +
                (1 - SPEED_EMA_ALPHA) * self.speeds[oid]
            )

            self.prev_centroids[oid] = old_centroid
            self.objects[oid] = new_centroid
            self.disappeared[oid] = 0

            used_rows.add(row)
            used_cols.add(col)

        # Handle unmatched existing tracks
        unused_rows = set(range(len(object_ids))) - used_rows
        for row in unused_rows:
            oid = object_ids[row]
            self.disappeared[oid] += 1
            if self.disappeared[oid] > self.max_disappeared:
                self.deregister(oid)

        # Handle unmatched new detections — register as new tracks
        unused_cols = set(range(len(input_centroids))) - used_cols
        for col in unused_cols:
            self.register(tuple(input_centroids[col]))

        return self.objects

    def check_counting_line(self, roi_y, roi_h):
        """
        Check if any tracked object has crossed the counting line.

        The counting line is placed at COUNTING_LINE_FRAC of the ROI height.
        A vehicle is counted when its centroid's y-coordinate crosses
        this line from above (downward motion) or below (upward motion).

        Uses the previous centroid position to determine crossing direction.

        Returns:
            int: Number of new vehicles counted in this frame
        """
        line_y = roi_y + roi_h * COUNTING_LINE_FRAC
        new_counts = 0

        for oid, centroid in self.objects.items():
            if oid in self.counted:
                continue
            prev = self.prev_centroids.get(oid)
            if prev is None:
                continue

            # Detect crossing: previous y on one side, current y on other
            prev_y = prev[1]
            curr_y = centroid[1]

            if (prev_y < line_y <= curr_y) or (prev_y > line_y >= curr_y):
                self.counted.add(oid)
                self.total_count += 1
                new_counts += 1

        return new_counts


# ====================================================================
# § 8. Core Processing Functions (Worker Processes)
# ====================================================================

@time_function
def process_grid_vectorized(channel_data, grid_w, grid_h, params):
    """
    Vectorized grid occupancy detection with adaptive parameters.

    Identical algorithm to the optimized version, but with parameters
    (blur kernel, threshold, dilation) dynamically adjusted based on
    scene conditions (night/fog).

    Args:
        channel_data: List of single-channel uint8 arrays
        grid_w, grid_h: Grid cell dimensions
        params: dict from get_adaptive_params()

    Returns:
        np.ndarray (NUM_ROWS × NUM_COLS), dtype int8
    """
    blur_k   = params['blur_kernel']
    thresh   = params['binary_thresh']
    dilate_i = params['dilate_iter']

    masks = []
    for ch in channel_data:
        blur = cv2.GaussianBlur(ch, blur_k, 0)
        _, th = cv2.threshold(blur, thresh, 255, cv2.THRESH_BINARY)
        dilated = cv2.dilate(th, DILATE_KERNEL, iterations=dilate_i)
        # Morphological close to fill small gaps (night/fog only)
        if dilate_i > DILATE_ITER_DAY:
            dilated = cv2.morphologyEx(dilated, cv2.MORPH_CLOSE, MORPH_CLOSE_KERNEL)
        masks.append(dilated)

    if len(masks) == 1:
        combined = masks[0]
    else:
        combined = masks[0]
        for m in masks[1:]:
            cv2.bitwise_and(combined, m, dst=combined)

    usable_h = NUM_ROWS * grid_h
    usable_w = NUM_COLS * grid_w
    grid_region = combined[:usable_h, :usable_w]

    reshaped   = grid_region.reshape(NUM_ROWS, grid_h, NUM_COLS, grid_w)
    cell_counts = reshaped.astype(np.uint32).sum(axis=(1, 3)) // 255

    # ── Local variance gate ──────────────────────────────────────────────────
    # A cell is only marked occupied if it also has sufficient pixel variance
    # in the *blurred* diff — this suppresses flat road-marking activations
    # that produce uniform (low-variance) blobs of white pixels.
    if len(channel_data) > 0:
        blur_ref = cv2.GaussianBlur(channel_data[0], blur_k, 0)
        blur_region = blur_ref[:usable_h, :usable_w].astype(np.float32)
        blur_cells  = blur_region.reshape(NUM_ROWS, grid_h, NUM_COLS, grid_w)
        cell_mean = blur_cells.mean(axis=(1, 3))
        cell_sq   = (blur_cells ** 2).mean(axis=(1, 3))
        cell_var  = cell_sq - cell_mean ** 2          # variance per cell
        var_gate  = (cell_var > 30.0).astype(np.int8) # require var > 30
    else:
        var_gate = np.ones((NUM_ROWS, NUM_COLS), dtype=np.int8)

    occupied = (cell_counts >= PIXEL_THRESHOLD).astype(np.int8)
    return (occupied & var_gate).astype(np.int8)


@time_function
def process_single_roi(roi_f1, roi_f2, grid_w, grid_h, lighting, is_foggy):
    """
    Process one ROI pair with scene-adaptive preprocessing.

    Pipeline:
    1. Scene-adaptive equalization (CLAHE for night, standard for day)
    2. Frame differencing
    3. Adaptive grid detection (params vary by scene condition)

    Args:
        roi_f1, roi_f2: BGR ROI crops
        grid_w, grid_h: Grid cell dimensions
        lighting: 'day', 'dusk', or 'night'
        is_foggy: bool

    Returns:
        np.ndarray (NUM_ROWS × NUM_COLS), dtype int8
    """
    g1 = cv2.cvtColor(roi_f1, cv2.COLOR_BGR2GRAY)
    g2 = cv2.cvtColor(roi_f2, cv2.COLOR_BGR2GRAY)

    # Adaptive equalization
    eq1 = adaptive_equalize(g1, lighting)
    eq2 = adaptive_equalize(g2, lighting)

    if _USE_GRAYSCALE_FASTPATH:
        diff = cv2.absdiff(eq1, eq2)
        ch_data = [diff]
    else:
        eq1_bgr = cv2.cvtColor(eq1, cv2.COLOR_GRAY2BGR)
        eq2_bgr = cv2.cvtColor(eq2, cv2.COLOR_GRAY2BGR)
        diff_bgr = cv2.absdiff(eq1_bgr, eq2_bgr)
        hsv = cv2.cvtColor(diff_bgr, cv2.COLOR_BGR2HSV)
        split = cv2.split(hsv)
        ch_data = [split[i] for i in CHANNELS]

    params = get_adaptive_params(lighting, is_foggy)
    return process_grid_vectorized(ch_data, grid_w, grid_h, params)


def worker_task(args):
    """
    Worker process entry point.

    Receives pre-cropped ROIs + scene condition flags.
    Returns occupancy matrices + connected component data for tracking.

    IPC payload: ~480KB in, ~2KB out (matrices + component centroids).
    """
    frame_idx, r1f1, r1f2, r2f1, r2f2, lighting, is_foggy = args

    mat1 = process_single_roi(r1f1, r1f2, GRID_W1, GRID_H1, lighting, is_foggy)
    mat2 = process_single_roi(r2f1, r2f2, GRID_W2, GRID_H2, lighting, is_foggy)

    d1 = float(np.count_nonzero(mat1)) / TOTAL_CELLS
    d2 = float(np.count_nonzero(mat2)) / TOTAL_CELLS

    # Connected component analysis for tracking (lightweight on 8×8 matrix)
    comps1 = find_connected_components(mat1)
    comps2 = find_connected_components(mat2)

    # Serialize component data (centroids + areas only — minimal IPC)
    comps1_data = [
        {'centroid': c['centroid'], 'area': c['area'], 'bbox': c['bbox']}
        for c in comps1
    ]
    comps2_data = [
        {'centroid': c['centroid'], 'area': c['area'], 'bbox': c['bbox']}
        for c in comps2
    ]

    return frame_idx, mat1, mat2, d1, d2, comps1_data, comps2_data




class AsyncVideoWriter:
    def __init__(self, path, fourcc, fps, frame_size):
        self._writer = cv2.VideoWriter(path, fourcc, fps, frame_size)
        self._queue = Queue(maxsize=WRITER_QUEUE_SIZE)
        self._thread = threading.Thread(target=self._write_loop, daemon=True)
        self._thread.start()

    def _write_loop(self):
        while True:
            frame = self._queue.get()
            if frame is None:
                break
            self._writer.write(frame)

    def write(self, frame):
        self._queue.put(frame)

    def release(self):
        self._queue.put(None)
        self._thread.join()
        self._writer.release()




def _load_image_sequence(path):
    exts = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}
    files = sorted(f for f in os.listdir(path) if Path(f).suffix.lower() in exts)
    return [os.path.join(path, f) for f in files]


def _crop_rois(frame):
    r1x, r1y, r1w, r1h = ROI1
    r2x, r2y, r2w, r2h = ROI2
    roi1 = np.ascontiguousarray(frame[r1y:r1y + r1h, r1x:r1x + r1w])
    roi2 = np.ascontiguousarray(frame[r2y:r2y + r2h, r2x:r2x + r2w])
    return roi1, roi2


@time_function
def _equalize_frame_rois_adaptive(frame, lighting):
    """Apply scene-adaptive equalization to frame ROIs for visualization."""
    for (rx, ry, rw, rh) in [ROI1, ROI2]:
        roi = frame[ry:ry + rh, rx:rx + rw]
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        eq = adaptive_equalize(gray, lighting)
        frame[ry:ry + rh, rx:rx + rw] = cv2.cvtColor(eq, cv2.COLOR_GRAY2BGR)


def batch_roi_generator(video_source, batch_size):
    """
    Yield batches with pre-cropped ROIs and scene condition flags.

    Scene classification is performed on the first frame of each batch
    (amortized cost: one classify_scene() call per batch_size frames).
    The assumption is that lighting/fog conditions change slowly relative
    to the batch duration (~5s at 25fps with batch_size=128).
    """
    is_seq = os.path.isdir(video_source)

    if is_seq:
        files = _load_image_sequence(video_source)
        if len(files) < 2:
            raise ValueError("Need at least 2 images in sequence")

        prev = cv2.imread(files[0])
        prev_rois = _crop_rois(prev)
        batch = []
        # Classify scene on first frame (pass BGR for proper DCP fog detection)
        lighting, is_foggy, _, _ = classify_scene(prev)

        for i in range(1, len(files)):
            curr = cv2.imread(files[i])
            if curr is None:
                continue
            curr_rois = _crop_rois(curr)

            batch.append((
                i,
                prev_rois[0], curr_rois[0],
                prev_rois[1], curr_rois[1],
                prev,
                lighting,
                is_foggy
            ))

            prev = curr
            prev_rois = curr_rois

            if len(batch) >= batch_size:
                yield batch
                batch = []
                # Re-classify scene for next batch (pass BGR for proper DCP fog detection)
                lighting, is_foggy, _, _ = classify_scene(curr)

        if batch:
            yield batch
    else:
        cap = cv2.VideoCapture(video_source)
        if not cap.isOpened():
            raise ValueError(f"Cannot open: {video_source}")

        ret, prev = cap.read()
        if not ret:
            cap.release()
            return

        prev_rois = _crop_rois(prev)
        batch = []
        idx = 1

        lighting, is_foggy, _, _ = classify_scene(prev)

        while True:
            ret, curr = cap.read()
            if not ret:
                break
            curr_rois = _crop_rois(curr)

            batch.append((
                idx,
                prev_rois[0], curr_rois[0],
                prev_rois[1], curr_rois[1],
                prev,
                lighting,
                is_foggy
            ))

            prev = curr
            prev_rois = curr_rois
            idx += 1

            if len(batch) >= batch_size:
                yield batch
                batch = []
                lighting, is_foggy, _, _ = classify_scene(curr)

        if batch:
            yield batch
        cap.release()


def prefetch_batches(gen, count=PREFETCH_BATCHES):
    q = Queue(maxsize=count)

    def _reader():
        for batch in gen:
            q.put(batch)
        q.put(None)

    t = threading.Thread(target=_reader, daemon=True)
    t.start()

    while True:
        batch = q.get()
        if batch is None:
            break
        yield batch




@time_function
def draw_grid_overlay(frame, roi_x, roi_y, grid_w, grid_h, matrix):
    """Draw occupancy grid overlay."""
    for row in range(NUM_ROWS):
        y1 = roi_y + row * grid_h
        y2 = y1 + grid_h
        for col in range(NUM_COLS):
            x1 = roi_x + col * grid_w
            x2 = x1 + grid_w
            color = COLOR_OCCUPIED if matrix[row, col] else COLOR_EMPTY
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, RECT_THICKNESS)


@time_function
def draw_tracking_info(frame, tracker, roi_x, roi_y, roi_h, roi_w, label=""):
    """
    Draw tracking visualization on frame.

    Includes:
    - Centroid markers with track IDs
    - Speed labels per tracked vehicle
    - Counting line
    - Total vehicle count
    """
    # Draw counting line
    line_y = int(roi_y + roi_h * COUNTING_LINE_FRAC)
    cv2.line(frame, (roi_x, line_y), (roi_x + roi_w, line_y),
             COLOR_COUNT_LINE, 2)

    # Draw tracked centroids with IDs and speed
    for oid, centroid in tracker.objects.items():
        cx, cy = int(centroid[0]), int(centroid[1])
        speed = tracker.speeds.get(oid, 0.0)

        # Centroid circle
        cv2.circle(frame, (cx, cy), 4, COLOR_TRACK, -1)

        # ID + speed label
        label_text = f"#{oid}"
        if speed > 1.0:
            label_text += f" {speed:.0f}km/h"
        cv2.putText(frame, label_text, (cx + 5, cy - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, COLOR_TRACK, 1)

    # Count display
    cv2.putText(
        frame,
        f"{label} Count: {tracker.total_count}",
        (roi_x, roi_y - 5),
        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1
    )


@time_function
def draw_scene_info(frame, lighting, is_foggy, brightness, fog_idx):
    """Draw scene condition indicator on frame."""
    condition = lighting.upper()
    if is_foggy:
        condition += " + FOG"

    color = {
        'day': (0, 255, 0),
        'dusk': (0, 200, 255),
        'night': (150, 100, 255)
    }.get(lighting, (255, 255, 255))

    cv2.putText(frame, f"Scene: {condition}", (10, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    cv2.putText(frame, f"Bright: {brightness:.0f} Fog: {fog_idx:.2f}",
                (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)




def _merge_into(merged, name, total, calls, mn, mx):
    """Helper to merge a single function's stats into the merged dict."""
    if name not in merged:
        merged[name] = {
            'total_time': total, 'call_count': calls,
            'min_time': mn, 'max_time': mx
        }
    else:
        m = merged[name]
        m['total_time'] += total
        m['call_count'] += calls
        m['min_time'] = min(m['min_time'], mn)
        m['max_time'] = max(m['max_time'], mx)


def merge_profile_logs(main_stats=None):
    """
    Merge worker JSON logs + main process in-memory stats.

    main_stats: the timing_stats dict from the main process (passed
    directly to avoid file-based race conditions on Windows).
    """
    merged = {}

    # 1) Merge worker process JSON logs
    main_pid = os.getpid()
    for fp in sorted(LOG_DIR.glob("prof_*.json")):
        # Skip the main process log to avoid double-counting
        try:
            pid_str = fp.stem.split('_')[1]
            if int(pid_str) == main_pid:
                continue
        except (IndexError, ValueError):
            pass
        try:
            with open(fp) as f:
                data = json.load(f)
        except Exception:
            continue
        for name, s in data.items():
            total = float(s.get('total_time', 0))
            calls = int(s.get('call_count', 0))
            mn = s.get('min_time')
            mx = float(s.get('max_time', 0))
            mn = float(mn) if mn is not None else float('inf')
            _merge_into(merged, name, total, calls, mn, mx)

    # 2) Merge main process stats directly from memory
    if main_stats:
        for name, s in main_stats.items():
            total = float(s['total_time'])
            calls = int(s['call_count'])
            mn = float(s['min_time']) if s['min_time'] != float('inf') else float('inf')
            mx = float(s['max_time'])
            _merge_into(merged, name, total, calls, mn, mx)

    for s in merged.values():
        if s['min_time'] == float('inf'):
            s['min_time'] = None
    return merged


def print_profiling_results(exec_time, stats):
    print(f"\n{'=' * 90}")
    print("FUNCTION EXCLUSIVE WALL-CLOCK TIME ANALYSIS")
    print(f"{'=' * 90}")
    hdr = (f"{'Function':<40} {'Calls':<10} {'Excl(s)':<12} "
           f"{'Avg(ms)':<12} {'Min(ms)':<12} {'Max(ms)':<12}")
    print(hdr)
    print("-" * 98)

    sorted_stats = sorted(
        stats.items(), key=lambda x: x[1]['total_time'], reverse=True
    )
    total_profiled = sum(s['total_time'] for _, s in sorted_stats)

    for name, s in sorted_stats:
        if s['call_count'] > 0:
            avg = (s['total_time'] / s['call_count']) * 1000
            mn = (s['min_time'] * 1000) if s['min_time'] is not None else 0
            mx = s['max_time'] * 1000
            pct = (s['total_time'] / exec_time * 100) if exec_time > 0 else 0
            print(f"{name:<40} {s['call_count']:<10} {s['total_time']:<12.4f} "
                  f"{avg:<12.4f} {mn:<12.4f} {mx:<12.4f} ({pct:>5.1f}%)")

    overhead = ((exec_time - total_profiled) / exec_time * 100
                if exec_time > 0 else 0)
    print(f"\nProfiled Functions: {total_profiled:.2f}s")
    print(f"Total Execution:   {exec_time:.2f}s")
    print(f"Overhead (IPC/IO): {overhead:.1f}%")
    print(f"{'=' * 90}")




def main():
    start = time.time()

    # ── Clear stale profiling logs ──
    for fp in LOG_DIR.glob("prof_*.json"):
        try:
            fp.unlink()
        except Exception:
            pass

    # ── Video metadata ──
    is_seq = os.path.isdir(VIDEO_PATH)
    if is_seq:
        files = _load_image_sequence(VIDEO_PATH)
        first = cv2.imread(files[0])
        h, w = first.shape[:2]
        total_frames = len(files) - 1
        fps = ASSUMED_FPS
        del first
    else:
        cap = cv2.VideoCapture(VIDEO_PATH)
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) - 1
        fps = cap.get(cv2.CAP_PROP_FPS) or ASSUMED_FPS
        cap.release()

    # ── Async video writer ──
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = AsyncVideoWriter(
        'output_advanced_cv.mp4', fourcc, fps, (w, h)
    )

    # ── Initial scene classification ──
    if is_seq:
        first = cv2.imread(_load_image_sequence(VIDEO_PATH)[0])
    else:
        cap = cv2.VideoCapture(VIDEO_PATH)
        _, first = cap.read()
        cap.release()
    init_lighting, init_foggy, init_bright, init_fog_idx = classify_scene(first)
    del first

    # ── Trackers (main process only — not sent to workers) ──
    tracker1 = CentroidTracker()
    tracker2 = CentroidTracker()

    # ── Pipeline config ──
    batch_size = DEFAULT_BATCH_SIZE
    n_procs = max(1, cpu_count() - 1)

    print(f"Pipeline: {n_procs} workers | batch={batch_size}")
    print(f"Scene: {init_lighting.upper()}"
          f"{' + FOG' if init_foggy else ''}"
          f" (bright={init_bright:.0f}, fog_idx={init_fog_idx:.2f})")
    print(f"Features: Tracking | Counting | Speed | Night/Fog Adapt")
    print(f"Grid: {NUM_ROWS}x{NUM_COLS} | "
          f"Fast-path: {'grayscale' if _USE_GRAYSCALE_FASTPATH else 'HSV'}")

    # ── Processing loop ──
    d_lane1, d_lane2 = [], []
    speed_samples_l1, speed_samples_l2 = [], []
    scene_log = []
    frame_count = 0

    with Pool(processes=n_procs) as pool:
        pbar = tqdm(total=total_frames, desc="Processing frames")

        gen = batch_roi_generator(VIDEO_PATH, batch_size)
        for batch in prefetch_batches(gen):
            # Extract scene conditions from the batch (same for all in batch)
            batch_lighting = batch[0][6]
            batch_foggy = batch[0][7]
            scene_log.append((batch_lighting, batch_foggy))

            # Worker args: ROIs + scene condition flags
            worker_args = [
                (idx, r1f1, r1f2, r2f1, r2f2, lighting, foggy)
                for idx, r1f1, r1f2, r2f1, r2f2, _, lighting, foggy in batch
            ]
            original_frames = {
                idx: frame
                for idx, _, _, _, _, frame, _, _ in batch
            }

            # -- Parallel ROI processing (timed to capture IPC overhead) --
            ipc_start = time.perf_counter()
            results = pool.map(worker_task, worker_args)
            ipc_elapsed = time.perf_counter() - ipc_start
            s = timing_stats['pool_map_ipc']
            s['total_time'] += ipc_elapsed
            s['call_count'] += 1
            s['min_time'] = min(s['min_time'], ipc_elapsed)
            s['max_time'] = max(s['max_time'], ipc_elapsed)
            results.sort(key=lambda x: x[0])

            # ── Main-process: track, count, annotate, write ──
            for fidx, mat1, mat2, d1, d2, comps1, comps2 in results:
                frame = original_frames[fidx]

                # Adaptive equalization for visualization
                _equalize_frame_rois_adaptive(frame, batch_lighting)

                # Draw occupancy grid
                draw_grid_overlay(
                    frame, ROI1[0], ROI1[1], GRID_W1, GRID_H1, mat1
                )
                draw_grid_overlay(
                    frame, ROI2[0], ROI2[1], GRID_W2, GRID_H2, mat2
                )

                # Update trackers with connected component centroids
                tracker1.update(comps1, GRID_W1, GRID_H1, ROI1[0], ROI1[1])
                tracker2.update(comps2, GRID_W2, GRID_H2, ROI2[0], ROI2[1])

                # Check counting lines
                tracker1.check_counting_line(ROI1[1], ROI1[3])
                tracker2.check_counting_line(ROI2[1], ROI2[3])

                # Draw tracking visualization
                draw_tracking_info(frame, tracker1, ROI1[0], ROI1[1], ROI1[3], ROI1[2], "L1")
                draw_tracking_info(frame, tracker2, ROI2[0], ROI2[1], ROI2[3], ROI2[2], "L2")

                # Scene condition indicator
                draw_scene_info(frame, batch_lighting, batch_foggy,
                                init_bright, init_fog_idx)

                # Frame info
                cv2.putText(frame, f"Frame: {fidx}", (10, 50),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

                d_lane1.append(d1)
                d_lane2.append(d2)

                # Collect speed data
                for s in tracker1.speeds.values():
                    if s > 1.0:
                        speed_samples_l1.append(s)
                for s in tracker2.speeds.values():
                    if s > 1.0:
                        speed_samples_l2.append(s)

                writer.write(frame)
                frame_count += 1

            pbar.update(len(results))
            del batch, worker_args, original_frames, results

        pbar.close()

    writer.release()
    try:
        cv2.destroyAllWindows()
    except Exception:
        pass

    # ── Results ──
    elapsed = time.time() - start
    mem_mb = psutil.Process().memory_info().rss / (1024 ** 2)

    avg_speed_l1 = np.mean(speed_samples_l1) if speed_samples_l1 else 0.0
    avg_speed_l2 = np.mean(speed_samples_l2) if speed_samples_l2 else 0.0

    # Scene condition summary
    scene_counts = defaultdict(int)
    for lit, fog in scene_log:
        key = lit + ('+fog' if fog else '')
        scene_counts[key] += 1

    print(f"\n{'=' * 70}")
    print("EXECUTION RESULTS (ADVANCED CLASSICAL CV)")
    print(f"{'=' * 70}")
    print(f"Execution Time:       {elapsed:.2f}s")
    print(f"Memory Usage:         {mem_mb:.2f} MB")
    print(f"Frames Processed:     {frame_count}")
    print(f"Processing Speed:     {frame_count / elapsed:.2f} FPS")
    print(f"{'─' * 70}")
    print(f"DENSITY:")
    print(f"  Avg Lane 1:         {np.mean(d_lane1):.4f}")
    print(f"  Avg Lane 2:         {np.mean(d_lane2):.4f}")
    print(f"{'─' * 70}")
    print(f"VEHICLE COUNTING:")
    print(f"  Lane 1 Total:       {tracker1.total_count}")
    print(f"  Lane 2 Total:       {tracker2.total_count}")
    print(f"  Combined:           {tracker1.total_count + tracker2.total_count}")
    print(f"{'─' * 70}")
    print(f"SPEED ESTIMATION:")
    print(f"  Lane 1 Avg:         {avg_speed_l1:.1f} km/h")
    print(f"  Lane 2 Avg:         {avg_speed_l2:.1f} km/h")
    print(f"  Lane 1 Samples:     {len(speed_samples_l1)}")
    print(f"  Lane 2 Samples:     {len(speed_samples_l2)}")
    print(f"{'─' * 70}")
    print(f"SCENE CONDITIONS:")
    for cond, cnt in sorted(scene_counts.items()):
        print(f"  {cond:<20} {cnt} batches")
    print(f"{'─' * 70}")
    print(f"TRACKING:")
    print(f"  Total IDs assigned: {tracker1.next_id + tracker2.next_id}")
    print(f"  Active L1 tracks:   {len(tracker1.objects)}")
    print(f"  Active L2 tracks:   {len(tracker2.objects)}")
    print(f"{'=' * 70}")

    return elapsed




if __name__ == '__main__':
    print(f"\n{'=' * 70}")
    print("ADVANCED CLASSICAL CV TRAFFIC ANALYSIS")
    print(f"{'=' * 70}\n")

    execution_time = main()

    # Merge worker JSON logs + main process in-memory stats directly
    merged_stats = merge_profile_logs(main_stats=timing_stats)
    if not merged_stats:
        print("\n[Warning] No profiling logs found.")
    print_profiling_results(execution_time, merged_stats)

    print(f"\n{'=' * 90}")
    print("ANALYSIS COMPLETE")
    print(f"{'=' * 90}")
