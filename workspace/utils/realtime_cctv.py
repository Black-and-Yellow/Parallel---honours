"""
Real-Time CCTV Traffic Analysis
================================
Plugs the rparallel_imp.py pipeline into a live camera feed or simulates
a real-time CCTV stream from an existing video / image-sequence.

Usage
-----
  # Simulated CCTV from existing dataset (default)
  python realtime_cctv.py

  # From a video file
  python realtime_cctv.py --source path/to/video.mp4

  # From an RTSP / HTTP camera
  python realtime_cctv.py --source rtsp://user:pass@192.168.1.100:554/stream

  # Simulated at 15 FPS (slower for demo)
  python realtime_cctv.py --sim-fps 15

Controls (in the live window)
-----------------------------
  q / ESC   — quit
  SPACE     — pause / resume
  s         — save a snapshot (PNG)
  r         — reset trackers and counters
  +/-       — speed up / slow down simulation
"""

import cv2
import numpy as np
import time
import os
import sys
import json
import argparse
import math
from pathlib import Path
from collections import OrderedDict, defaultdict

# ─────────────────────────────────────────────────────────
# Re-use core functions from the existing pipeline
# ─────────────────────────────────────────────────────────
# We import constants & pure-compute functions; tracking and
# visualization are reimplemented here for the real-time loop.

# Detection parameters  (mirror rparallel_imp.py)
PIXEL_THRESHOLD = 100
BLUR_KERNEL_DAY = (5, 5)
BLUR_KERNEL_FOG = (7, 7)
BINARY_THRESH_DAY = 75
BINARY_THRESH_NIGHT = 30
DILATE_ITER_DAY = 3
DILATE_ITER_NIGHT = 4

BRIGHTNESS_NIGHT = 50
BRIGHTNESS_DUSK  = 90
FOG_THRESHOLD    = 0.75

CLAHE_CLIP_NIGHT = 4.0
CLAHE_CLIP_DUSK  = 2.5
CLAHE_TILE       = (8, 8)

MAX_DISAPPEARED = 5
MAX_DISTANCE    = 60
MIN_CLUSTER_SIZE = 2

PIXELS_PER_METER = 15.0
SPEED_EMA_ALPHA  = 0.3
ASSUMED_FPS      = 25.0

COUNTING_LINE_FRAC = 0.5
COLOR_OCCUPIED   = (0, 255, 0)
COLOR_EMPTY      = (0, 0, 255)
COLOR_TRACK      = (255, 255, 0)
COLOR_COUNT_LINE = (0, 165, 255)
RECT_THICKNESS   = 2

DILATE_KERNEL      = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
MORPH_CLOSE_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
CLAHE_NIGHT_OBJ    = cv2.createCLAHE(clipLimit=CLAHE_CLIP_NIGHT, tileGridSize=CLAHE_TILE)
CLAHE_DUSK_OBJ     = cv2.createCLAHE(clipLimit=CLAHE_CLIP_DUSK,  tileGridSize=CLAHE_TILE)


# ───── Scene classification ─────────────────────────────
def classify_scene(frame_gray):
    brightness = float(np.mean(frame_gray))
    if brightness < BRIGHTNESS_NIGHT:
        lighting = 'night'
    elif brightness < BRIGHTNESS_DUSK:
        lighting = 'dusk'
    else:
        lighting = 'day'
    dark_channel = cv2.erode(frame_gray, np.ones((15, 15), np.uint8))
    fog_index = 1.0 - float(np.mean(dark_channel)) / 255.0
    is_foggy = fog_index > FOG_THRESHOLD
    return lighting, is_foggy, brightness, fog_index


# ───── Adaptive equalization ────────────────────────────
def adaptive_equalize(roi_gray, lighting):
    if lighting == 'night':
        return CLAHE_NIGHT_OBJ.apply(roi_gray)
    elif lighting == 'dusk':
        return CLAHE_DUSK_OBJ.apply(roi_gray)
    return cv2.equalizeHist(roi_gray)


# ───── Adaptive detection parameters ───────────────────
def get_adaptive_params(lighting, is_foggy):
    if is_foggy:
        return {'blur_kernel': BLUR_KERNEL_FOG,
                'binary_thresh': BINARY_THRESH_NIGHT if lighting == 'night' else 40,
                'dilate_iter': DILATE_ITER_NIGHT}
    if lighting == 'night':
        return {'blur_kernel': BLUR_KERNEL_DAY, 'binary_thresh': BINARY_THRESH_NIGHT, 'dilate_iter': DILATE_ITER_NIGHT}
    if lighting == 'dusk':
        return {'blur_kernel': BLUR_KERNEL_DAY, 'binary_thresh': 40, 'dilate_iter': DILATE_ITER_DAY}
    return {'blur_kernel': BLUR_KERNEL_DAY, 'binary_thresh': BINARY_THRESH_DAY, 'dilate_iter': DILATE_ITER_DAY}


# ───── Grid vectorized detection ────────────────────────
def process_grid_vectorized(channel_data, grid_w, grid_h, params, num_rows, num_cols):
    masks = []
    for ch in channel_data:
        blur = cv2.GaussianBlur(ch, params['blur_kernel'], 0)
        _, th = cv2.threshold(blur, params['binary_thresh'], 255, cv2.THRESH_BINARY)
        dilated = cv2.dilate(th, DILATE_KERNEL, iterations=params['dilate_iter'])
        if params['dilate_iter'] > DILATE_ITER_DAY:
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
    return (cell_counts >= PIXEL_THRESHOLD).astype(np.int8)


# ───── Connected components ─────────────────────────────
def find_connected_components(binary_matrix):
    if binary_matrix.sum() == 0:
        return []
    mat_u8 = binary_matrix.astype(np.uint8)
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mat_u8, connectivity=8)
    components = []
    for lid in range(1, num_labels):
        area = int(stats[lid, cv2.CC_STAT_AREA])
        if area < MIN_CLUSTER_SIZE:
            continue
        cy, cx = centroids[lid]
        components.append({
            'centroid': (float(cy), float(cx)),
            'area': area,
            'bbox': (int(stats[lid, cv2.CC_STAT_TOP]),
                     int(stats[lid, cv2.CC_STAT_LEFT]),
                     int(stats[lid, cv2.CC_STAT_TOP]) + int(stats[lid, cv2.CC_STAT_HEIGHT]) - 1,
                     int(stats[lid, cv2.CC_STAT_LEFT]) + int(stats[lid, cv2.CC_STAT_WIDTH]) - 1)
        })
    return components


# ───── Single-ROI processing ───────────────────────────
def process_single_roi(roi_f1, roi_f2, grid_w, grid_h, lighting, is_foggy,
                       num_rows, num_cols, use_gray):
    g1 = cv2.cvtColor(roi_f1, cv2.COLOR_BGR2GRAY)
    g2 = cv2.cvtColor(roi_f2, cv2.COLOR_BGR2GRAY)
    eq1 = adaptive_equalize(g1, lighting)
    eq2 = adaptive_equalize(g2, lighting)
    if use_gray:
        ch_data = [cv2.absdiff(eq1, eq2)]
    else:
        eq1b = cv2.cvtColor(eq1, cv2.COLOR_GRAY2BGR)
        eq2b = cv2.cvtColor(eq2, cv2.COLOR_GRAY2BGR)
        diff_bgr = cv2.absdiff(eq1b, eq2b)
        hsv = cv2.cvtColor(diff_bgr, cv2.COLOR_BGR2HSV)
        ch_data = [cv2.split(hsv)[2]]  # V channel
    params = get_adaptive_params(lighting, is_foggy)
    return process_grid_vectorized(ch_data, grid_w, grid_h, params, num_rows, num_cols)


# ───── Centroid tracker ─────────────────────────────────
class CentroidTracker:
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
        self.objects[self.next_id] = centroid
        self.disappeared[self.next_id] = 0
        self.speeds[self.next_id] = 0.0
        self.prev_centroids[self.next_id] = centroid
        self.next_id += 1

    def deregister(self, oid):
        del self.objects[oid]
        del self.disappeared[oid]
        del self.speeds[oid]
        del self.prev_centroids[oid]

    def reset(self):
        self.next_id = 0
        self.objects.clear()
        self.disappeared.clear()
        self.speeds.clear()
        self.prev_centroids.clear()
        self.counted.clear()
        self.total_count = 0

    def update(self, components, grid_w, grid_h, roi_x, roi_y, fps=ASSUMED_FPS):
        input_centroids = []
        for comp in components:
            cx_grid, cy_grid = comp['centroid']
            px = roi_x + cx_grid * grid_w
            py = roi_y + cy_grid * grid_h
            input_centroids.append((px, py))

        if not input_centroids:
            for oid in list(self.disappeared.keys()):
                self.disappeared[oid] += 1
                if self.disappeared[oid] > self.max_disappeared:
                    self.deregister(oid)
            return

        input_centroids = np.array(input_centroids, dtype=np.float32)

        if not self.objects:
            for c in input_centroids:
                self.register(tuple(c))
            return

        object_ids = list(self.objects.keys())
        object_centroids = np.array([self.objects[oid] for oid in object_ids], dtype=np.float32)
        diff = object_centroids[:, np.newaxis, :] - input_centroids[np.newaxis, :, :]
        dist_matrix = np.sqrt((diff ** 2).sum(axis=2))
        rows = dist_matrix.min(axis=1).argsort()
        cols = dist_matrix.argmin(axis=1)[rows]

        used_rows, used_cols = set(), set()
        for row, col in zip(rows, cols):
            if row in used_rows or col in used_cols:
                continue
            if dist_matrix[row, col] > self.max_distance:
                continue
            oid = object_ids[row]
            new_c = tuple(input_centroids[col])
            old_c = self.objects[oid]
            disp = math.sqrt((new_c[0]-old_c[0])**2 + (new_c[1]-old_c[1])**2)
            speed = (disp / PIXELS_PER_METER) * fps * 3.6
            self.speeds[oid] = SPEED_EMA_ALPHA * speed + (1-SPEED_EMA_ALPHA) * self.speeds[oid]
            self.prev_centroids[oid] = old_c
            self.objects[oid] = new_c
            self.disappeared[oid] = 0
            used_rows.add(row)
            used_cols.add(col)

        for row in set(range(len(object_ids))) - used_rows:
            oid = object_ids[row]
            self.disappeared[oid] += 1
            if self.disappeared[oid] > self.max_disappeared:
                self.deregister(oid)
        for col in set(range(len(input_centroids))) - used_cols:
            self.register(tuple(input_centroids[col]))

    def check_counting_line(self, roi_y, roi_h):
        line_y = roi_y + roi_h * COUNTING_LINE_FRAC
        for oid, centroid in self.objects.items():
            if oid in self.counted:
                continue
            prev = self.prev_centroids.get(oid)
            if prev is None:
                continue
            if (prev[1] < line_y <= centroid[1]) or (prev[1] > line_y >= centroid[1]):
                self.counted.add(oid)
                self.total_count += 1


# ═══════════════════════════════════════════════════════════
#  Drawing helpers
# ═══════════════════════════════════════════════════════════
def draw_grid_overlay(frame, rx, ry, gw, gh, matrix, num_rows, num_cols):
    for r in range(num_rows):
        y1 = ry + r * gh
        y2 = y1 + gh
        for c in range(num_cols):
            x1 = rx + c * gw
            x2 = x1 + gw
            color = COLOR_OCCUPIED if matrix[r, c] else COLOR_EMPTY
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, RECT_THICKNESS)


def draw_tracking_info(frame, tracker, rx, ry, rw, rh, label=""):
    line_y = int(ry + rh * COUNTING_LINE_FRAC)
    cv2.line(frame, (rx, line_y), (rx + rw, line_y), COLOR_COUNT_LINE, 2)
    for oid, centroid in tracker.objects.items():
        cx, cy = int(centroid[0]), int(centroid[1])
        spd = tracker.speeds.get(oid, 0.0)
        cv2.circle(frame, (cx, cy), 4, COLOR_TRACK, -1)
        txt = f"#{oid}" + (f" {spd:.0f}km/h" if spd > 1.0 else "")
        cv2.putText(frame, txt, (cx+5, cy-5), cv2.FONT_HERSHEY_SIMPLEX, 0.35, COLOR_TRACK, 1)
    cv2.putText(frame, f"{label} Count: {tracker.total_count}",
                (rx, ry - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)


def draw_hud(frame, fps_val, lighting, is_foggy, brightness, fog_idx, paused):
    """Draw a translucent heads-up-display bar at the top."""
    h, w = frame.shape[:2]
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 32), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

    scene_str = lighting.upper() + (" + FOG" if is_foggy else "")
    scene_color = {'day': (0, 255, 0), 'dusk': (0, 200, 255), 'night': (150, 100, 255)}.get(lighting, (255, 255, 255))

    # Left: FPS
    cv2.putText(frame, f"FPS: {fps_val:.1f}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1)
    # Center: Scene
    cv2.putText(frame, f"Scene: {scene_str}  Bright:{brightness:.0f}  Fog:{fog_idx:.2f}",
                (160, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.45, scene_color, 1)
    # Right: LIVE or PAUSED badge
    badge = "PAUSED" if paused else "LIVE"
    badge_color = (0, 0, 255) if not paused else (0, 180, 255)
    bw = cv2.getTextSize(badge, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)[0][0]
    cv2.putText(frame, badge, (w - bw - 12, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, badge_color, 2)


def draw_instructions(frame):
    """Draw keystroke instructions at the bottom."""
    h, w = frame.shape[:2]
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, h - 24), (w, h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)
    txt = "q:Quit  SPACE:Pause  s:Snapshot  r:Reset  +/-:Speed"
    cv2.putText(frame, txt, (8, h - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (180, 180, 180), 1)


# ═══════════════════════════════════════════════════════════
#  Frame source generators
# ═══════════════════════════════════════════════════════════
def image_sequence_frames(path):
    """Yield frames from a directory of images (simulated CCTV)."""
    exts = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}
    files = sorted(f for f in os.listdir(path) if Path(f).suffix.lower() in exts)
    for fname in files:
        frame = cv2.imread(os.path.join(path, fname))
        if frame is not None:
            yield frame


def video_frames(source):
    """Yield frames from a video file or camera URL."""
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video source: {source}")
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        yield frame
    cap.release()


# ═══════════════════════════════════════════════════════════
#  Main real-time loop
# ═══════════════════════════════════════════════════════════
def main():
    parser = argparse.ArgumentParser(description="Real-Time CCTV Traffic Analysis")
    parser.add_argument("--source", type=str, default=None,
                        help="Video file, RTSP/HTTP URL, or image-sequence dir. "
                             "Default: read from user_input_data.json")
    parser.add_argument("--sim-fps", type=float, default=0,
                        help="Simulate this FPS (0 = as fast as possible)")
    parser.add_argument("--record", type=str, default=None,
                        help="Save output to this video file (e.g. output.mp4)")
    parser.add_argument("--no-display", action="store_true",
                        help="Run headless (no cv2.imshow window)")
    args = parser.parse_args()

    # ── Determine source ──
    if args.source:
        source = args.source
    else:
        cfg_path = Path(__file__).parent / "user_input_data.json"
        with open(cfg_path) as f:
            cfg = json.load(f)
        source = cfg["video"]

    is_seq = os.path.isdir(source)

    # ── Load grid config ──
    cfg_path = Path(__file__).parent / "user_input_data.json"
    with open(cfg_path) as f:
        cfg = json.load(f)
    num_rows = cfg["grids"]["rows"]
    num_cols = cfg["grids"]["cols"]
    color_ch = cfg.get("color_channel", "gray")
    use_gray = (color_ch == "gray" or color_ch == "V")

    # ── ROIs (same as rparallel_imp.py) ──
    ROI1 = (545, 159, 284, 140)
    ROI2 = (238, 161, 284, 140)
    gw1, gh1 = ROI1[2] // num_cols, ROI1[3] // num_rows
    gw2, gh2 = ROI2[2] // num_cols, ROI2[3] // num_rows

    # ── Frame generator ──
    gen = image_sequence_frames(source) if is_seq else video_frames(source)

    # ── State ──
    tracker1 = CentroidTracker()
    tracker2 = CentroidTracker()
    prev_frame = None
    frame_num = 0
    paused = False
    snap_count = 0
    sim_delay = (1.0 / args.sim_fps) if args.sim_fps > 0 else 0
    speed_mult = 1.0

    # FPS measurement
    fps_val = 0.0
    fps_alpha = 0.1
    prev_time = time.perf_counter()

    writer = None
    window_name = "Real-Time CCTV Traffic Analysis"

    print("=" * 60)
    print("  REAL-TIME CCTV TRAFFIC ANALYSIS")
    print("=" * 60)
    print(f"  Source : {source}")
    print(f"  Mode   : {'Simulated (image sequence)' if is_seq else 'Live stream / video'}")
    print(f"  Grid   : {num_rows}x{num_cols}")
    print(f"  Channel: {color_ch}")
    if args.sim_fps > 0:
        print(f"  Sim FPS: {args.sim_fps}")
    if args.record:
        print(f"  Record : {args.record}")
    print(f"  Display: {'OFF (headless)' if args.no_display else 'ON'}")
    print("-" * 60)
    print("  Press 'q' or ESC to quit, SPACE to pause, 's' to snapshot")
    print("=" * 60)

    try:
        for frame in gen:
            # ── Pause loop ─────────────────────────────
            while paused and not args.no_display:
                key = cv2.waitKey(50) & 0xFF
                if key == ord(' '):
                    paused = False
                    prev_time = time.perf_counter()
                    break
                elif key in (ord('q'), 27):
                    raise KeyboardInterrupt
                elif key == ord('s'):
                    snap_name = f"snapshot_{snap_count:04d}.png"
                    cv2.imwrite(snap_name, frame)
                    snap_count += 1
                    print(f"  [Snapshot] Saved {snap_name}")
                elif key == ord('r'):
                    tracker1.reset(); tracker2.reset()
                    print("  [Reset] Trackers & counters cleared")

            # ── Crop ROIs ──────────────────────────────
            r1x, r1y, r1w, r1h = ROI1
            r2x, r2y, r2w, r2h = ROI2
            roi1 = np.ascontiguousarray(frame[r1y:r1y+r1h, r1x:r1x+r1w])
            roi2 = np.ascontiguousarray(frame[r2y:r2y+r2h, r2x:r2x+r2w])

            if prev_frame is not None:
                # ── Scene classification ───────────────
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                lighting, is_foggy, brightness, fog_idx = classify_scene(gray)

                # ── Process both ROIs ──────────────────
                mat1 = process_single_roi(prev_rois[0], roi1, gw1, gh1,
                                          lighting, is_foggy, num_rows, num_cols, use_gray)
                mat2 = process_single_roi(prev_rois[1], roi2, gw2, gh2,
                                          lighting, is_foggy, num_rows, num_cols, use_gray)

                comps1 = find_connected_components(mat1)
                comps2 = find_connected_components(mat2)

                # ── Tracking ───────────────────────────
                actual_fps = fps_val if fps_val > 1 else ASSUMED_FPS
                tracker1.update(comps1, gw1, gh1, r1x, r1y, actual_fps)
                tracker2.update(comps2, gw2, gh2, r2x, r2y, actual_fps)
                tracker1.check_counting_line(r1y, r1h)
                tracker2.check_counting_line(r2y, r2h)

                # ── Equalize ROIs for visualization ────
                for (rx, ry, rw, rh) in [ROI1, ROI2]:
                    r = frame[ry:ry+rh, rx:rx+rw]
                    g = cv2.cvtColor(r, cv2.COLOR_BGR2GRAY)
                    eq = adaptive_equalize(g, lighting)
                    frame[ry:ry+rh, rx:rx+rw] = cv2.cvtColor(eq, cv2.COLOR_GRAY2BGR)

                # ── Draw overlays ──────────────────────
                draw_grid_overlay(frame, r1x, r1y, gw1, gh1, mat1, num_rows, num_cols)
                draw_grid_overlay(frame, r2x, r2y, gw2, gh2, mat2, num_rows, num_cols)
                draw_tracking_info(frame, tracker1, r1x, r1y, r1w, r1h, "L1")
                draw_tracking_info(frame, tracker2, r2x, r2y, r2w, r2h, "L2")
                draw_hud(frame, fps_val, lighting, is_foggy, brightness, fog_idx, paused)
                draw_instructions(frame)

                # ── FPS calculation ────────────────────
                now = time.perf_counter()
                dt = now - prev_time
                if dt > 0:
                    inst_fps = 1.0 / dt
                    fps_val = fps_alpha * inst_fps + (1 - fps_alpha) * fps_val
                prev_time = now

                # ── Record ─────────────────────────────
                if args.record and writer is None:
                    h, w = frame.shape[:2]
                    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                    writer = cv2.VideoWriter(args.record, fourcc, 25.0, (w, h))
                if writer:
                    writer.write(frame)

                # ── Display ────────────────────────────
                if not args.no_display:
                    cv2.imshow(window_name, frame)

                frame_num += 1

            # ── Save current ROIs as previous ──────────
            prev_frame = frame
            prev_rois = (roi1, roi2)

            # ── Keystroke handling ─────────────────────
            if not args.no_display:
                effective_delay = max(1, int((sim_delay / speed_mult) * 1000)) if sim_delay > 0 else 1
                key = cv2.waitKey(effective_delay) & 0xFF
                if key in (ord('q'), 27):
                    break
                elif key == ord(' '):
                    paused = True
                elif key == ord('s'):
                    snap_name = f"snapshot_{snap_count:04d}.png"
                    cv2.imwrite(snap_name, frame)
                    snap_count += 1
                    print(f"  [Snapshot] Saved {snap_name}")
                elif key == ord('r'):
                    tracker1.reset(); tracker2.reset()
                    frame_num = 0
                    print("  [Reset] Trackers & counters cleared")
                elif key == ord('+') or key == ord('='):
                    speed_mult = min(speed_mult * 1.5, 10.0)
                    print(f"  [Speed] {speed_mult:.1f}x")
                elif key == ord('-'):
                    speed_mult = max(speed_mult / 1.5, 0.1)
                    print(f"  [Speed] {speed_mult:.1f}x")

    except KeyboardInterrupt:
        print("\n  [Interrupted by user]")

    # ── Summary ────────────────────────────────────────
    print(f"\n{'=' * 60}")
    print("  SESSION SUMMARY")
    print(f"{'=' * 60}")
    print(f"  Frames processed : {frame_num}")
    print(f"  Lane 1 count     : {tracker1.total_count}")
    print(f"  Lane 2 count     : {tracker2.total_count}")
    print(f"  Total vehicles   : {tracker1.total_count + tracker2.total_count}")
    print(f"  Total IDs        : {tracker1.next_id + tracker2.next_id}")
    if frame_num > 0:
        print(f"  Avg FPS          : {fps_val:.1f}")
    print(f"{'=' * 60}")

    if writer:
        writer.release()
        print(f"  Recording saved to: {args.record}")
    if not args.no_display:
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
