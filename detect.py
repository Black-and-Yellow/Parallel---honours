"""
================================================================================
Real-Time Classical Computer Vision Traffic Analysis & Vehicle Detection
================================================================================
Author: Honors Project Team
Repository: https://github.com/Black-and-Yellow/honors.git

Usage:
  # 1. From live webcam
  python detect.py --source 0

  # 2. From a video file
  python detect.py --source traffic_video.mp4

  # 3. From UA-DETRAC image directory
  python detect.py --source path/to/MVI_39761

  # 4. Save output video without GUI window (headless server)
  python detect.py --source traffic.mp4 --record output.mp4 --no-display

Controls:
  'q' or ESC - Exit
  SPACE      - Pause / Resume
  's'        - Save snapshot
  'r'        - Reset tracking counters
"""

import os
import sys
import time
import json
import argparse
from pathlib import Path

import cv2
import numpy as np

from core.scene_classifier import classify_scene, adaptive_equalize
from core.background_subtractor import AdaptiveBackgroundSubtractor
from core.grid_detector import GridDetector
from core.tracker import CentroidTracker


def load_config(config_path="data/config.json"):
    cfg_p = Path(config_path)
    if not cfg_p.exists():
        cfg_p = Path(__file__).parent / "data" / "config.json"
    if cfg_p.exists():
        with open(cfg_p, "r") as f:
            return json.load(f)
    return {
        "grids": {"rows": 7, "cols": 14},
        "pixel_threshold": 100,
        "max_disappeared": 5,
        "max_distance": 60,
        "pixels_per_meter": 15.0,
        "assumed_fps": 25.0
    }


def load_rois_for_source(source_path, roi_file="data/roi_annotations.json", frame_shape=(540, 960)):
    h, w = frame_shape[:2]
    default_rois = [
        (int(w * 0.55), int(h * 0.28), int(w * 0.35), int(h * 0.35)),
        (int(w * 0.20), int(h * 0.28), int(w * 0.35), int(h * 0.35))
    ]

    roi_p = Path(roi_file)
    if not roi_p.exists():
        roi_p = Path(__file__).parent / "data" / "roi_annotations.json"

    if roi_p.exists():
        try:
            with open(roi_p, "r") as f:
                annotations = json.load(f)
            seq_name = Path(source_path).name
            if seq_name in annotations:
                print(f"[ROI] Loaded custom ROI zone for sequence '{seq_name}'")
                rois = [tuple(r) for r in annotations[seq_name][:2]]
                while len(rois) < 2:
                    rois.append(default_rois[len(rois)])
                return rois
        except Exception as e:
            print(f"[ROI Warning] Failed reading ROI file: {e}")

    print("[ROI] Using calibrated default dual-lane ROIs")
    return default_rois


def frame_generator(source):
    if source.isdigit():
        cap = cv2.VideoCapture(int(source))
        if not cap.isOpened():
            raise RuntimeError(f"Unable to open camera index {source}")
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            yield frame
        cap.release()
        return

    src_p = Path(source)
    if src_p.is_dir():
        exts = {".jpg", ".jpeg", ".png", ".bmp"}
        files = sorted(f for f in src_p.iterdir() if f.suffix.lower() in exts)
        if not files:
            raise RuntimeError(f"No valid image files found in {source}")
        for fp in files:
            frame = cv2.imread(str(fp))
            if frame is not None:
                yield frame
        return

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video source: {source}")
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        yield frame
    cap.release()


def draw_hud(frame, fps, lighting, is_foggy, brightness, fog_idx, total_vehicles, paused=False):
    h, w = frame.shape[:2]
    overlay = frame.copy()
    cv2.rectangle(overlay, (10, 10), (380, 145), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

    badge_color = (0, 255, 0) if lighting == 'day' else ((0, 165, 255) if lighting == 'dusk' else (0, 0, 255))
    cv2.putText(frame, "TRAFFIC CV PIPELINE", (20, 35), cv2.FONT_HERSHEY_DUPLEX, 0.65, (255, 255, 255), 1)
    cv2.putText(frame, f"Throughput: {fps:.1f} FPS (CPU)", (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    
    scene_str = f"{lighting.upper()}" + (" + FOG" if is_foggy else "")
    cv2.putText(frame, f"Scene: {scene_str} (B:{brightness:.0f}, F:{fog_idx:.2f})", (20, 85),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, badge_color, 1)

    cv2.putText(frame, f"Vehicles Counted: {total_vehicles}", (20, 110),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)

    status_str = "PAUSED (Space to Resume)" if paused else "RUNNING ('q' to Quit)"
    cv2.putText(frame, status_str, (20, 135), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                (0, 165, 255) if paused else (200, 200, 200), 1)


def draw_lane_visualization(frame, tracker, roi, gw, gh, matrix, rows, cols, lane_tag="L"):
    rx, ry, rw, rh = roi

    # Draw ROI boundaries
    cv2.rectangle(frame, (rx, ry), (rx + rw, ry + rh), (100, 100, 100), 1)

    # Draw tripwire counting line
    line_y = int(ry + rh * 0.5)
    cv2.line(frame, (rx, line_y), (rx + rw, line_y), (0, 140, 255), 2)
    cv2.putText(frame, f"{lane_tag} Count: {tracker.total_count}", (rx + 5, line_y - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 140, 255), 1)

    # Draw grid occupancy points
    for r in range(rows):
        for c in range(cols):
            if matrix[r, c] > 0:
                cx = rx + int((c + 0.5) * gw)
                cy = ry + int((r + 0.5) * gh)
                cv2.circle(frame, (cx, cy), 3, (0, 255, 0), -1)

    # Draw tracked vehicle bounding boxes
    for oid, (cx, cy) in tracker.objects.items():
        speed = tracker.speeds.get(oid, 0.0)
        bx1 = int(cx - gw)
        by1 = int(cy - gh)
        bx2 = int(cx + gw)
        by2 = int(cy + gh)

        cv2.rectangle(frame, (bx1, by1), (bx2, by2), (255, 255, 0), 2)
        cv2.circle(frame, (int(cx), int(cy)), 4, (0, 0, 255), -1)

        label = f"ID:{oid} | {speed:.1f} km/h"
        cv2.putText(frame, label, (bx1, max(by1 - 6, 15)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1)


def main():
    parser = argparse.ArgumentParser(
        description="Classical CV Real-Time Vehicle Detection & Traffic Analysis"
    )
    parser.add_argument("--source", type=str, default="0",
                        help="Video file, webcam index (e.g. 0), or image sequence directory.")
    parser.add_argument("--roi-file", type=str, default="data/roi_annotations.json",
                        help="Path to JSON file containing camera ROI zones.")
    parser.add_argument("--record", type=str, default=None,
                        help="Path to record output video (e.g. output.mp4).")
    parser.add_argument("--no-display", action="store_true",
                        help="Run in headless mode without opening GUI window.")
    parser.add_argument("--sim-fps", type=float, default=0.0,
                        help="Simulate specific playback FPS (0 = fastest CPU throughput).")
    args = parser.parse_args()

    cfg = load_config()
    rows = cfg["grids"]["rows"]
    cols = cfg["grids"]["cols"]

    print("=" * 70)
    print("  REAL-TIME CLASSICAL CV TRAFFIC ANALYSIS & VEHICLE DETECTOR")
    print("=" * 70)
    print(f"  Input Source : {args.source}")
    print(f"  Grid Lattice : {rows} x {cols}")
    print(f"  Headless Mode: {args.no_display}")
    if args.record:
        print(f"  Record Video : {args.record}")
    print("=" * 70)

    gen = frame_generator(args.source)

    try:
        first_frame = next(gen)
    except StopIteration:
        print("[Error] No frames available from source.")
        return

    rois = load_rois_for_source(args.source, args.roi_file, first_frame.shape)

    bg_subs = [
        AdaptiveBackgroundSubtractor(
            lr_bg=cfg.get("mog2_lr_bg", 0.01),
            lr_fg=cfg.get("mog2_lr_fg", 0.002),
            fg_ratio_thresh=cfg.get("mog2_fg_ratio_thresh", 0.04),
            local_var_thresh=cfg.get("local_var_thresh", 4.0)
        ) for _ in rois
    ]
    detectors = [
        GridDetector(
            rows=rows, cols=cols,
            pixel_threshold=cfg.get("pixel_threshold", 100)
        ) for _ in rois
    ]
    trackers = [
        CentroidTracker(
            max_disappeared=cfg.get("max_disappeared", 5),
            max_distance=cfg.get("max_distance", 60),
            pixels_per_meter=cfg.get("pixels_per_meter", 15.0),
            speed_alpha=cfg.get("speed_ema_alpha", 0.3),
            assumed_fps=cfg.get("assumed_fps", 25.0)
        ) for _ in rois
    ]

    writer = None
    if args.record:
        h, w = first_frame.shape[:2]
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(args.record, fourcc, 25.0, (w, h))

    fps_val = 0.0
    prev_time = time.perf_counter()
    paused = False
    snap_count = 0
    window_name = "Traffic CV Pipeline - Vehicle Detector"

    def process_and_draw(frame):
        nonlocal fps_val, prev_time
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        lighting, is_foggy, brightness, fog_idx = classify_scene(gray)

        total_counted = sum(t.total_count for t in trackers)

        for i, (rx, ry, rw, rh) in enumerate(rois):
            roi_bgr = frame[ry:ry+rh, rx:rx+rw]
            roi_gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
            eq_gray = adaptive_equalize(roi_gray, lighting)

            fg_mask = bg_subs[i].apply(eq_gray)
            comps, matrix = detectors[i].detect(fg_mask, min_dist_nms=cfg.get("nms_min_dist", 3.0))

            gw = rw // cols
            gh = rh // rows
            trackers[i].update(comps, gw, gh, rx, ry, current_fps=fps_val)
            trackers[i].check_counting_line(ry, rh, frac=cfg.get("counting_line_frac", 0.5))

            draw_lane_visualization(frame, trackers[i], rois[i], gw, gh, matrix, rows, cols, f"Lane {i+1}")

        now = time.perf_counter()
        dt = now - prev_time
        if dt > 0:
            inst_fps = 1.0 / dt
            fps_val = 0.1 * inst_fps + 0.9 * fps_val
        prev_time = now

        draw_hud(frame, fps_val, lighting, is_foggy, brightness, fog_idx, total_counted, paused)

    # Process first frame
    process_and_draw(first_frame)
    if writer:
        writer.write(first_frame)
    if not args.no_display:
        cv2.imshow(window_name, first_frame)

    sim_delay = (1.0 / args.sim_fps) if args.sim_fps > 0 else 0.001

    try:
        for frame in gen:
            while paused and not args.no_display:
                key = cv2.waitKey(50) & 0xFF
                if key == ord(' '):
                    paused = False
                    prev_time = time.perf_counter()
                    break
                elif key in (ord('q'), 27):
                    raise KeyboardInterrupt
                elif key == ord('s'):
                    snap_path = f"snapshot_{snap_count:04d}.png"
                    cv2.imwrite(snap_path, frame)
                    snap_count += 1
                    print(f"[Snapshot] Saved {snap_path}")
                elif key == ord('r'):
                    for t in trackers:
                        t.reset()
                    print("[Reset] Vehicle trackers and counters reset.")

            process_and_draw(frame)

            if writer:
                writer.write(frame)

            if not args.no_display:
                cv2.imshow(window_name, frame)
                delay_ms = max(1, int(sim_delay * 1000))
                key = cv2.waitKey(delay_ms) & 0xFF
                if key in (ord('q'), 27):
                    break
                elif key == ord(' '):
                    paused = True
                elif key == ord('s'):
                    snap_path = f"snapshot_{snap_count:04d}.png"
                    cv2.imwrite(snap_path, frame)
                    snap_count += 1
                    print(f"[Snapshot] Saved {snap_path}")
                elif key == ord('r'):
                    for t in trackers:
                        t.reset()
                    print("[Reset] Vehicle trackers and counters reset.")

    except KeyboardInterrupt:
        print("\n[Interrupted] Stopping video stream...")
    finally:
        if writer:
            writer.release()
            print(f"[Export] Saved output video to: {args.record}")
        if not args.no_display:
            cv2.destroyAllWindows()

    print("=" * 70)
    print("  TRAFFIC ANALYSIS RUN FINISHED")
    for i, t in enumerate(trackers):
        print(f"  Lane {i+1} Counted: {t.total_count} vehicles")
    print("=" * 70)


if __name__ == "__main__":
    main()
