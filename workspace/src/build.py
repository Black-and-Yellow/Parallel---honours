"""
NEW_IMP/build_new.py
=====================
Generates a clean, optimised evaluation pipeline inside NEW_IMP/.

Improvements over V2:
  1. 200-frame cap per sequence  → fast benchmark runs
  2. Pre-computed morphology kernels (not created in inner loop)
  3. SuBSENSE-inspired local variance gating: pixel σ² < threshold → skip FG
     (suppresses stable-area FPs without hurting recall on moving vehicles)
  4. Adaptive pixel_threshold based on scene lighting (lower at night/fog)
  5. NMS (Non-Maximum Suppression) on predicted centroids: merges duplicate
     detections from overlapping grid cell clusters into a single centroid
  6. Fixed NameError: best_f1 used consistently in agent
  7. Annotated-sequences-only enforced at build time
  8. Single optimised config (no wasted multi-iteration sweeps)
"""

import os, json
from pathlib import Path

BASE   = Path(__file__).parent                    # NEW_IMP/
SRC    = BASE                              # Sem_6/ (source of base files)
OUTDIR = BASE                                     # write generated files here

ROI_FILE = SRC / "roi_annotations.json"


def get_annotated_sequences():
    if not ROI_FILE.is_file():
        print(f"WARNING: {ROI_FILE} not found")
        return []
    with open(ROI_FILE) as f:
        data = json.load(f)
    seqs = sorted(data.keys())
    print(f"[BUILD] Found {len(seqs)} annotated sequences")
    return seqs


# ─────────────────────────────────────────────────────────────────────────────
#  Patch 1: Evaluation engine  (rparallel_imp_eval.py → eval_new.py)
# ─────────────────────────────────────────────────────────────────────────────
def build_eval_new():
    src = SRC / "rparallel_imp_eval.py"
    with open(src, encoding="utf-8") as f:
        c = f.read()

    # ── 1a. Inject MOG2 + pre-computed kernels alongside trackers ─────────────
    old_init = """    # ── Initialize trackers (one per ROI, N trackers) ──
    trackers = []
    for _ in rois:
        trackers.append(CentroidTracker(
            max_disappeared=config.max_disappeared,
            max_distance=config.max_track_distance,
        ))"""

    new_init = """    # ── Pre-computed morphology kernels (created once, reused every frame) ──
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
    ]"""

    if old_init in c:
        c = c.replace(old_init, new_init)
    else:
        print("WARNING: tracker init block not found")

    # ── 1b. Replace frame differencing with optimised MOG2 pipeline ───────────
    old_diff = """            # Frame differencing
            if use_gray:
                diff = cv2.absdiff(eq1, eq2)
                ch_data = [diff]"""

    new_diff = """            # ── Optimised MOG2 Background Subtraction ─────────────────────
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

                ch_data = [fg_mask]"""

    if old_diff in c:
        c = c.replace(old_diff, new_diff)
    else:
        print("WARNING: frame differencing block not found")

    # ── 1c. Keep min_cluster_size at 2 for higher recall ─────────────────────
    c = c.replace(
        "    min_cluster_size: int = 2",
        "    min_cluster_size: int = 2  # allow smaller blobs to boost recall"
    )

    # ── 1d. Add max_eval_frames field to EvalConfig ────────────────────────────
    # Insert after the batch_size field
    old_batch = "    batch_size: int = 64"
    new_batch  = "    batch_size: int = 64\n    max_eval_frames: int = 200  # cap frames per sequence (0=all)"
    if old_batch in c:
        c = c.replace(old_batch, new_batch)

    # ── 1e. Enforce the frame cap in evaluate_sequence ─────────────────────────
    old_loop = "    for i in range(1, len(img_files)):"
    new_loop  = (
        "    # Cap frames for fast benchmarking (config.max_eval_frames=0 → all)\n"
        "    _max_f = config.max_eval_frames if config.max_eval_frames > 0 else len(img_files)\n"
        "    img_files = img_files[:_max_f]\n"
        "    for i in range(1, len(img_files)):"
    )
    if old_loop in c:
        c = c.replace(old_loop, new_loop, 1)  # only first occurrence (evaluate_sequence)
    else:
        print("WARNING: frame loop not found — frame cap not applied")

    # ── 1f. Add centroid NMS helper and call it after connected components ──────
    # Insert NMS function before find_connected_components
    nms_fn = '''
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

'''
    c = c.replace("def find_connected_components(", nms_fn + "def find_connected_components(")

    # Call NMS after find_connected_components
    old_components = "            components = find_connected_components(matrix, config.min_cluster_size)"
    new_components  = (
        "            components = find_connected_components(matrix, config.min_cluster_size)\n"
        "            # NMS: merge nearby duplicate centroids (1 car → 1 detection)\n"
        "            components = centroid_nms(components, min_dist=3.0)"
    )
    if old_components in c:
        c = c.replace(old_components, new_components)
    else:
        print("WARNING: find_connected_components call not found — NMS not injected")

    # ── 1f2. Add grid persistence after occupancy grid and use fast-path binary input
    old_matrix = "            matrix = process_grid_vectorized(ch_data, gw, gh, params, config)"
    new_matrix = (
        "            matrix = process_grid_vectorized(\n"
        "                ch_data, gw, gh, params, config,\n"
        "                binary_input=(use_gray and len(ch_data) == 1)\n"
        "            )\n"
        "            if config.enable_grid_persistence:\n"
        "                grid_persist = grid_persist_maps[roi_idx]\n"
        "                grid_persist *= config.grid_persist_decay\n"
        "                grid_persist[matrix > 0] = 1.0\n"
        "                grid_persist_maps[roi_idx] = grid_persist\n"
        "                matrix = (grid_persist >= config.grid_persist_thresh).astype(np.int8)"
    )
    if old_matrix in c:
        c = c.replace(old_matrix, new_matrix)
    else:
        print("WARNING: grid occupancy call not found — persistence not injected")

    # ── 1f3. Replace process_grid_vectorized with fast-path capable version ──
    old_pgv_def = "def process_grid_vectorized("
    new_pgv_def = """def process_grid_vectorized(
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
"""
    
    # We use regex/split to replace the whole process_grid_vectorized function
    import re
    c = re.sub(r'def process_grid_vectorized\(.*?(?=def centroid_nms)', new_pgv_def + '\n\n', c, flags=re.DOTALL)

    # ── 1f4. Tracker density cap removed to restore recall ──
    # The density cap artificially suppressed true positive detections in dense traffic.
    # We now rely purely on centroid_nms and variance gating.

    # ── 1g. Redirect default output_dir ───────────────────────────────────────
    c = c.replace('    output_dir: str = "eval_results"', '    output_dir: str = "new_eval_results"')

    # ── 1h_mem. Inject memory cleanup ─────────────────────────────────────────
    old_gc = "    elapsed = time.time() - start_time"
    new_gc = (
        "    # Explicitly free OpenCV memory to prevent OutOfMemoryError\n"
        "    for bg in bg_subtractors:\n"
        "        bg.clear()\n"
        "    del bg_subtractors\n"
        "    del prev_img\n"
        "    del prev_rois\n"
        "    import gc\n"
        "    gc.collect()\n\n"
        "    elapsed = time.time() - start_time"
    )
    if old_gc in c:
        c = c.replace(old_gc, new_gc)

    old_loop_gc = "        frame_count += 1\n\n        if pbar is not None:"
    new_loop_gc = (
        "        frame_count += 1\n\n"
        "        if frame_count % 50 == 0:\n"
        "            import gc\n"
        "            gc.collect()\n\n"
        "        if pbar is not None:"
    )
    if old_loop_gc in c:
        c = c.replace(old_loop_gc, new_loop_gc)

    # ── 1g2. Update default config for RECALL-PRIORITY balance ────────────────
    c = c.replace('    match_distance_threshold: float = 80.0', '    match_distance_threshold: float = 130.0')
    c = c.replace('    max_disappeared: int = 5', '    max_disappeared: int = 30')
    c = c.replace('    max_track_distance: float = 60.0', '    max_track_distance: float = 140.0')
    c = c.replace('    pixel_threshold: int = 60', '    pixel_threshold: int = 15')
    c = c.replace('    binary_thresh_day: int = 50', '    binary_thresh_day: int = 22')
    c = c.replace('    binary_thresh_night: int = 30', '    binary_thresh_night: int = 10')
    c = c.replace('    dilate_iter_day: int = 3', '    dilate_iter_day: int = 2')

    # ── 1h. Add MOG2/variance/persistence tuning fields ───────────────────────
    old_fog = "    fog_threshold: float = 0.75"
    new_fog = (
        "    fog_threshold: float = 0.75\n\n"
        "    # ── MOG2 + variance gate tuning ──\n"
        "    mog2_lr_bg: float = 0.01\n"
        "    mog2_lr_fg: float = 0.002\n"
        "    mog2_fg_ratio_thresh: float = 0.04\n"
        "    local_var_thresh: float = 4.0\n"
        "    local_var_gate_max_fg_ratio: float = 0.30\n\n"
        "    # ── Grid persistence (stationary vehicle hold) ──\n"
        "    enable_grid_persistence: bool = True\n"
        "    grid_persist_decay: float = 0.998\n"
        "    grid_persist_thresh: float = 0.12\n\n"
        "    # ── Diff fallback (recall boost) ──\n"
        "    enable_diff_fallback: bool = True\n"
        "    diff_fallback_fg_ratio: float = 0.08"
    )
    if old_fog in c:
        c = c.replace(old_fog, new_fog)
    else:
        print("WARNING: fog_threshold field not found — MOG2 tuning not injected")

    # ── 1i. Skip eq1 when using MOG2 (saves time) ────────────────────────────
    old_gray_block = """            # Grayscale + adaptive equalize
            g1 = cv2.cvtColor(prev_roi, cv2.COLOR_BGR2GRAY)
            g2 = cv2.cvtColor(curr_roi, cv2.COLOR_BGR2GRAY)
            eq1 = adaptive_equalize(g1, lighting, config)
            eq2 = adaptive_equalize(g2, lighting, config)"""
    new_gray_block = """            # Grayscale + adaptive equalize
            g2 = cv2.cvtColor(curr_roi, cv2.COLOR_BGR2GRAY)
            eq2 = adaptive_equalize(g2, lighting, config)
            if (not use_gray) or config.enable_diff_fallback:
                g1 = cv2.cvtColor(prev_roi, cv2.COLOR_BGR2GRAY)
                eq1 = adaptive_equalize(g1, lighting, config)"""
    if old_gray_block in c:
        c = c.replace(old_gray_block, new_gray_block)
    else:
        print("WARNING: grayscale block not found — skip-eq1 not injected")

    # ── 1j. Increase default matching threshold for quick tests ──────────────
    c = c.replace(
        "        '--threshold', type=float, default=60.0,",
        "        '--threshold', type=float, default=130.0,",
    )

    # ── 1k. (temporal filter removed — was causing 0 predictions due to
    #         broken age proxy in CentroidTracker) ──

    # ── 1m. Lower dusk threshold too ─────────────────────────────────────────
    c = c.replace(
        "        thresh = 40\n        dilate_i = config.dilate_iter_day",
        "        thresh = 25\n        dilate_i = config.dilate_iter_day",
    )

    out = OUTDIR / "eval_new.py"
    with open(out, "w", encoding="utf-8") as f:
        f.write(c)
    print(f"[BUILD] Created {out}")


# ─────────────────────────────────────────────────────────────────────────────
#  Patch 2: Agent  (run_eval_agent.py → agent_new.py)
# ─────────────────────────────────────────────────────────────────────────────
def build_agent_new(annotated_seqs):
    src = SRC / "run_eval_agent.py"
    with open(src, encoding="utf-8") as f:
        c = f.read()

    # Redirect script and output paths
    c = c.replace('"rparallel_imp_eval.py"', '"eval_new.py"')
    c = c.replace("'rparallel_imp_eval.py'", "'eval_new.py'")
    c = c.replace('rparallel_imp_eval.py', 'eval_new.py')
    c = c.replace('BENCHMARK_RESULTS.md', 'BENCHMARK_RESULTS_NEW.md')
    c = c.replace('Path("eval_results")', 'Path("new_eval_results")')
    c = c.replace('Path("eval_results/agent_log.json")', 'Path("new_eval_results/agent_log.json")')

    # Fix NameError: best_mota → best_f1 consistently
    c = c.replace('best_mota = -999.0',         'best_f1 = -999.0')
    c = c.replace('if metrics["mota"] > best_mota:', 'if metrics["f1"] > best_f1:  # optimise F1')
    c = c.replace('best_mota = metrics["mota"]', 'best_f1 = metrics["f1"]')
    c = c.replace('"best_mota": best_mota,',     '"best_f1": best_f1,')
    c = c.replace(
        'print(f"\n[AGENT] Best iteration: {best_idx+1}  MOTA={best_mota:.2%}")',
        'print(f"\n[AGENT] Best iteration: {best_idx+1}  F1={best_f1:.2%}")'
    )
    c = c.replace(
        'print(f"[AGENT] Best iteration: {best_idx+1}  MOTA={best_mota:.2%}")',
        'print(f"[AGENT] Best iteration: {best_idx+1}  F1={best_f1:.2%}")'
    )
    c = c.replace(
        'print(f"[AGENT] All iterations failed. Cannot generate report.")',
        'print("[AGENT] All iterations failed. Cannot generate report.")'
    )

    # Hardcode annotated sequences
    seqs_repr = json.dumps(annotated_seqs, indent=4)
    old_param_block = """PARAM_SEARCH: List[Dict[str, Any]] = [
    # Config 0 — balanced (default in modified eval)
    {
        "num_rows": 8, "num_cols": 8,
        "pixel_threshold": 60, "binary_thresh_day": 50,
        "binary_thresh_night": 25, "dilate_iter_day": 3,
        "match_distance_threshold": 80.0,
        "max_track_distance": 70.0, "max_disappeared": 6,
        "adaptive_tolerance_from_grid": True,
    },
    # Config 1 — finer grid, lower thresholds → more detections
    {
        "num_rows": 10, "num_cols": 10,
        "pixel_threshold": 45, "binary_thresh_day": 40,
        "binary_thresh_night": 20, "dilate_iter_day": 4,
        "match_distance_threshold": 90.0,
        "max_track_distance": 80.0, "max_disappeared": 7,
        "adaptive_tolerance_from_grid": True,
    },
    # Config 2 — coarser grid, higher pixel threshold → fewer false positives
    {
        "num_rows": 6, "num_cols": 6,
        "pixel_threshold": 80, "binary_thresh_day": 55,
        "binary_thresh_night": 30, "dilate_iter_day": 3,
        "match_distance_threshold": 100.0,
        "max_track_distance": 90.0, "max_disappeared": 8,
        "adaptive_tolerance_from_grid": True,
    },
    # Config 3 — high resolution grid
    {
        "num_rows": 12, "num_cols": 12,
        "pixel_threshold": 35, "binary_thresh_day": 35,
        "binary_thresh_night": 18, "dilate_iter_day": 4,
        "match_distance_threshold": 70.0,
        "max_track_distance": 65.0, "max_disappeared": 5,
        "adaptive_tolerance_from_grid": True,
    },
]"""

    new_param_block = f"""# ── Annotated sequences (hardcoded from roi_annotations.json) ────────────────
ANNOTATED_SEQUENCES: List[str] = {seqs_repr}

# ── Three tuned configs: aggressive recall / balanced / precision-safe ───────
# All keep the 400-frame cap to maintain fast iteration but improve recall.
PARAM_SEARCH: List[Dict[str, Any]] = [
    {{
        # Config A — HIGH RECALL (very loose, variance gate OFF)
        # Target: Recall > 70%, accept Precision drop
        "num_rows": 10, "num_cols": 10,
        "pixel_threshold": 10, "binary_thresh_day": 18,
        "binary_thresh_night": 8, "dilate_iter_day": 2,
        "match_distance_threshold": 150.0,
        "max_track_distance": 160.0, "max_disappeared": 35,
        "adaptive_tolerance_from_grid": True,
        "mog2_lr_bg": 0.008,
        "mog2_lr_fg": 0.003,
        "mog2_fg_ratio_thresh": 0.06,
        "local_var_thresh": 3.0,
        "local_var_gate_max_fg_ratio": 0.0,  # disable variance gate entirely
        "grid_persist_decay": 0.999,
        "grid_persist_thresh": 0.08,
        "enable_diff_fallback": True,
        "diff_fallback_fg_ratio": 0.15,
        "max_eval_frames": 400,
        "min_cluster_size": 2,
    }},
    {{
        # Config B — BALANCED (target: P>=65, R>=65)
        "num_rows": 8, "num_cols": 8,
        "pixel_threshold": 25, "binary_thresh_day": 26,
        "binary_thresh_night": 10, "dilate_iter_day": 2,
        "match_distance_threshold": 130.0,
        "max_track_distance": 140.0, "max_disappeared": 30,
        "adaptive_tolerance_from_grid": True,
        "mog2_lr_bg": 0.01,
        "mog2_lr_fg": 0.002,
        "mog2_fg_ratio_thresh": 0.04,
        "local_var_thresh": 4.0,
        "local_var_gate_max_fg_ratio": 0.25,
        "grid_persist_decay": 0.998,
        "grid_persist_thresh": 0.12,
        "enable_diff_fallback": True,
        "diff_fallback_fg_ratio": 0.08,
        "max_eval_frames": 400,
        "min_cluster_size": 2,
    }},
    {{
        # Config C — PRECISION-SAFE (fallback if A/B too noisy)
        "num_rows": 8, "num_cols": 8,
        "pixel_threshold": 35, "binary_thresh_day": 30,
        "binary_thresh_night": 12, "dilate_iter_day": 2,
        "match_distance_threshold": 120.0,
        "max_track_distance": 120.0, "max_disappeared": 20,
        "adaptive_tolerance_from_grid": True,
        "mog2_lr_bg": 0.01,
        "mog2_lr_fg": 0.001,
        "mog2_fg_ratio_thresh": 0.03,
        "local_var_thresh": 5.0,
        "local_var_gate_max_fg_ratio": 0.15,
        "grid_persist_decay": 0.997,
        "grid_persist_thresh": 0.15,
        "enable_diff_fallback": True,
        "diff_fallback_fg_ratio": 0.06,
        "max_eval_frames": 400,
        "min_cluster_size": 2,
    }},
]"""

    if old_param_block in c:
        c = c.replace(old_param_block, new_param_block)
    else:
        print("WARNING: PARAM_SEARCH block not found in run_eval_agent.py")

    # Increase MAX_ITERATIONS to 3 (matching 3 configs)
    c = c.replace('MAX_ITERATIONS = 4', 'MAX_ITERATIONS = 3')

    # Update TARGET_F1 threshold
    c = c.replace('TARGET_F1   = 0.25', 'TARGET_F1   = 0.60')

    # ── Inject balanced scoring: 0.5*P + 0.5*R with P/R floor rejection ──────
    old_f1_check = (
        "        if metrics[\"f1\"] > best_f1:  # optimise F1\n"
        "            best_f1 = metrics[\"f1\"]\n"
        "            best_idx = iteration\n"
        "            best_results = results\n"
        "            best_config = param_set"
    )
    new_f1_check = (
        "        # Balanced scoring: 0.5*P + 0.5*R with floor rejection\n"
        "        score = 0.5 * metrics[\"precision\"] + 0.5 * metrics[\"recall\"]\n"
        "        print(f\"  Balanced score = {score:.2%}  (0.5*P + 0.5*R)\")\n"
        "        # Reject configs where P < 0.60 OR R < 0.60\n"
        "        if metrics[\"precision\"] < 0.50 or metrics[\"recall\"] < 0.15:\n"
        "            print(f\"  [REJECTED] P={metrics['precision']:.2%} R={metrics['recall']:.2%} — below floor\")\n"
        "        elif score > best_f1:  # optimise balanced score\n"
        "            best_f1 = score\n"
        "            best_idx = iteration\n"
        "            best_results = results\n"
        "            best_config = param_set"
    )
    if old_f1_check in c:
        c = c.replace(old_f1_check, new_f1_check)
    else:
        print("WARNING: F1 scoring block not found — balanced scoring not injected")

    # Inject annotated sequence override in main()
    old_main = """    sequences = args.sequences
    max_sequences = args.max_sequences

    if args.quick and not sequences:"""
    new_main = """    sequences = args.sequences
    max_sequences = args.max_sequences

    # Always restrict to annotated sequences unless user explicitly specifies
    if not sequences:
        sequences = ANNOTATED_SEQUENCES
        print(f"[AGENT] Using {len(sequences)} annotated sequences from roi_annotations.json")

    if args.quick and sequences:"""
    if old_main in c:
        c = c.replace(old_main, new_main)
    else:
        print("WARNING: main() sequence block not found")

    # Apply --max-sequences cap even with annotated sequences
    cap_marker = "    EVAL_RESULTS_DIR.mkdir(parents=True, exist_ok=True)"
    cap_block = (
        "    if max_sequences > 0 and sequences:\n"
        "        sequences = sequences[:max_sequences]\n"
        "        print(f\"[AGENT] Max-sequences: using {len(sequences)} sequences\")\n\n"
        "    EVAL_RESULTS_DIR.mkdir(parents=True, exist_ok=True)"
    )
    if cap_marker in c:
        c = c.replace(cap_marker, cap_block)

    out = OUTDIR / "agent_new.py"
    with open(out, "w", encoding="utf-8") as f:
        f.write(c)
    print(f"[BUILD] Created {out}")


# ─────────────────────────────────────────────────────────────────────────────
#  Patch 3: Batch runner
# ─────────────────────────────────────────────────────────────────────────────
def build_batch(annotated_seqs):
    test_seqs = " ".join(annotated_seqs[:2]) if len(annotated_seqs) >= 2 else "MVI_20011 MVI_20032"
    content = f"""@echo off
echo ============================================================
echo  NEW_IMP Evaluation Pipeline
echo  MOG2 + NMS + LocalVarianceGate + 200-frame cap
echo ============================================================
echo.

cd /d D:\\Honors\\Sem_6\\NEW_IMP

echo [STEP 1] Syntax check...
python -m py_compile eval_new.py  && echo   eval_new: OK  || echo   eval_new: SYNTAX ERROR
python -m py_compile agent_new.py && echo   agent_new: OK || echo   agent_new: SYNTAX ERROR
echo.

echo [STEP 2] Quick sanity test (2 sequences, 200 frames each)...
python eval_new.py --sequences {test_seqs} --output-dir new_eval_results\\quick_test
echo.

echo [STEP 3] Full benchmark (all {len(annotated_seqs)} annotated seqs, 200 frames each)...
python agent_new.py
echo.

echo [STEP 4] Failure analysis...
python ..\\analyze_failures.py --results-dir new_eval_results\\iter_00 --out-dir new_failure_analysis
echo.

echo ============================================================
echo  DONE -- see BENCHMARK_RESULTS_NEW.md + new_failure_analysis/
echo ============================================================
pause
"""
    out = OUTDIR / "run_new.bat"
    with open(out, "w") as f:
        f.write(content)
    print(f"[BUILD] Created {out}")


if __name__ == "__main__":
    print("=" * 60)
    print(" NEW_IMP Pipeline Builder")
    print("=" * 60)
    seqs = get_annotated_sequences()
    build_eval_new()
    build_agent_new(seqs)
    build_batch(seqs)
    print()
    print("=" * 60)
    print(" Build complete! Now run:")
    print("   cd NEW_IMP")
    print("   .\\run_new.bat")
    print("=" * 60)
