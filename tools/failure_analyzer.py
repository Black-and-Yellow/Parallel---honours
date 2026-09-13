"""
analyze_failures.py
====================
Reads the best V2 evaluation results, identifies sequences with low F1/Precision/Recall,
samples representative frames, runs heuristic image analysis to diagnose WHY the score is low,
and writes annotated images + a Markdown report into failure_analysis/.

Usage:
    python analyze_failures.py [--results-dir eval_results_v2/iter_00]
                               [--images-root D:/Honors/IIT-Hyd-Intern/DETRAC-Images/DETRAC-Images]
                               [--threshold 0.55]
                               [--out-dir failure_analysis]
"""

import argparse, json, os, sys, cv2
import numpy as np
from pathlib import Path
from datetime import datetime

# ─── Defaults ────────────────────────────────────────────────────────────────
DEFAULT_RESULTS_DIR  = "eval_results_v2/iter_00"
DEFAULT_IMAGES_ROOT  = r"D:\Honors\IIT-Hyd-Intern\DETRAC-Images\DETRAC-Images"
DEFAULT_THRESHOLD    = 0.55          # F1 below this → "low-performing"
DEFAULT_OUT_DIR      = "failure_analysis"
SAMPLE_FRAMES        = 6            # How many sample frames to save per bad sequence
ROI_ANNOT_FILE       = "roi_annotations.json"


# ─────────────────────────────────────────────────────────────────────────────
#  Image heuristics
# ─────────────────────────────────────────────────────────────────────────────

def brightness(gray: np.ndarray) -> float:
    return float(np.mean(gray))

def contrast(gray: np.ndarray) -> float:
    return float(np.std(gray))

def fog_index(gray: np.ndarray) -> float:
    dark = cv2.erode(gray, np.ones((15, 15), np.uint8))
    return 1.0 - float(np.mean(dark)) / 255.0

def blur_score(gray: np.ndarray) -> float:
    """Laplacian variance — higher = sharper."""
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())

def rain_score(gray: np.ndarray) -> float:
    """High-frequency vertical structure = likely rain streaks."""
    sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    return float(np.mean(np.abs(sobel_y)))

def traffic_density(gray: np.ndarray, roi: tuple) -> float:
    """Estimate how much of the ROI is covered by non-background pixels."""
    rx, ry, rw, rh = roi
    roi_crop = gray[ry:ry+rh, rx:rx+rw]
    _, th = cv2.threshold(roi_crop, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return float(np.sum(th > 0)) / max(1, th.size)

def night_score(gray: np.ndarray) -> float:
    return 1.0 - brightness(gray) / 128.0   # 0=bright day, 1=pitch black


def analyse_frame_set(img_paths, roi_list):
    """Run heuristics on a list of image paths and return aggregate stats."""
    stats = {
        'brightness': [], 'contrast': [], 'fog': [],
        'blur': [], 'rain': [], 'night': [], 'density': [],
    }
    for p in img_paths:
        img = cv2.imread(p)
        if img is None:
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        stats['brightness'].append(brightness(gray))
        stats['contrast'].append(contrast(gray))
        stats['fog'].append(fog_index(gray))
        stats['blur'].append(blur_score(gray))
        stats['rain'].append(rain_score(gray))
        stats['night'].append(night_score(gray))
        if roi_list:
            stats['density'].append(traffic_density(gray, roi_list[0]))

    agg = {k: float(np.mean(v)) if v else 0.0 for k, v in stats.items()}
    return agg


def diagnose(agg: dict, precision: float, recall: float) -> list:
    """Return a list of human-readable reasons based on image statistics."""
    reasons = []

    # Low Precision (lots of FPs — grid fires on non-vehicle pixels)
    if precision < 0.5:
        if agg['fog'] > 0.55:
            reasons.append(
                f"🌫️  HIGH FOG ({agg['fog']:.2f}): Fog causes uniform brightness "
                "across the ROI, causing random grid cells to exceed the threshold."
            )
        if agg['rain'] > 12.0:
            reasons.append(
                f"🌧️  RAIN / NOISE ({agg['rain']:.1f} sobel-y): Rain streaks create "
                "many high-frequency vertical edges inside the grid, triggering false detections."
            )
        if agg['blur'] < 50:
            reasons.append(
                f"📷  CAMERA BLUR (Laplacian={agg['blur']:.1f}): Low sharpness means "
                "background texture changes look like moving objects to MOG2."
            )
        if agg['density'] > 0.4:
            reasons.append(
                f"🚗  HIGH TRAFFIC DENSITY ({agg['density']:.2f}): When vehicles pack "
                "closely together, the merged foreground blob produces multiple centroid "
                "detections per cluster (over-splitting)."
            )
        if agg['night'] > 0.55:
            reasons.append(
                f"🌙  NIGHT SCENE (brightness={agg['brightness']:.1f}): Headlights and "
                "reflections on wet road produce unstable foreground masks with many FPs."
            )
        if agg['contrast'] < 20:
            reasons.append(
                f"⬜  LOW CONTRAST ({agg['contrast']:.1f}): Very flat scene (overcast/fog) "
                "makes MOG2 background model unstable, increasing false positive rate."
            )

    # Low Recall (lots of FNs — grid misses real vehicles)
    if recall < 0.5:
        if agg['density'] < 0.05:
            reasons.append(
                f"🔎  VERY SPARSE TRAFFIC ({agg['density']:.2f}): Vehicles occupy a tiny "
                "fraction of the ROI. Small or distant cars don't fill enough grid cells "
                "to exceed the pixel_threshold."
            )
        if agg['blur'] < 30:
            reasons.append(
                f"📷  EXTREME BLUR (Laplacian={agg['blur']:.1f}): Camera jitter or "
                "motion blur makes vehicles blend into the background for MOG2."
            )
        if agg['night'] > 0.7:
            reasons.append(
                f"🌙  VERY DARK SCENE (brightness={agg['brightness']:.1f}): "
                "Dark vehicles on a dark road are nearly invisible to MOG2."
            )
        if agg['fog'] > 0.65:
            reasons.append(
                f"🌫️  SEVERE FOG ({agg['fog']:.2f}): Vehicles have very low contrast "
                "against a bright foggy background, making them disappear in the "
                "foreground mask."
            )

    # General
    if not reasons:
        reasons.append(
            "ℹ️  No single dominant failure mode detected. The low score may be due "
            "to ROI alignment issues, annotation mismatches, or unusual road geometry "
            "causing vehicles to partially overlap with ROI boundaries."
        )

    return reasons


# ─────────────────────────────────────────────────────────────────────────────
#  Visualisation helpers
# ─────────────────────────────────────────────────────────────────────────────

def overlay_roi(img: np.ndarray, rois: list) -> np.ndarray:
    out = img.copy()
    colors = [(0, 255, 0), (0, 128, 255), (255, 0, 255), (255, 255, 0)]
    for i, (rx, ry, rw, rh) in enumerate(rois):
        col = colors[i % len(colors)]
        cv2.rectangle(out, (rx, ry), (rx + rw, ry + rh), col, 2)
        cv2.putText(out, f"ROI {i+1}", (rx + 4, ry + 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 1, cv2.LINE_AA)
    return out


def apply_mog2_debug(img: np.ndarray, subtractor) -> np.ndarray:
    """Return a visualisation of the MOG2 mask overlaid on the frame."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    eq = clahe.apply(gray)
    fg = subtractor.apply(eq)
    _, fg = cv2.threshold(fg, 254, 255, cv2.THRESH_BINARY)
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, k_open)
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, k_close)
    # Colour: green overlay on original
    vis = img.copy()
    vis[fg > 0] = [0, 200, 0]
    alpha = 0.45
    result = cv2.addWeighted(img, 1 - alpha, vis, alpha, 0)
    return result


def save_sample_frames(seq_name, img_dir, rois, out_dir, n_frames=SAMPLE_FRAMES):
    """Sample n_frames evenly from the sequence, draw ROI boxes and MOG2 mask."""
    files = sorted(f for f in os.listdir(img_dir) if f.endswith('.jpg'))
    if not files:
        return []
    indices = np.linspace(0, len(files) - 1, n_frames, dtype=int)
    subtractor = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=80, detectShadows=True)
    saved = []

    # Warm up the background model with first 30 frames (don't save them)
    warm = min(30, len(files))
    for i in range(warm):
        f = cv2.imread(os.path.join(img_dir, files[i]))
        if f is not None:
            g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
            clahe = cv2.createCLAHE(2.0, (8, 8))
            subtractor.apply(clahe.apply(g))

    for idx in indices:
        fpath = os.path.join(img_dir, files[idx])
        img = cv2.imread(fpath)
        if img is None:
            continue

        # Top half: original + ROI boxes
        top = overlay_roi(img, rois)
        # Bottom half: MOG2 foreground mask overlay
        bot = apply_mog2_debug(img, subtractor)
        bot = overlay_roi(bot, rois)

        # Stack vertically and label
        combined = np.vstack([top, bot])
        label = f"{seq_name}  frame {files[idx]}   top=original+ROI  bottom=MOG2 mask"
        cv2.putText(combined, label, (8, 20), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (255, 255, 0), 1, cv2.LINE_AA)

        out_path = os.path.join(out_dir, f"{seq_name}_frame{idx:04d}.jpg")
        cv2.imwrite(out_path, combined, [cv2.IMWRITE_JPEG_QUALITY, 88])
        saved.append(out_path)

    return saved


# ─────────────────────────────────────────────────────────────────────────────
#  Main
# ─────────────────────────────────────────────────────────────────────────────

def find_best_results_json(results_dir: str) -> str | None:
    """Find evaluation_results.json in the given directory."""
    p = os.path.join(results_dir, "evaluation_results.json")
    if os.path.isfile(p):
        return p
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir",  default=DEFAULT_RESULTS_DIR)
    ap.add_argument("--images-root",  default=DEFAULT_IMAGES_ROOT)
    ap.add_argument("--threshold",    type=float, default=DEFAULT_THRESHOLD)
    ap.add_argument("--out-dir",      default=DEFAULT_OUT_DIR)
    args = ap.parse_args()

    # ── Load ROI annotations ──────────────────────────────────────────────────
    roi_annots = {}
    if os.path.isfile(ROI_ANNOT_FILE):
        with open(ROI_ANNOT_FILE, 'r') as f:
            raw = json.load(f)
        roi_annots = {k: [tuple(r) for r in v] for k, v in raw.items()}

    # ── Load per-sequence results ─────────────────────────────────────────────
    # Try evaluation_results.json first (has per-sequence breakdown)
    results_json = find_best_results_json(args.results_dir)
    if results_json is None:
        # Try to find the best iter directory automatically
        base = "eval_results_v2"
        if os.path.isdir(base):
            iters = sorted(d for d in os.listdir(base) if d.startswith("iter_"))
            if iters:
                results_json = find_best_results_json(os.path.join(base, iters[-1]))
    if results_json is None:
        print(f"[ERROR] Could not find evaluation_results.json in {args.results_dir}")
        print("  Run the agent first, then re-run this script.")
        sys.exit(1)

    print(f"[ANALYZE] Loading results from {results_json}")
    with open(results_json, 'r') as f:
        data = json.load(f)

    # Per-sequence metrics are stored in data['per_sequence'] or similar
    # Depending on what the eval script exports, we support two formats:
    per_seq = data.get('per_sequence') or data.get('sequences') or {}
    if not per_seq:
        print("[WARN] No per-sequence data found in results JSON. "
              "Will generate report from overall metrics only.")

    # ── Identify low-performing sequences ─────────────────────────────────────
    bad_seqs = []
    for seq_name, metrics in per_seq.items():
        f1  = metrics.get('f1', metrics.get('idf1', 1.0))
        p   = metrics.get('precision', 1.0)
        r   = metrics.get('recall', 1.0)
        if f1 < args.threshold or p < args.threshold or r < args.threshold:
            bad_seqs.append({
                'name': seq_name,
                'precision': p,
                'recall': r,
                'f1': f1,
            })

    bad_seqs.sort(key=lambda x: x['f1'])

    if not bad_seqs:
        print(f"[ANALYZE] No sequences found with F1 < {args.threshold:.0%}. "
              "All sequences are performing well!")
        # Still generate report from any sequence if no per-seq data
        # Use a dummy list if the results don't contain per_seq
        bad_seqs = [{'name': 'OVERALL', 'precision': data.get('precision', 0),
                     'recall': data.get('recall', 0), 'f1': data.get('f1', 0)}]

    print(f"[ANALYZE] Found {len(bad_seqs)} sequences with low scores (F1 < {args.threshold:.0%})")

    # ── Create output directory ───────────────────────────────────────────────
    os.makedirs(args.out_dir, exist_ok=True)
    img_out_dir = os.path.join(args.out_dir, "images")
    os.makedirs(img_out_dir, exist_ok=True)

    # ── Process each bad sequence ─────────────────────────────────────────────
    report_lines = [
        "# Failure Analysis Report",
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        f"Results from: `{results_json}`",
        f"F1 threshold: {args.threshold:.0%}",
        "",
        f"## Summary: {len(bad_seqs)} Low-Performing Sequences",
        "",
        "| Sequence | Precision | Recall | F1 | Primary Diagnosis |",
        "|---|---|---|---|---|",
    ]

    seq_reports = []

    for entry in bad_seqs:
        seq = entry['name']
        prec = entry['precision']
        rec  = entry['recall']
        f1   = entry['f1']

        img_dir = os.path.join(args.images_root, seq)
        rois = roi_annots.get(seq, [])

        # Sample image files
        img_files = []
        if os.path.isdir(img_dir):
            img_files = sorted(
                os.path.join(img_dir, f)
                for f in os.listdir(img_dir)
                if f.endswith('.jpg')
            )

        # Run heuristic analysis
        sample_for_heuristics = img_files[::max(1, len(img_files) // 30)][:30]
        agg = analyse_frame_set(sample_for_heuristics, rois)
        reasons = diagnose(agg, prec, rec)
        primary = reasons[0][:60].rstrip()

        report_lines.append(
            f"| **{seq}** | {prec:.1%} | {rec:.1%} | {f1:.1%} | {primary[:50]}... |"
        )

        # Save annotated sample frames
        saved_imgs = []
        seq_img_dir = os.path.join(img_out_dir, seq)
        os.makedirs(seq_img_dir, exist_ok=True)
        if img_files:
            saved_imgs = save_sample_frames(seq, img_dir, rois, seq_img_dir)

        # Build per-sequence section
        rel_imgs = [os.path.relpath(p, args.out_dir).replace("\\", "/") for p in saved_imgs]
        seq_section = [
            f"\n---\n## {seq}",
            f"**Precision:** {prec:.1%} &nbsp; **Recall:** {rec:.1%} &nbsp; **F1:** {f1:.1%}",
            "",
            "### Image Statistics (sampled frames)",
            f"| Metric | Value |",
            f"|---|---|",
            f"| Brightness (0-255) | {agg['brightness']:.1f} |",
            f"| Contrast (std dev) | {agg['contrast']:.1f} |",
            f"| Fog Index (0=clear, 1=foggy) | {agg['fog']:.2f} |",
            f"| Blur Score (Laplacian var, higher=sharper) | {agg['blur']:.1f} |",
            f"| Rain/Noise Score (Sobel-Y mean) | {agg['rain']:.1f} |",
            f"| Night Score (0=day, 1=dark) | {agg['night']:.2f} |",
            f"| Traffic Density in ROI | {agg['density']:.2f} |",
            "",
            "### Diagnosed Failure Reasons",
        ]
        for r in reasons:
            seq_section.append(f"- {r}")

        if rel_imgs:
            seq_section += ["", "### Sample Frames (top=original+ROI, bottom=MOG2 mask)"]
            for rp in rel_imgs:
                seq_section.append(f"![{seq}]({rp})")

        seq_reports.append("\n".join(seq_section))

    # ── Write report ──────────────────────────────────────────────────────────
    report_lines += seq_reports

    report_path = os.path.join(args.out_dir, "FAILURE_ANALYSIS.md")
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("\n".join(report_lines))

    print(f"\n[ANALYZE] Report written to: {report_path}")
    print(f"[ANALYZE] Annotated images in: {img_out_dir}")
    print(f"\n{'=' * 60}")
    print(f"  LOW-PERFORMING SEQUENCES (F1 < {args.threshold:.0%})")
    print(f"{'=' * 60}")
    for entry in bad_seqs[:15]:
        print(f"  {entry['name']:15s}  P={entry['precision']:.1%}  R={entry['recall']:.1%}  F1={entry['f1']:.1%}")
    if len(bad_seqs) > 15:
        print(f"  ... and {len(bad_seqs) - 15} more — see the report.")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
