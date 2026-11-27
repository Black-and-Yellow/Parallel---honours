"""
ROI Annotation Tool for UA-DETRAC Sequences.

Usage:
    python roi_annotator.py

Controls:
    Mouse drag   — Draw ROI rectangle
    n            — Next sequence (saves automatically if ROIs exist)
    r            — Reset all ROIs for current sequence
    d            — Delete last ROI
    c            — Copy ROIs from the previous sequence
    i            — Import ROIs from a specific sequence (prompts in console)
    s            — Save ROIs to roi_annotations.json
    q            — Quit

Output:
    roi_annotations.json  →  {"sequence_name": [[x, y, w, h], ...], ...}
"""

import cv2
import json
import os
from pathlib import Path

# ── Configuration ──────────────────────────────────────────────────────────────
IMAGES_ROOT = r"D:\Honors\IIT-Hyd-Intern\DETRAC-Images\DETRAC-Images"
OUTPUT_FILE = "roi_annotations.json"
WINDOW_NAME = "ROI Annotator  |  drag=draw  right-click=cancel-drag  n=next  r=reset  d=del-last  c=copy-prev  i=import  s=save  q=quit"

# Drawing colours
COLOR_ROI      = (0, 255, 0)    # Green — confirmed ROIs
COLOR_DRAWING  = (0, 200, 255)  # Amber — rectangle being drawn
COLOR_LABEL    = (255, 255, 255)

# ── State shared with the mouse callback ───────────────────────────────────────
_state = {
    "drawing":    False,
    "x0": 0, "y0": 0,
    "x1": 0, "y1": 0,
    "rois":       [],    # list of (x, y, w, h)
    "base_image": None,  # clean copy for redraw
}


def _mouse_cb(event, x, y, flags, param):
    """Mouse callback: records drag rectangle."""
    s = _state

    if event == cv2.EVENT_LBUTTONDOWN:
        s["drawing"] = True
        s["x0"], s["y0"] = x, y
        s["x1"], s["y1"] = x, y

    elif event == cv2.EVENT_MOUSEMOVE:
        if s["drawing"]:
            s["x1"], s["y1"] = x, y

    elif event == cv2.EVENT_RBUTTONDOWN:
        # Cancel the current drawing drag
        if s["drawing"]:
            s["drawing"] = False

    elif event == cv2.EVENT_LBUTTONUP:
        if not s["drawing"]:
            return  # It was cancelled
        s["drawing"] = False
        x0, y0 = s["x0"], s["y0"]
        x1, y1 = x, y
        # Normalise direction
        rx, ry = min(x0, x1), min(y0, y1)
        rw, rh = abs(x1 - x0), abs(y1 - y0)
        if rw > 5 and rh > 5:
            s["rois"].append((rx, ry, rw, rh))


def _redraw(display):
    """Render all confirmed ROIs + current drawing rectangle onto display."""
    s = _state
    img = s["base_image"].copy()

    for i, (rx, ry, rw, rh) in enumerate(s["rois"]):
        cv2.rectangle(img, (rx, ry), (rx + rw, ry + rh), COLOR_ROI, 2)
        cv2.putText(img, f"ROI {i + 1}", (rx + 3, ry - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR_LABEL, 1)

    if s["drawing"]:
        x0, y0 = s["x0"], s["y0"]
        x1, y1 = s["x1"], s["y1"]
        cv2.rectangle(img, (x0, y0), (x1, y1), COLOR_DRAWING, 2)

    # Status bar at bottom
    n_roi = len(s["rois"])
    cv2.putText(img, f"ROIs: {n_roi}  |  drag=add, right-click=cancel drag, d=del, r=reset, c=copy prev, i=import",
                (10, img.shape[0] - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

    cv2.imshow(WINDOW_NAME, img)
    return img


def _load_first_image(seq_dir: str):
    """Return the first image in a sequence folder (sorted by name)."""
    exts = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}
    files = sorted(
        f for f in os.listdir(seq_dir)
        if Path(f).suffix.lower() in exts
    )
    if not files:
        return None
    path = os.path.join(seq_dir, files[0])
    img = cv2.imread(path)
    return img


def _load_existing(output_file: str) -> dict:
    """Load existing annotations (so we don't overwrite previous work)."""
    if os.path.isfile(output_file):
        with open(output_file, "r") as f:
            return json.load(f)
    return {}


def _save(annotations: dict, output_file: str):
    """Write annotations to JSON."""
    with open(output_file, "w") as f:
        json.dump(annotations, f, indent=2)
    print(f"[SAVED] {len(annotations)} sequences → {output_file}")


def run():
    """Main annotation loop."""
    if not os.path.isdir(IMAGES_ROOT):
        print(f"[ERROR] Images root not found: {IMAGES_ROOT}")
        print("Edit IMAGES_ROOT at the top of this file.")
        return

    # Discover sequence folders
    seq_names = sorted(
        d for d in os.listdir(IMAGES_ROOT)
        if os.path.isdir(os.path.join(IMAGES_ROOT, d))
    )
    if not seq_names:
        print("[ERROR] No sequence folders found in:", IMAGES_ROOT)
        return

    print(f"Found {len(seq_names)} sequences.")

    annotations = _load_existing(OUTPUT_FILE)
    print(f"Loaded {len(annotations)} existing annotations from {OUTPUT_FILE}.")

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(WINDOW_NAME, _mouse_cb)

    seq_idx = 0
    prev_seq_idx = -1   # Force first load
    is_first_load = True

    while seq_idx < len(seq_names):
        seq_name = seq_names[seq_idx]
        seq_dir = os.path.join(IMAGES_ROOT, seq_name)

        # Load image only when sequence changes
        if seq_idx != prev_seq_idx:
            img = _load_first_image(seq_dir)
            if img is None:
                print(f"[SKIP] {seq_name}: no images found")
                seq_idx += 1
                continue

            # Restore any previously saved ROIs for this sequence
            _state["rois"] = list(
                map(tuple, annotations.get(seq_name, []))
            )
            _state["base_image"] = img.copy()
            _state["drawing"] = False
            prev_seq_idx = seq_idx

            # Fit window to image only on first load
            if is_first_load:
                h, w = img.shape[:2]
                cv2.resizeWindow(WINDOW_NAME, min(w, 1600), min(h, 900))
                is_first_load = False
            
            print(f"\n[{seq_idx + 1}/{len(seq_names)}] {seq_name}  "
                  f"({w}×{h})  —  {len(_state['rois'])} ROIs loaded")

        _redraw(_state)

        key = cv2.waitKey(50) & 0xFF

        if key == ord('q'):
            print("[QUIT]")
            break

        elif key == ord('n'):
            # Auto-save if ROIs exist before advancing
            if _state["rois"]:
                annotations[seq_name] = [list(r) for r in _state["rois"]]
                _save(annotations, OUTPUT_FILE)
            seq_idx += 1

        elif key == ord('s'):
            annotations[seq_name] = [list(r) for r in _state["rois"]]
            _save(annotations, OUTPUT_FILE)

        elif key == ord('r'):
            _state["rois"] = []
            print(f"  [RESET] All ROIs cleared for {seq_name}")

        elif key == ord('d'):
            if _state["rois"]:
                removed = _state["rois"].pop()
                print(f"  [DELETE] Removed ROI {removed}")
            else:
                print("  [DELETE] No ROIs to remove")

        elif key == ord('c'):
            if seq_idx > 0:
                prev_name = seq_names[seq_idx - 1]
                if prev_name in annotations:
                    _state["rois"] = [tuple(r) for r in annotations[prev_name]]
                    print(f"  [COPY] Copied ROIs from {prev_name}")
                else:
                    print(f"  [COPY] No saved ROIs found for {prev_name}")
            else:
                print("  [COPY] No previous sequence available")

        elif key == ord('i'):
            import_name = input("  [IMPORT] Enter sequence name to import from (e.g., MVI_20011): ").strip()
            if import_name in annotations:
                _state["rois"] = [tuple(r) for r in annotations[import_name]]
                print(f"  [IMPORT] Successfully imported ROIs from {import_name}")
            else:
                print(f"  [IMPORT] Sequence '{import_name}' not found in annotations")

    # Final save on quit
    if _state["rois"]:
        seq_name = seq_names[seq_idx] if seq_idx < len(seq_names) else None
        if seq_name:
            annotations[seq_name] = [list(r) for r in _state["rois"]]
    _save(annotations, OUTPUT_FILE)

    cv2.destroyAllWindows()
    print(f"\nDone. Annotations saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    run()
