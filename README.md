# Real-Time Classical Computer Vision Traffic Analysis Pipeline

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Throughput](https://img.shields.io/badge/Throughput-~45.7%20FPS%20(CPU)-green.svg)]()
[![Dataset](https://img.shields.io/badge/Evaluated%20on-UA--DETRAC-orange.svg)]()

A high-throughput, **fully classical Computer Vision pipeline** for real-time vehicle detection, tracking, counting, and speed estimation. 

Unlike modern deep learning models (YOLO, Faster-RCNN, SORT) that demand power-hungry GPUs and massive labeled datasets, this pipeline is engineered to operate strictly on **commodity CPUs** in resource-constrained IoT/edge environments (e.g. Raspberry Pi, Jetson Nano, standard surveillance DVRs).

---

## Key Algorithmic Innovations

1. **Scene-Adaptive Preprocessing**: Dynamically classifies environmental lighting (Day, Dusk, Night) and atmospheric haze (Fog via Dark Channel Prior). Automatically modulates CLAHE contrast limits and morphological filters per frame.
2. **Adaptive MOG2 Background Subtraction**: Modulates learning rate dynamically ($\\lambda_{\\text{fg}} = 0.002$, $\\lambda_{\\text{bg}} = 0.010$) based on preceding foreground occupancy, preventing stationary vehicles from absorbing into the background while adapting quickly to lighting drift.
3. **Local Variance Gating (SuBSENSE-inspired)**: Computes local pixel variance via box filtering to suppress false positives in photometrically stable road areas and lane markings.
4. **Grid-Based Detection & Perspective-Aware Centroid NMS**: Quantizes ROIs into dynamic grid cells with sub-cell centroid localization. Merges duplicate detections from adjacent grid activations using perspective-scaled distance suppression.
5. **Real-Time Tracking & Calibrated Speed Estimation**: Euclidean centroid tracker with Exponential Moving Average (EMA) speed smoothing and directional tripwire counting lines.

---

## Repository Structure

```
honors/
├── detect.py                      # [MAIN] Vehicle detection & traffic analysis runner
├── evaluate.py                    # [BENCHMARK] UA-DETRAC dataset quantitative evaluation
├── requirements.txt               # Lightweight dependencies (OpenCV, NumPy, SciPy)
├── .gitignore                     # Git configuration (ignores video outputs, zips, cache)
│
├── core/                          # Modular computer vision core algorithms
│   ├── __init__.py                # Package exports
│   ├── scene_classifier.py        # Day/Dusk/Night & Dark Channel Prior fog detection
│   ├── background_subtractor.py   # Adaptive MOG2 & Local Variance Gate (SuBSENSE)
│   ├── grid_detector.py           # Lattice occupancy & Centroid NMS
│   ├── tracker.py                 # Centroid Tracker, EMA speed estimation & tripwire
│   └── pipeline.py                # End-to-end TrafficPipeline orchestrator
│
├── tools/                         # Operational & diagnostic tools
│   ├── roi_annotator.py           # Interactive GUI to draw custom camera ROIs
│   ├── cctv_simulator.py          # Live CCTV camera stream simulation
│   ├── visualize_metrics.py       # Performance & throughput visualization
│   └── failure_analyzer.py        # Error & failure case diagnosis
│
├── data/                          # Zone coordinates & presets
│   ├── config.json                # Tunable hyperparameters
│   └── roi_annotations.json       # Pre-configured ROIs for UA-DETRAC sequences
│
└── research/                      # Academic thesis, documentation & figures
    ├── METHODOLOGY.md             # Mathematical equations and algorithmic proofs
    ├── BENCHMARK_RESULTS.md       # Quantitative evaluation results
    ├── generate_figures.py        # Vector figure reproduction script
    └── figures/                   # Publication-ready architecture & ablation charts
```

---

## Quick Start

### 1. Installation

Clone the repository and install the minimal dependencies:

```bash
git clone https://github.com/Black-and-Yellow/honors.git
cd honors
pip install -r requirements.txt
```

### 2. Running Detection (`detect.py`)

The primary vehicle detector can be run directly from the root directory:

```bash
# Run on webcam
python detect.py --source 0

# Run on a video file
python detect.py --source /path/to/traffic_video.mp4

# Run on an image sequence (e.g. UA-DETRAC)
python detect.py --source /path/to/DETRAC-Images/MVI_39761

# Save annotated video in headless mode (e.g. on a cloud server or edge device)
python detect.py --source traffic.mp4 --record output.mp4 --no-display
```

### 3. Interactive Keyboard Controls

When running with a display window:
- `q` or `ESC`: Quit pipeline
- `SPACE`: Pause / Resume playback
- `s`: Capture instant PNG snapshot
- `r`: Reset vehicle tracking IDs and lane counts

---

## Benchmarks & Performance Snapshot

Evaluated on the **UA-DETRAC** vehicle benchmark dataset:

| Metric | Classical CV Pipeline (This Project) | Notes |
| :--- | :--- | :--- |
| **Throughput** | **~45.7 FPS** | Evaluated on commodity CPU (no GPU needed) |
| **F1 Score** | **71.03%** | Detection & Localization |
| **Precision** | **73.45%** | High precision via SuBSENSE Local Variance Gating |
| **Recall** | **68.77%** | Dynamic MOG2 with difference fallback |
| **Memory Footprint**| **~218 MB** | Lightweight RAM usage |

Detailed mathematical formulations and ablation studies are available in [research/METHODOLOGY.md](research/METHODOLOGY.md) and [research/BENCHMARK_RESULTS.md](research/BENCHMARK_RESULTS.md).

---

## Interactive Tools

- **ROI Annotator**: Define custom Regions of Interest for any camera angle:
  ```bash
  python tools/roi_annotator.py --video traffic.mp4
  ```
- **CCTV Simulator**: Stream videos as a simulated CCTV camera:
  ```bash
  python tools/cctv_simulator.py --source traffic.mp4 --sim-fps 25
  ```
- **Failure Analysis**: Diagnose false positives and precision bottlenecks:
  ```bash
  python tools/failure_analyzer.py
  ```

---

## License

Developed as an Honors Project. Released under the [MIT License](LICENSE).
