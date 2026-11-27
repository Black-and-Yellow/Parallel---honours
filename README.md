# Classical computer vision for road traffic analysis

Standalone implementation by Muthuraja S. This project analyses fixed-camera traffic with scene-adaptive contrast, foreground extraction, grid localisation and centroid tracking. The standalone detector uses OpenCV and NumPy on a CPU and needs no detector weights.

This branch starts from the original standalone honours commit `eefd53c`. That commit contains the detector, evaluator, modular pipeline, tools and research assets. The submission commit adds documentation and example configuration. The team application, which also uses STRIDE-R and other team components, is on [main](https://github.com/Black-and-Yellow/Parallel---honours/tree/main).

## Install and run

Use Python 3.10 or 3.11. From the repository root on Windows:

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python detect.py --source "C:\data\traffic.mp4" --record traffic-output.mp4 --no-display
```

On Linux or macOS, replace `.venv\Scripts\python` with `.venv/bin/python`. Pass a folder of numbered images to analyse a sequence, or pass `0` for a local webcam. Remove `--no-display` to see the live overlay. Press `q` to exit.

The detector loads settings from `data/config.json`. Supply `--roi-file` with a JSON mapping source names (video filename including its extension, or image-sequence folder name) to arrays of `[x, y, width, height]` rectangles. The included ROI file contains camera-specific UA-DETRAC regions. Use `python tools/roi_annotator.py` to open the annotation utility. Calibrate pixels per metre and set the input frame rate appropriately before using speed estimates.

## Evaluate on UA-DETRAC

Obtain the images and XML annotations separately. Copy `data/eval.example.json` to `data/eval.local.json` and set the dataset paths. A short run that checks the setup:

```powershell
.venv\Scripts\python evaluate.py --config data/eval.local.json --sequences MVI_20011 --output-dir eval_results --no-plots
```

Use an available sequence name. The example caps each sequence at 200 frames. Set `max_eval_frames` to `0` for complete sequences. Add `--ablation` to run the evaluator's ablation workflow. This example configuration demonstrates the packaged evaluator. The camera-ready results describe a historical experiment under its reported conditions. This package does not contain the full dataset and exact archived run configuration.

## Code map

| Path | Purpose |
| --- | --- |
| `detect.py` | Run the standalone detector and write an annotated video |
| `evaluate.py` | Read benchmark annotations, match detections and export evaluation results |
| `core/` | Scene classification, foreground processing, grid detection and centroid tracking |
| `data/` | Default parameters, ROI annotations and example evaluator paths |
| `tools/` | ROI annotation, visualisation and diagnostic utilities |
| `research/` | Development notes, parameter tuning records and research figures |

The camera-ready ICNGIS 2026 paper (ID 419) reports an F1 score of 71.03%, precision of 73.45%, recall of 68.77% and CPU throughput of 45.7 FPS on the reported 60-sequence evaluation. The packaged demo has its own defaults. Static traffic, dense overlap and uncalibrated speed estimates remain limitations.
