# BTP: Classical and integrated traffic analysis

This branch adds the team traffic analysis application under [`integrated/`](integrated/README.md). The standalone pipeline, semester source and [manuscripts](papers/) are available at the repository root. The [main branch](https://github.com/Black-and-Yellow/Parallel---honours/tree/main) contains Muthuraja S's individual submission.

## Run the integrated application

Use Python 3.10 or 3.11. From the repository root on Windows:

```powershell
cd integrated
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python app.py
```

Open <http://127.0.0.1:5050>. Upload an unannotated traffic video or select a folder of numbered frames. Leave the STRIDE upload blank to infer road regions and directions automatically. To reuse a previous run, upload its `results.json` and optional `lane_labels.png` for the same camera view. The interface shows a preview and provides the annotated video when processing finishes.

On Linux or macOS, use `.venv/bin/python`. The [integrated README](integrated/README.md) includes CLI instructions and input formats. The [integration notes](docs/INTEGRATION.md) record contributor roles and how to interpret the reported results.

## Standalone classical pipeline

Standalone implementation by Muthuraja S. This project analyses fixed-camera traffic with scene-adaptive contrast, foreground extraction, grid localisation and centroid tracking. The standalone detector uses OpenCV and NumPy on a CPU and needs no detector weights.

The standalone code starts from Muthuraja's original honours commit `eefd53c`. The BTP submission adds the research source from the semester and the two manuscripts.

### Install and run

Use Python 3.10 or 3.11. From the repository root on Windows:

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python detect.py --source "C:\data\traffic.mp4" --record traffic-output.mp4 --no-display
```

On Linux or macOS, replace `.venv\Scripts\python` with `.venv/bin/python`. Pass a folder of numbered images to analyse a sequence, or pass `0` for a local webcam. Remove `--no-display` to see the live overlay. Press `q` to exit.

The detector loads settings from `data/config.json`. Supply `--roi-file` with a JSON mapping source names (video filename including its extension, or image-sequence folder name) to arrays of `[x, y, width, height]` rectangles. The included ROI file contains camera-specific UA-DETRAC regions. Use `python tools/roi_annotator.py` to open the annotation utility. Calibrate pixels per metre and set the input frame rate appropriately before using speed estimates.

### Evaluate on UA-DETRAC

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
| `workspace/` | Semester source snapshot, including the original research scripts and utilities |
| `papers/` | Conference paper and journal manuscript PDFs |
| `integrated/` | Team web application and command-line runner |

The camera-ready ICNGIS 2026 paper (ID 419) reports an F1 score of 71.03%, precision of 73.45%, recall of 68.77% and CPU throughput of 45.7 FPS on the reported 60-sequence evaluation. The packaged demo has its own defaults. Static traffic, dense overlap and uncalibrated speed estimates remain limitations.

## Manuscripts

- [ICNGIS 2026 camera-ready paper, Paper 419](papers/ICNGIS_2026_Paper_419.pdf)
- [Journal manuscript on scene-aware traffic density estimation](papers/Journal_Manuscript.pdf)

Use the top-level detector and evaluator for the documented workflow. The research scripts under `workspace/` preserve the semester implementation and may need local dataset paths or camera settings. For the parallel runner, copy `workspace/src/user_input_data.example.json` to `user_input_data.json` in the working directory and set the video path. Raw datasets, runtime media and virtual environments are supplied locally when needed.
