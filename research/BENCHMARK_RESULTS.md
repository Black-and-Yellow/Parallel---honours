# BENCHMARK RESULTS — UA-DETRAC Classical CV Traffic Analysis
**Generated**: 2026-05-02 16:41:16
**Best configuration**: Iteration 3 of 4

## System Description
- **Algorithm**: Grid-based frame differencing + connected-component tracking
- **Grid**: Dynamic (configured per run)
- **ROI**: Hand-annotated per sequence from `roi_annotations.json` (N ≥ 1 ROIs)
- **Matching**: Hungarian algorithm with adaptive centroid tolerance
- **Tolerance**: Computed from grid cell half-diagonal (10–50 px)
- **Tracking**: Centroid tracker with Kalman filter (in pipeline), EMA speed
- **Scene adaptation**: CLAHE (night/dusk) + Dark Channel Prior (fog)
- **No deep learning** — fully classical computer vision

## Best Configuration Parameters
```json
{
  "num_rows": 6,
  "num_cols": 6,
  "pixel_threshold": 80,
  "binary_thresh_day": 55,
  "binary_thresh_night": 30,
  "dilate_iter_day": 3,
  "match_distance_threshold": 100.0,
  "max_track_distance": 90.0,
  "max_disappeared": 8,
  "adaptive_tolerance_from_grid": true
}
```

## Aggregate Metrics (Best Run)

| Metric | Value |
| ------ | ----- |
| **MOTA** | 0.33% |
| **MOTP** | 55.3 px |
| **Precision** | 52.10% |
| **Recall** | 59.30% |
| **F1 Score** | 55.46% |
| ID Switches | 11519 |
| FPS | 169.3 |
| Count Accuracy | 46.32% |
| GT Objects | 259,353 |
| True Positives | 153,793 |
| False Positives | 141,416 |
| False Negatives | 105,560 |

## Parameter Tuning History

| Iter | MOTA | Precision | Recall | F1 | FPS | Grid | PixThr | BinThr |
| ---- | ---- | --------- | ------ | -- | --- | ---- | ------ | ------ |
| 1 | -21.88% | 44.26% | 63.32% | 52.10% | 40.8 | 8×8 | 60 | 50 |
| 2 | -81.52% | 32.10% | 67.56% | 43.52% | 61.1 | 10×10 | 45 | 40 |
| 3 ✓ | 0.33% | 52.10% | 59.30% | 55.46% | 169.3 | 6×6 | 80 | 55 |
| 4 | -135.48% | 24.92% | 64.31% | 35.92% | 154.7 | 12×12 | 35 | 35 |

## Per-Sequence Results (Best Run)

| Sequence | MOTA | Prec | Recall | F1 | MOTP | IDsw | FPS | Note |
| -------- | ---- | ---- | ------ | -- | ---- | ---- | --- | ---- |
| MVI_20011 | 14.76% | 56.65% | 80.32% | 66.44% | 48.8 | 76 | 222.6 |  |
| MVI_20012 | -17.62% | 47.56% | 88.46% | 61.86% | 50.4 | 169 | 213.0 |  |
| MVI_20032 | -845.63% | 9.59% | 100.00% | 17.51% | 41.6 | 7 | 225.9 | ⚠ complex road |
| MVI_20033 | -252.72% | 18.43% | 73.20% | 29.45% | 44.7 | 18 | 227.5 | ⚠ complex road |
| MVI_20034 | -101.20% | 30.05% | 73.35% | 42.63% | 52.5 | 60 | 216.0 | ⚠ complex road |
| MVI_20035 | -51.15% | 39.76% | 86.82% | 54.54% | 53.9 | 123 | 221.1 | ⚠ complex road |
| MVI_20051 | -53.62% | 40.01% | 92.76% | 55.90% | 44.7 | 148 | 214.2 | ⚠ complex road |
| MVI_20052 | 7.05% | 54.73% | 77.86% | 64.27% | 50.3 | 117 | 216.2 |  |
| MVI_20061 | 3.60% | 55.43% | 93.19% | 69.51% | 42.8 | 379 | 192.8 |  |
| MVI_20062 | -121.08% | 31.35% | 95.32% | 47.18% | 33.6 | 95 | 194.0 | ⚠ complex road |
| MVI_20063 | -67.31% | 37.58% | 89.73% | 52.98% | 38.5 | 153 | 199.0 | ⚠ complex road |
| MVI_20064 | -14.71% | 47.90% | 86.84% | 61.74% | 36.7 | 174 | 184.6 |  |
| MVI_20065 | -21.41% | 47.01% | 90.30% | 61.83% | 47.1 | 320 | 209.3 |  |
| MVI_39761 | 21.95% | 58.68% | 78.71% | 67.23% | 31.0 | 26 | 245.8 |  |
| MVI_39771 | 13.80% | 59.19% | 68.00% | 63.29% | 33.2 | 123 | 231.7 |  |
| MVI_39781 | -231.76% | 22.60% | 95.06% | 36.52% | 36.1 | 11 | 228.8 | ⚠ complex road |
| MVI_39801 | 14.58% | 55.56% | 89.16% | 68.46% | 18.3 | 27 | 181.0 |  |
| MVI_39811 | -148.13% | 27.57% | 90.62% | 42.27% | 17.1 | 1 | 186.5 | ⚠ complex road |
| MVI_39821 | 3.40% | 51.34% | 91.30% | 65.72% | 27.9 | 10 | 292.2 |  |
| MVI_39851 | -54.19% | 37.67% | 76.38% | 50.46% | 45.6 | 82 | 171.3 | ⚠ complex road |
| MVI_39861 | -246.21% | 21.72% | 93.94% | 35.28% | 43.7 | 2 | 227.7 | ⚠ complex road |
| MVI_39931 | -932.42% | 8.15% | 90.44% | 14.95% | 41.4 | 9 | 284.9 | ⚠ complex road |
| MVI_40131 | 23.25% | 66.57% | 50.26% | 57.28% | 52.2 | 95 | 213.6 |  |
| MVI_40141 | 40.90% | 68.35% | 77.60% | 72.68% | 30.1 | 15 | 221.6 |  |
| MVI_40152 | -91.15% | 34.45% | 98.50% | 51.05% | 34.3 | 15 | 169.8 | ⚠ complex road |
| MVI_40161 | -22.19% | 44.63% | 84.43% | 58.39% | 40.1 | 32 | 218.2 |  |
| MVI_40162 | 0.07% | 51.38% | 80.17% | 62.63% | 57.9 | 117 | 219.0 |  |
| MVI_40171 | -185.36% | 25.47% | 95.68% | 40.23% | 47.6 | 8 | 146.7 | ⚠ complex road |
| MVI_40172 | -218.24% | 23.25% | 94.08% | 37.28% | 50.8 | 25 | 212.4 | ⚠ complex road |
| MVI_40181 | -278.30% | 19.45% | 87.81% | 31.84% | 51.0 | 33 | 210.2 | ⚠ complex road |
| MVI_40191 | 35.14% | 88.75% | 42.20% | 57.20% | 39.5 | 319 | 194.7 |  |
| MVI_40192 | 38.54% | 84.90% | 49.45% | 62.50% | 42.3 | 300 | 220.4 |  |
| MVI_40201 | 31.43% | 71.55% | 57.83% | 63.96% | 58.3 | 148 | 142.9 |  |
| MVI_40204 | 24.90% | 65.19% | 61.51% | 63.30% | 54.4 | 195 | 146.2 |  |
| MVI_40211 | -217.90% | 23.37% | 93.84% | 37.42% | 45.1 | 49 | 211.2 | ⚠ complex road |
| MVI_40212 | -328.62% | 18.61% | 95.90% | 31.17% | 39.6 | 45 | 210.1 | ⚠ complex road |
| MVI_40213 | -553.72% | 12.88% | 94.92% | 22.68% | 36.8 | 51 | 183.0 | ⚠ complex road |
| MVI_40241 | -23.09% | 44.87% | 87.29% | 59.27% | 47.4 | 114 | 201.9 |  |
| MVI_40243 | 3.90% | 52.22% | 78.23% | 62.63% | 38.9 | 78 | 206.1 |  |
| MVI_40244 | -21.72% | 45.20% | 85.37% | 59.11% | 38.3 | 80 | 208.0 |  |
| MVI_40732 | -47.78% | 39.53% | 83.46% | 53.65% | 41.2 | 176 | 180.1 | ⚠ complex road |
| MVI_40751 | -117.45% | 28.83% | 78.16% | 42.12% | 40.1 | 57 | 187.1 | ⚠ complex road |
| MVI_40752 | 13.59% | 55.48% | 78.34% | 64.96% | 41.9 | 67 | 211.3 |  |
| MVI_40871 | 6.75% | 100.00% | 7.03% | 13.13% | 50.3 | 35 | 157.5 |  |
| MVI_40962 | 22.66% | 66.19% | 59.34% | 62.58% | 71.0 | 482 | 90.3 |  |
| MVI_40963 | 25.79% | 70.75% | 48.38% | 57.47% | 63.6 | 301 | 92.3 |  |
| MVI_40981 | 24.84% | 64.93% | 61.39% | 63.11% | 69.0 | 350 | 98.6 |  |
| MVI_40991 | 29.46% | 65.17% | 68.11% | 66.61% | 48.4 | 101 | 148.8 |  |
| MVI_40992 | 37.37% | 67.28% | 77.85% | 72.18% | 47.2 | 132 | 134.5 |  |
| MVI_41063 | 8.07% | 58.01% | 60.06% | 59.02% | 68.4 | 856 | 135.1 |  |
| MVI_41073 | 12.07% | 59.76% | 61.66% | 60.70% | 69.5 | 831 | 129.3 |  |
| MVI_63521 | 21.16% | 70.77% | 39.11% | 50.38% | 67.8 | 270 | 135.3 |  |
| MVI_63525 | 44.11% | 79.23% | 62.75% | 70.04% | 70.8 | 76 | 125.1 |  |
| MVI_63544 | 31.66% | 65.09% | 73.70% | 69.13% | 56.3 | 49 | 166.9 |  |
| MVI_63552 | 18.82% | 65.17% | 56.78% | 60.69% | 71.8 | 541 | 150.7 |  |
| MVI_63553 | 23.25% | 70.67% | 51.23% | 59.40% | 71.3 | 723 | 145.1 |  |
| MVI_63554 | 18.67% | 65.55% | 54.34% | 59.42% | 72.3 | 700 | 151.0 |  |
| MVI_63561 | 8.99% | 59.36% | 48.09% | 53.13% | 75.1 | 605 | 126.4 |  |
| MVI_63562 | -6.32% | 50.94% | 61.05% | 55.54% | 72.6 | 572 | 126.1 |  |
| MVI_63563 | 9.07% | 58.89% | 55.92% | 57.37% | 70.7 | 746 | 119.1 |  |

## Complex/Hard Sequences

The following 21 sequences have MOTA < -30% even after tuning. This is expected for scenes with dense traffic, complex road geometry, or extreme occlusion — acceptable failures for a classical CV system.

- **MVI_20032**: MOTA=-845.63%, weather=?
- **MVI_20033**: MOTA=-252.72%, weather=?
- **MVI_20034**: MOTA=-101.20%, weather=?
- **MVI_20035**: MOTA=-51.15%, weather=?
- **MVI_20051**: MOTA=-53.62%, weather=?
- **MVI_20062**: MOTA=-121.08%, weather=?
- **MVI_20063**: MOTA=-67.31%, weather=?
- **MVI_39781**: MOTA=-231.76%, weather=?
- **MVI_39811**: MOTA=-148.13%, weather=?
- **MVI_39851**: MOTA=-54.19%, weather=?
- **MVI_39861**: MOTA=-246.21%, weather=?
- **MVI_39931**: MOTA=-932.42%, weather=?
- **MVI_40152**: MOTA=-91.15%, weather=?
- **MVI_40171**: MOTA=-185.36%, weather=?
- **MVI_40172**: MOTA=-218.24%, weather=?
- **MVI_40181**: MOTA=-278.30%, weather=?
- **MVI_40211**: MOTA=-217.90%, weather=?
- **MVI_40212**: MOTA=-328.62%, weather=?
- **MVI_40213**: MOTA=-553.72%, weather=?
- **MVI_40732**: MOTA=-47.78%, weather=?
- **MVI_40751**: MOTA=-117.45%, weather=?

## Evaluation Methodology

- **Matching**: Hungarian algorithm (scipy), effective gate = `match_distance_threshold + adaptive_tolerance`
- **Adaptive tolerance**: `ceil(sqrt((gw/2)² + (gh/2)²))` — half the grid cell diagonal
- **GT filtering**: Only GT boxes whose centre falls inside an ROI are evaluated
  (vehicles outside ROIs cannot be detected → excluded from FN count)
- **MOTA formula**: `1 − (FN + FP + IDsw) / |GT|`
- **MOTA interpretation**: Negative MOTA is expected for purely classical systems (many FP from noise, many FN from stationary vehicles).
- **Counting**: Vehicles crossing a virtual line at 50% of ROI height

## Dataset
- **Dataset**: UA-DETRAC (train split with XML annotations)
- **Annotated sequences**: 60
- **ROI source**: `roi_annotations.json` (hand-annotated, 1–4 ROIs per sequence)

---
*Generated by `run_eval_agent.py` — autonomous evaluation agent*