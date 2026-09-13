# Methodology

This document details the mathematical and algorithmic foundation of the Classical Computer Vision Pipeline for Traffic Analysis.

## 1. Scene-Adaptive Preprocessing

Each input frame is classified by estimated brightness and fog density before contrast enhancement is applied. 

**Lighting Classification:**
Based on the mean grayscale intensity $\mu$:
- Night: $\mu < 50$
- Dusk: $50 \leq \mu < 90$
- Day: $\mu \geq 90$

**Contrast Enhancement (CLAHE):**
Contrast Limited Adaptive Histogram Equalization is applied with varying clip limits depending on the lighting classification.

**Dehazing:**
A fog index is derived from the dark-channel intensity:
$f_{\text{fog}} = 1 - \frac{\mu(J^{\text{dark}})}{255}$
Frames with a high fog index receive more conservative binary thresholds and stronger morphological closing.

## 2. Adaptive MOG2 Background Subtraction

Background subtraction uses OpenCV's MOG2 estimator, heavily customized for traffic scenes.

**Dynamic Learning Rate:**
The learning rate $\lambda_t$ is modulated per frame according to the foreground pixel ratio $r_{t-1}$ of the preceding frame:
- $\lambda_{\text{fg}} = 0.002$ if $r_{t-1} \geq 0.04$ (slow adaptation during traffic)
- $\lambda_{\text{bg}} = 0.010$ if $r_{t-1} < 0.04$ (fast adaptation when empty)

This dual-rate approach ensures vehicles are not absorbed into the background when stopped, while lighting drift is tracked rapidly during empty periods.

## 3. Local Variance Gate

Inspired by SuBSENSE, a Local Variance Gate suppresses false positives in photometrically stable background regions (like lane markings or static road features).

For each pixel location, the local variance $\sigma^2$ is estimated via a $9 \times 9$ box filter. Foreground pixels in regions where $\sigma^2 < 4.0$ are suppressed, effectively ignoring noise that is not structurally a moving object.

## 4. Diff-Fallback Mechanism

When MOG2 foreground activation falls below a minimum threshold ($< 8\%$), a fallback frame differencing mechanism activates. This OR-merges its output with the MOG2 mask to recover recall in low-contrast scenes (e.g., dark vehicles on a dark road).

## 5. Grid Occupancy & Centroid Extraction

The Region of Interest (ROI) is partitioned into an $8 \times 8$ grid. 
Vectorized pixel counting determines the binary occupancy of each cell.

**Foreground Center-of-Mass:**
Instead of using the geometric center of a grid cell, the centroid is calculated as the foreground-weighted center-of-mass over all activated pixels in a cluster. This yields sub-cell localization precision.

## 6. Perspective-Aware Centroid NMS

Because a single vehicle can span multiple grid cells, it may generate duplicate centroids. Centroid Non-Maximum Suppression (NMS) merges these detections.

**Perspective Scaling:**
A fixed merge distance fails due to projective geometry (objects appear smaller further away). The NMS distance $\tau_{\text{nms}}$ is scaled linearly based on the vertical position $\hat{y}$ within the ROI:
$\tau_{\text{nms}}(\hat{y}) = \tau_{\min} + (\tau_{\max} - \tau_{\min}) \cdot \frac{\hat{y} - y_{\text{ROI}}}{H_{\text{ROI}}}$

This enforces a strict one-detection-per-vehicle constraint while respecting the camera's perspective.
