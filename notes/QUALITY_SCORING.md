# Notes: Perception Data Quality Scoring (`src/quality_scoring.py`)

## 1. Why Quality Scoring Matters
Passing the structural and synchronization checks in `validator.py` only proves that sensor files exist, timestamps align, and telemetry is physically plausible. It does **not** guarantee that the sensor measurements are usable for model training.

* **Garbage-in, garbage-out:** Motion-blurred images, blown-out glare, pitch-black frames, or sparse/corrupted LiDAR sweeps teach perception models false visual and geometric features.
* **Silent label misalignment:** Even with human or auto-generated 3D bounding boxes, training on degraded frames increases false positives and degrades confidence calibration.
* **Compute efficiency:** Filtering low-signal frames before multi-GPU training avoids wasting compute on uninformative samples.

---

## 2. How Industry AV & Robotics Teams Use It
In production autonomous vehicle (AV) and robotics data engines, quality scoring sits between **sensor ingestion/validation** and **deduplication/active learning**:

1. **Automated Ingestion Gates:** Fleet vehicles upload terabytes of raw logs daily. Lightweight, deterministic heuristics (blur, exposure, point density, occlusion) run at scale to quarantine degraded frames before expensive human annotation or 3D auto-labeling.
2. **Data Slicing & Model Diagnostics:** Quality metrics are stored as columns in the dataset manifest (Parquet/Iceberg/Delta tables) so ML engineers can slice evaluation metrics (e.g., mAP on low-light vs. sharp frames) and verify model robustness.
3. **Distribution Balancing:** Rather than blindly dropping all low-light frames, production teams tag frames with quality attributes so training sets maintain intentional, known proportions of edge cases (night, rain, motion blur) instead of accidental corruption.

---

## 3. What We Built in `src/quality_scoring.py`

Our script reads `manifest_validated.parquet`, computes deterministic per-frame sensor quality metrics without altering raw sensor files, appends boolean quality flags, and writes `manifest_scored.parquet` + `quality_report.json`.

### A. Camera Image Metrics (`score_camera_image`)
* **Sharpness / Blur (`blur_laplacian_var`):**
  * Computes the variance of the 2D Laplacian (second spatial derivative) on the grayscale image—using OpenCV (`cv2.Laplacian`) when available or a 3x3 NumPy discrete Laplacian fallback via Pillow (`PIL`).
  * Sharp edges produce high second-derivative responses (high variance); motion blur or out-of-focus frames smooth out edges (low variance).
  * **Flag:** `low_blur_quality` triggers if `blur_laplacian_var < 50.0` (or missing).
* **Exposure & Clipping (`mean_luma`, `clipped_pixel_ratio`):**
  * `mean_luma`: Average grayscale intensity (`0–255`), tracking overall brightness/underexposure.
  * `clipped_pixel_ratio`: Fraction of pixels saturated at near-black (`<= 5`) or blown-out white (`>= 250`), catching severe glare or dark tunnels.

### B. LiDAR Scan Density (`count_lidar_points`)
* **Point Count (`lidar_point_count`):**
  * Supports both binary KITTI Velodyne scans (`.bin`, counting `file_bytes // 16` for 4 `float32` values `[x, y, z, reflectance]` per point) and ASCII `.txt` scans (counting non-empty lines).
  * Detects dropped packets, partial 360° sweeps, or sensor blockage.
  * **Flag:** `low_lidar_density` triggers if `lidar_point_count < 10000`.

### C. Candidate Gating (`is_curated_candidate`)
* Combines validation and quality gates:
  ```python
  is_curated_candidate = is_valid & (~low_blur_quality) & (~low_lidar_density)


Preserves rejected rows in the manifest with explicit boolean reasons (low_blur_quality, low_lidar_density) for full auditability rather than silently deleting rows.

4. Results on KITTI Drive 2011_09_26_drive_0001_extract
Total frames: 114

Passed validation (valid_before_quality): 108

Passed quality gates (curated_candidates): 108

Flag breakdown across all 114 frames:

low_blur_quality: 0 (median Laplacian variance: 608.00)

low_lidar_density: 3 (median point count: 122,263 points/scan; all 3 sparse scans were already caught among the 6 invalid frames)

mean_luma median: 95.74 (well-balanced daytime exposure)

5. Key Takeaways for Interviews
Why store scores in Parquet instead of deleting bad files? Keeping all rows with explicit boolean flags enables funnel auditing ("114 raw -> 108 valid -> 108 quality-passed") and lets downstream teams adjust thresholds without re-reading raw images or LiDAR files.

Why start with deterministic metrics before learned models? Laplacian variance, pixel clipping, and LiDAR point counts run in milliseconds per frame on CPU, have zero model bias, and catch obvious hardware/capture failures before running heavier neural quality estimators.