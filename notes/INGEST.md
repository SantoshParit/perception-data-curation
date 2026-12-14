# Perception Data Curation — Engineering Reference Notes

## 1. Core Concepts: Perception Data Curation
In autonomous vehicles (AV) and robotics, perception models (2D/3D object detection, segmentation, depth estimation, tracking) depend on multi-sensor data collected in the real world. Raw logs are noisy and incomplete, so data curation builds a repeatable pipeline that turns raw recordings into trustworthy training and evaluation sets:

- **Sensor Synchronization & Clock Drift:** Cameras, LiDARs, radars, and GPS/IMU units often record at different frequencies (for example, 10 Hz vs. 20 Hz vs. 100 Hz) or experience clock offset/jitter. Aligning timestamps onto a common reference timeline and flagging frames above a threshold (such as > 20 ms offset) prevents mismatched sensor pairs during training or projection.
- **Calibration & Coordinate Alignment:** Sensors live in different coordinate frames (camera frame, Velodyne LiDAR frame, IMU/GPS frame). Extrinsic and intrinsic calibration matrices define how points and rays transform between frames; bad or mismatched calibration causes 2D/3D projection errors.
- **Telemetry Sanity & Ego-Motion Checks:** GPS and IMU signals describe vehicle position, orientation, and velocity. Validation catches sensor dropouts, frozen coordinates, impossible acceleration/speed jumps, or implausible headings.
- **Quality Scoring & Edge-Case Slicing:** Automated metrics—such as image blur, under/over-exposure, weather/occlusion indicators, or LiDAR point-cloud sparsity—help teams filter corrupted samples and slice evaluation metrics by difficult conditions.
- **Deduplication & Leak-Free Splits:** Driving logs contain long stretches of repetitive or stationary scenes. Deduplicating near-identical frames reduces compute and labeling waste, while splitting train/val/test sets by drive or geographic location (rather than random frames) prevents data leakage across adjacent frames.

---

## 2. Industry Terminology (AV, Robotics & Data-Centric AI)
When speaking with recruiters, perception engineers, or ML leads, these terms map directly to this work:

- **Perception Data Engineering / Data Curation:** Building pipelines that ingest, validate, filter, slice, and version sensor data for ML training and evaluation.
- **Data-Centric AI:** Systematically improving model accuracy and robustness through higher-quality data, targeted edge-case sampling, and error analysis rather than changing model architectures alone.
- **Dataset Manifest:** A structured index table (often stored as Parquet) that records sample IDs, timestamps, sensor file paths, telemetry fields, quality flags, and split assignments without duplicating large raw media files.
- **Slice-Based Evaluation / Error Analysis:** Measuring model performance on specific subsets (such as high-speed segments, tight turns, or poor lighting) instead of relying on a single overall average metric.
- **Data Leakage:** Information from the validation or test set unintentionally appearing in the training set—such as consecutive frames from the same drive or street corner—leading to overly optimistic validation scores.
- **Dataset Versioning & Data Cards:** Tracking which exact data snapshot and filter thresholds produced a model, documented with a summary report/card for reproducibility and auditing.

---

## 3. Apache Parquet: Why and How to Use It
**Apache Parquet** is an open-source **columnar storage format** standard across data engineering and ML pipelines:

- **Columnar vs. Row-Based Storage:** Row-based formats (like CSV) store full records sequentially, so reading one column across many rows requires scanning unrelated fields. Parquet stores each column together, making filtering and aggregations on specific columns (such as `cam_lidar_diff_ms > 20.0`) much faster.
- **Schema & Data Type Preservation:** Parquet stores explicit column types (`float64`, `int64`, `bool`, `string`, `null`) rather than guessing types on every read, reducing parsing bugs.
- **Compression & Speed:** Columnar encoding and compression shrink manifest sizes on disk, and libraries such as `pandas`, `pyarrow`, and `duckdb` read/write Parquet rapidly.
- **Practical Storage Pattern:** Keep large raw sensor files (`.png`, `.txt`, `.bin`, `.pcd`, `.bag`, `.mcap`) in dataset/scratch storage, and store lightweight metadata, timestamps, paths, and validation flags in `.parquet` manifests.

---

## 4. KITTI Raw Sensor Formats (Reference)
In KITTI raw drives (such as `2011_09_26/2011_09_26_drive_0001_extract`), data is organized by sensor and timestamp file:

- **`image_00` – `image_03` (Cameras):** Camera image sequences (`.png`) paired with `timestamps.txt` listing each frame's timestamp (`YYYY-MM-DD HH:MM:SS.nnnnnnnnn`).
- **`velodyne_points` (3D LiDAR):** Per-scan point-cloud files (`timestamps.txt` plus scan files in `data/`, which may appear as `.txt` in `extract` archives or `.bin` in `sync` archives).
- **`oxts` (GPS / IMU Telemetry):** Per-frame text files in `oxts/data/` alongside `oxts/timestamps.txt`. Each line contains space-separated navigation/IMU values, including:
  - Column `0`: Latitude (degrees)
  - Column `1`: Longitude (degrees)
  - Column `2`: Altitude (meters)
  - Columns `3–5`: Roll, pitch, yaw (radians)
  - Column `8`: Forward velocity `vf` (m/s)
- **Calibration Files (Date-Level):** Files such as `calib_cam_to_cam.txt`, `calib_velo_to_cam.txt`, and `calib_imu_to_velo.txt` inside the date directory (for example, `2011_09_26/`) define coordinate transforms between IMU, LiDAR, and cameras.

---

## 5. Pipeline Progression in This Repo
1. **Ingest (`src/ingest.py`):** Parse timestamps and sensor file paths into `manifest_raw.parquet` (with `--synthetic` test support).
2. **Validate (`src/validators.py`):** Flag missing sensor files, camera-LiDAR timestamp drift, frozen GPS coordinates, and speed anomalies (`manifest_validated.parquet` + JSON report).
3. **Quality & Deduplication (`src/quality_scoring.py`):** Score image quality/LiDAR density and remove near-duplicate frames.
4. **Split & Package (`src/splitter.py` / `src/export.py`):** Produce leak-free train/val/test splits, quality reports, and visual inspection summaries.