# Perception Data Curation Pipeline

[![CI](https://github.com/<OWNER>/perception-data-curation/actions/workflows/ci.yml/badge.svg)](https://github.com/SantoshParit/perception-data-curation/actions/workflows/ci.yml)

An end-to-end data curation and quality-gating pipeline for multi-sensor autonomous driving and robotics perception data (cameras, LiDAR scans, and GPS/IMU telemetry), built in Python and backed by Apache Parquet manifests.

## Why This Project Exists

Raw sensor logs from autonomous vehicles and mobile robots contain missing files, cross-sensor timestamp drift, stationary or low-motion redundancy, and degraded frames that waste training compute and distort model evaluation. This project implements a deterministic, auditable curation funnel that turns raw perception logs into clean, split-assigned manifests without mutating raw sensor files.

## Pipeline Architecture

1. **Ingestion (`src/ingest.py`):** Indexes raw KITTI sensor streams (`image_00`–`image_03`, `velodyne_points` in `.txt` or `.bin`, and `oxts` GPS/IMU telemetry) and camera–LiDAR timestamp deltas into `manifest_raw.parquet`.
2. **Validation (`src/validator.py`):** Verifies sensor file existence, camera–LiDAR synchronization drift (`<= 20.0 ms` default), frozen GPS coordinates, and forward speed anomalies (`<= 45.0 m/s` default), outputting `manifest_validated.parquet` and `validation_report.json`.
3. **Quality Scoring (`src/quality_scoring.py`):** Computes grayscale Laplacian variance (blur proxy), mean luminance and clipped-pixel ratios (exposure proxy), and LiDAR point counts per scan, outputting `manifest_scored.parquet` and `quality_report.json`.
4. **Deduplication (`src/deduplicate.py`):** Flags near-duplicate frames using Haversine ego-motion displacement (`< 1.0 m` default) paired with 64-bit difference hash (`dHash`) Hamming distance (`<= 6` default), outputting `manifest_curated.parquet` and `dedup_report.json`.
5. **Audit & Split Export (`src/audit_and_export.py`):** Produces a quantified Before-vs.-After curation summary (`curation_audit.json`), assigns sequential `train` / `val` / `test` splits to reduce adjacent-frame leakage, and exports `manifest_final.parquet` and `curated_train_val_test.parquet`.

## Curation Funnel & Results (`2011_09_26_drive_0001_extract`)

| Stage | Frames Remaining | Frames Removed | Key Finding |
| :--- | :---: | :---: | :--- |
| **Raw Ingest** | `114` | — | Indexed KITTI camera, LiDAR, and `oxts` records |
| **Validation** | `108` | `6` | Filtered missing files, sync drift, GPS freezes, or speed anomalies |
| **Quality Scoring** | `108` | `0` additional | Median blur Laplacian var: `608.00`; median LiDAR points: `122,263` (`3` sparse scans were already among invalid rows) |
| **Deduplication** | `16` | `92` | Median step displacement was `~0.13 m` (`1.0 m` min motion + `dHash` Hamming `<= 6`) |
| **Final Curated Split** | `16` (`14.04%` retained) | `98` total (`85.96%` pruned) | `11` train (`70%`), `2` val (`15%`), `3` test (`15%`) |

![Perception Data Curation Before vs. After](docs/assets/curation_before_vs_after.png)

### Before vs. After Metric Highlights

- **LiDAR point count (median):** `122,263.0` (raw) -> `122,602.0` (curated)
- **Camera sharpness / blur score (median Laplacian variance):** `608.00` (raw) -> `640.95` (curated)

## Repository Structure

```text
perception-data-curation/
├── src/
│   ├── ingest.py
│   ├── validator.py
│   ├── quality_scoring.py
│   ├── deduplicate.py
│   └── audit_and_export.py
├── tests/
│   ├── test_validator.py
│   └── test_curation_stages.py
├── pytest.ini
├── .gitignore
└── README.md
```

## Quickstart & Testing

Tested on **Python 3.9.25** using `numpy`, `pandas`, `pyarrow`, `Pillow`, and `pytest`.

### Run Unit Tests

```bash
pytest -v
```

### Run Curation Stages

```bash
python src/validator.py \
  --input /work/dlclarge2/parits-master_thesis/perception_artifacts/manifest_raw.parquet \
  --output-manifest artifacts/manifest_validated.parquet \
  --output-report artifacts/validation_report.json \
  --max-sync-ms 20.0

python src/quality_scoring.py \
  --input artifacts/manifest_validated.parquet \
  --output-manifest artifacts/manifest_scored.parquet \
  --output-report artifacts/quality_report.json

python src/deduplicate.py \
  --input artifacts/manifest_scored.parquet \
  --output-manifest artifacts/manifest_curated.parquet \
  --output-report artifacts/dedup_report.json

python src/audit_and_export.py \
  --input artifacts/manifest_curated.parquet \
  --output-full artifacts/manifest_final.parquet \
  --output-curated artifacts/curated_train_val_test.parquet \
  --output-audit artifacts/curation_audit.json
```

## Design Decisions & Next Steps

- **Non-destructive boolean flags in Parquet:** Rows are retained with explicit flag columns (`is_valid`, `low_blur_quality`, `low_lidar_density`, `is_near_duplicate`, `is_final_curated`) so thresholds can be audited or re-tuned without re-parsing raw sensor files.
- **Planned extensions:** Multi-drive batch curation across additional KITTI sequences, keyframe-to-keyframe displacement reporting in `audit_and_export.py`, and GitHub Actions CI for automated `pytest` checks.