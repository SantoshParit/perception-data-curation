# Notes: Perception Frame Deduplication (`src/deduplicate.py`)

## 1. What Is Deduplication in Perception Data Curation?
Deduplication is the process of identifying and down-weighting or filtering out **near-identical or minimally changed sensor frames** from a driving or robotics log so the resulting training or evaluation set captures distinct scenes, viewpoints, and object states rather than repetitive snapshots.

In camera, LiDAR, and GPS/IMU perception logs, consecutive frames recorded at ~10 Hz or higher often show almost the same road geometry, parked cars, and static background—especially when the vehicle moves slowly, creeps in traffic, or pauses.

---

## 2. Why Do We Need Deduplication?
* **Prevents training overfitting on static scenes:** If a vehicle sits at a red light or crawls slowly for hundreds of frames, over-represented static scenes bias model weights toward repetitive backgrounds and stationary obstacles.
* **Reduces compute and storage waste:** Training vision and 3D LiDAR models (e.g., object detectors, occupancy networks, BEV perception) on redundant frames wastes GPU hours, dataloader I/O, and storage without adding proportional learning signal.
* **Makes train/val/test splits more honest:** Without deduplication across nearby frames or trajectories, near-duplicate frames can leak across splits and artificially inflate validation metrics.
* **Improves annotation and active-learning ROI:** Selecting diverse, non-redundant frames ensures human labelers or auto-labeling pipelines spend budget on informative frames rather than labeling nearly identical scans ten times in a row.

---

## 3. What Is It Called in Industry?
Depending on the AV/robotics stack and data platform, teams use several overlapping terms:

* **Near-duplicate filtering / perceptual deduplication:** Removing frames with high visual or geometric similarity (often using perceptual hashes like `pHash`/`dHash`, embeddings, or spatial distance).
* **Keyframe extraction / keyframe sampling:** Selecting representative frames spaced by distance traveled, yaw/heading change, time delta, or scene change.
* **Spatial-temporal sampling / motion-based subsampling:** Filtering or weighting frames based on ego-vehicle displacement (`meters`) or rotation (`degrees/radians`) from previous keyframes.
* **Diversity sampling / coreset selection / active learning selection:** Choosing a subset of high-value, diverse frames (often using embedding clustering or uncertainty/novelty scores) to maximize coverage per sample.

---

## 4. How We Did It in `src/deduplicate.py`
Our script (`src/deduplicate.py`) reads `manifest_scored.parquet` and applies a lightweight, deterministic **spatio-visual near-duplicate check** on quality-passed candidate frames (`is_curated_candidate`), writing `manifest_curated.parquet` and `dedup_report.json`:

1. **Ego-Motion Distance (`haversine_meters`):**
   * Computes great-circle distance in meters between consecutive frames using WGS84 `lat` and `lon` coordinates from `oxts`.
   * Checks whether the vehicle moved at least `min_displacement_m` (default: `1.0 m`).
2. **Visual Perceptual Similarity (`compute_dhash` + `hamming_distance_64`):**
   * Resizes the grayscale camera image to `9 x 8` and compares adjacent horizontal pixels (`8 x 8 = 64` bits) to form a 64-bit difference hash (`dHash`).
   * Computes the bitwise Hamming distance (`dhash_hamming_from_prev`) to the previous frame (`max_hamming_dist`, default: `6`).
3. **Duplicate Flagging & Auditable Output (`is_near_duplicate`, `is_final_curated`):**
   * Flags a candidate frame as a near-duplicate when **both** ego-motion is small (`displacement_from_prev_m < min_displacement_m`) **and** visual change is small (`dhash_hamming_from_prev <= max_hamming_dist`).
   * Keeps all rows in `manifest_curated.parquet` with explicit diagnostic columns (`displacement_from_prev_m`, `dhash_hamming_from_prev`, `is_near_duplicate`, `is_final_curated`) rather than silently deleting rows.

---

## 5. Results on KITTI Drive `2011_09_26_drive_0001_extract`
* **Total raw frames:** `114`
* **Curated candidates before deduplication:** `108`
* **Near-duplicates flagged:** `92` (with `min_displacement_m = 1.0 m`, `max_hamming_dist = 6`)
* **Final curated frames:** `16`
* **Displacement stats:** Median frame-to-frame motion was `~0.13 m` (`0.1304 m` median, `0.1291 m` mean), showing heavy frame-to-frame overlap across the sequence.

---

## 6. Key Interview & Engineering Takeaways
* **Why combine GPS displacement AND image `dHash`?** A stationary vehicle can still have dynamic scene changes (e.g., a cyclist or truck crossing in front of the camera), while a fast-moving vehicle can occasionally have similar background structure. Combining motion distance with visual hash delta avoids dropping dynamic events while pruning static redundancy.
* **Why keep rejected/duplicate flags in Parquet?** Storing boolean flags instead of discarding rows makes curation reproducible, threshold-tunable, and auditable from raw log to final training subset.