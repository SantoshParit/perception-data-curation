import argparse
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd


def parse_kitti_timestamps(timestamp_file: Path) -> list[float]:
    """Convert KITTI timestamp lines into Unix epoch seconds."""
    epoch_seconds: list[float] = []
    with timestamp_file.open("r", encoding="utf-8") as f:
        for line in f:
            raw = line.strip()
            if not raw:
                continue
            dt_part, *frac_part = raw.split(".")
            dt = datetime.strptime(dt_part, "%Y-%m-%d %H:%M:%S")
            nanos = int((frac_part[0] if frac_part else "0").ljust(9, "0")[:9])
            ts = dt.timestamp() + nanos / 1e9
            epoch_seconds.append(ts)
    return epoch_seconds


def find_lidar_files(lidar_dir: Path) -> list[Path]:
    """Return sorted LiDAR scan files, supporting both .txt and .bin formats."""
    if not lidar_dir.exists():
        return []
    txt_files = sorted(lidar_dir.glob("*.txt"))
    if txt_files:
        return txt_files
    return sorted(lidar_dir.glob("*.bin"))


def ingest_kitti_drive(drive_dir: Path, drive_id: str) -> pd.DataFrame:
    """Index camera frames, LiDAR scans, and oxts/GPS-IMU files for one KITTI drive."""
    cam_dir = drive_dir / "image_02" / "data"
    cam_ts_file = drive_dir / "image_02" / "timestamps.txt"
    lidar_dir = drive_dir / "velodyne_points" / "data"
    lidar_ts_file = drive_dir / "velodyne_points" / "timestamps.txt"
    oxts_dir = drive_dir / "oxts" / "data"

    if not cam_ts_file.exists():
        raise FileNotFoundError(f"Missing KITTI camera timestamps: {cam_ts_file}")

    cam_ts = parse_kitti_timestamps(cam_ts_file)
    cam_files = sorted(cam_dir.glob("*.png")) if cam_dir.exists() else []
    lidar_files = find_lidar_files(lidar_dir)
    oxts_files = sorted(oxts_dir.glob("*.txt")) if oxts_dir.exists() else []

    lidar_ts = parse_kitti_timestamps(lidar_ts_file) if lidar_ts_file.exists() else []
    lidar_arr = np.array(lidar_ts, dtype=np.float64) if lidar_ts else np.array([])

    rows: list[dict] = []
    for idx, ts in enumerate(cam_ts):
        nearest_lidar_ts = np.nan
        lidar_diff_ms = np.nan
        if len(lidar_arr) > 0:
            nearest_idx = int(np.argmin(np.abs(lidar_arr - ts)))
            nearest_lidar_ts = float(lidar_arr[nearest_idx])
            lidar_diff_ms = float(abs(nearest_lidar_ts - ts) * 1000.0)

        rows.append(
            {
                "drive_id": drive_id,
                "frame_idx": idx,
                "cam_timestamp_s": ts,
                "nearest_lidar_timestamp_s": nearest_lidar_ts,
                "cam_lidar_diff_ms": lidar_diff_ms,
                "cam_path": str(cam_files[idx]) if idx < len(cam_files) else None,
                "lidar_path": str(lidar_files[idx]) if idx < len(lidar_files) else None,
                "oxts_path": str(oxts_files[idx]) if idx < len(oxts_files) else None,
            }
        )

    return pd.DataFrame(rows)


def generate_synthetic_manifest(num_frames: int = 50) -> pd.DataFrame:
    """Create a small synthetic manifest to verify the ingestion pipeline immediately."""
    rng = np.random.default_rng(42)
    base_ts = 1700000000.0
    cam_ts = base_ts + np.arange(num_frames) * 0.10
    jitter = np.where(
        rng.random(num_frames) < 0.10,
        rng.normal(0.035, 0.01, num_frames),
        rng.normal(0.0, 0.004, num_frames),
    )
    lidar_ts = cam_ts + jitter

    return pd.DataFrame(
        {
            "drive_id": "synth_drive_001",
            "frame_idx": np.arange(num_frames),
            "cam_timestamp_s": cam_ts,
            "nearest_lidar_timestamp_s": lidar_ts,
            "cam_lidar_diff_ms": np.abs(lidar_ts - cam_ts) * 1000.0,
            "cam_path": [f"/data/synth/cam/{i:06d}.png" for i in range(num_frames)],
            "lidar_path": [f"/data/synth/lidar/{i:06d}.txt" for i in range(num_frames)],
            "oxts_path": [f"/data/synth/oxts/{i:06d}.txt" for i in range(num_frames)],
        }
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest perception logs into a Parquet manifest.")
    parser.add_argument("--drive-dir", type=Path, help="Path to a KITTI raw drive directory.")
    parser.add_argument("--drive-id", type=str, default="drive_0001", help="Identifier for the drive/scene.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/manifest_raw.parquet"),
        help="Output Parquet path.",
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Generate synthetic sample data without external files.",
    )
    args = parser.parse_args()

    if args.synthetic:
        df = generate_synthetic_manifest()
    elif args.drive_dir is not None:
        df = ingest_kitti_drive(args.drive_dir, args.drive_id)
    else:
        raise ValueError("Pass either --synthetic or --drive-dir <path>.")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(args.output, index=False)

    print(f"Wrote {len(df)} rows to {args.output}")
    print(df.head(5).to_string(index=False))


if __name__ == "__main__":
    main()