import argparse
import json
from pathlib import Path
from typing import Optional, Tuple
import numpy as np
import pandas as pd


def parse_oxts_basic(oxts_path: Optional[str]) -> Tuple[float, float, float]:
    """Return (lat, lon, forward_speed_mps) from a KITTI oxts file, or NaNs if unreadable."""
    if not oxts_path:
        return (np.nan, np.nan, np.nan)
    p = Path(oxts_path)
    if not p.exists():
        return (np.nan, np.nan, np.nan)
    parts = p.read_text(encoding="utf-8").strip().split()
    if len(parts) < 9:
        return (np.nan, np.nan, np.nan)
    return (float(parts[0]), float(parts[1]), float(parts[8]))


def validate_manifest(
    df: pd.DataFrame,
    max_sync_offset_ms: float = 20.0,
    max_speed_mps: float = 45.0,
    frozen_eps_deg: float = 1e-7,
) -> Tuple[pd.DataFrame, dict]:
    """Validate sensor files, camera-LiDAR sync drift, and GPS/IMU telemetry."""
    out = df.copy()

    out["cam_exists"] = out["cam_path"].apply(lambda p: bool(p) and Path(p).exists())
    out["lidar_exists"] = out["lidar_path"].apply(lambda p: bool(p) and Path(p).exists())
    out["oxts_exists"] = out["oxts_path"].apply(lambda p: bool(p) and Path(p).exists())
    out["missing_sensor_file"] = ~(out["cam_exists"] & out["lidar_exists"] & out["oxts_exists"])

    out["sync_out_of_tolerance"] = (
        out["cam_lidar_diff_ms"].isna() | (out["cam_lidar_diff_ms"] > max_sync_offset_ms)
    )

    parsed = out["oxts_path"].apply(parse_oxts_basic)
    out["lat"] = [x[0] for x in parsed]
    out["lon"] = [x[1] for x in parsed]
    out["forward_speed_mps"] = [x[2] for x in parsed]

    lat_diff = out["lat"].diff().abs().fillna(0.0)
    lon_diff = out["lon"].diff().abs().fillna(0.0)
    out["gps_frozen"] = (
        (out.index > 0)
        & out["lat"].notna()
        & out["lon"].notna()
        & (lat_diff <= frozen_eps_deg)
        & (lon_diff <= frozen_eps_deg)
    )
    out["speed_anomaly"] = (
        out["forward_speed_mps"].isna() | (out["forward_speed_mps"].abs() > max_speed_mps)
    )

    out["is_valid"] = ~(
        out["missing_sensor_file"]
        | out["sync_out_of_tolerance"]
        | out["gps_frozen"]
        | out["speed_anomaly"]
    )

    report = {
        "total_frames": int(len(out)),
        "valid_frames": int(out["is_valid"].sum()),
        "rejected_frames": int((~out["is_valid"]).sum()),
        "thresholds": {
            "max_sync_offset_ms": max_sync_offset_ms,
            "max_speed_mps": max_speed_mps,
            "frozen_eps_deg": frozen_eps_deg,
        },
        "failure_counts": {
            "missing_sensor_file": int(out["missing_sensor_file"].sum()),
            "missing_cam": int((~out["cam_exists"]).sum()),
            "missing_lidar": int((~out["lidar_exists"]).sum()),
            "missing_oxts": int((~out["oxts_exists"]).sum()),
            "sync_out_of_tolerance": int(out["sync_out_of_tolerance"].sum()),
            "gps_frozen": int(out["gps_frozen"].sum()),
            "speed_anomaly": int(out["speed_anomaly"].sum()),
        },
        "cam_lidar_diff_ms_stats": {
            "mean": float(out["cam_lidar_diff_ms"].mean()) if out["cam_lidar_diff_ms"].notna().any() else None,
            "median": float(out["cam_lidar_diff_ms"].median()) if out["cam_lidar_diff_ms"].notna().any() else None,
            "max": float(out["cam_lidar_diff_ms"].max()) if out["cam_lidar_diff_ms"].notna().any() else None,
        },
    }
    return out, report


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate perception manifest rows.")
    parser.add_argument("--input", type=Path, required=True, help="Input manifest_raw.parquet path.")
    parser.add_argument("--output-manifest", type=Path, required=True, help="Output validated Parquet path.")
    parser.add_argument("--output-report", type=Path, required=True, help="Output validation JSON report path.")
    parser.add_argument("--max-sync-ms", type=float, default=20.0, help="Max allowed camera-LiDAR offset in ms.")
    parser.add_argument("--max-speed-mps", type=float, default=45.0, help="Max plausible forward speed in m/s.")
    args = parser.parse_args()

    df = pd.read_parquet(args.input)
    validated_df, report = validate_manifest(
        df,
        max_sync_offset_ms=args.max_sync_ms,
        max_speed_mps=args.max_speed_mps,
    )

    args.output_manifest.parent.mkdir(parents=True, exist_ok=True)
    args.output_report.parent.mkdir(parents=True, exist_ok=True)
    validated_df.to_parquet(args.output_manifest, index=False)
    args.output_report.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"Wrote {args.output_manifest}")
    print(f"Wrote {args.output_report}")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()