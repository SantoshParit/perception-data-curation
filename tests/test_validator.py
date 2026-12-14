from pathlib import Path
import numpy as np
import pandas as pd

from src.validator import validate_manifest


def _write_oxts_file(path: Path, lat: float, lon: float, vf: float) -> str:
    """Write a minimal KITTI-style oxts line with 9 space-separated values."""
    values = [lat, lon, 115.0, 0.0, 0.0, 0.1, 0.0, 0.0, vf]
    path.write_text(" ".join(str(v) for v in values) + "\n", encoding="utf-8")
    return str(path)


def test_validate_manifest_flags_anomalies_and_keeps_valid_rows(tmp_path: Path) -> None:
    cam_ok = tmp_path / "cam_ok.png"
    lidar_ok = tmp_path / "lidar_ok.txt"
    cam_ok.write_bytes(b"fake-image-bytes")
    lidar_ok.write_text("1.0 2.0 3.0 0.5\n", encoding="utf-8")

    oxts_0 = _write_oxts_file(tmp_path / "oxts_0.txt", 49.0100000, 8.4000000, 10.0)
    oxts_1 = _write_oxts_file(tmp_path / "oxts_1.txt", 49.0100000, 8.4000000, 10.0)  # frozen GPS
    oxts_2 = _write_oxts_file(tmp_path / "oxts_2.txt", 49.0110000, 8.4010000, 60.0)  # speed spike
    oxts_3 = _write_oxts_file(tmp_path / "oxts_3.txt", 49.0120000, 8.4020000, 12.0)  # sync drift
    oxts_4 = _write_oxts_file(tmp_path / "oxts_4.txt", 49.0130000, 8.4030000, 14.0)  # missing lidar

    df = pd.DataFrame(
        [
            {
                "cam_path": str(cam_ok),
                "lidar_path": str(lidar_ok),
                "oxts_path": oxts_0,
                "cam_lidar_diff_ms": 5.0,
            },
            {
                "cam_path": str(cam_ok),
                "lidar_path": str(lidar_ok),
                "oxts_path": oxts_1,
                "cam_lidar_diff_ms": 8.0,
            },
            {
                "cam_path": str(cam_ok),
                "lidar_path": str(lidar_ok),
                "oxts_path": oxts_2,
                "cam_lidar_diff_ms": 4.0,
            },
            {
                "cam_path": str(cam_ok),
                "lidar_path": str(lidar_ok),
                "oxts_path": oxts_3,
                "cam_lidar_diff_ms": 35.0,
            },
            {
                "cam_path": str(cam_ok),
                "lidar_path": str(tmp_path / "missing_lidar.txt"),
                "oxts_path": oxts_4,
                "cam_lidar_diff_ms": 2.0,
            },
        ]
    )

    validated_df, report = validate_manifest(
        df,
        max_sync_offset_ms=20.0,
        max_speed_mps=45.0,
        frozen_eps_deg=1e-7,
    )

    assert report["total_frames"] == 5
    assert report["valid_frames"] == 1
    assert report["rejected_frames"] == 4
    assert bool(validated_df.loc[0, "is_valid"]) is True
    assert bool(validated_df.loc[1, "gps_frozen"]) is True
    assert bool(validated_df.loc[2, "speed_anomaly"]) is True
    assert bool(validated_df.loc[3, "sync_out_of_tolerance"]) is True
    assert bool(validated_df.loc[4, "missing_sensor_file"]) is True
    assert np.isclose(validated_df.loc[0, "forward_speed_mps"], 10.0)