from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image

from src.audit_and_export import build_audit_and_splits
from src.deduplicate import deduplicate_manifest
from src.quality_scoring import score_manifest


def _make_checkerboard_png(path: Path, cell_size: int = 8) -> str:
    """Create a sharp high-contrast image so Laplacian variance is well above blur threshold."""
    arr = np.zeros((64, 64), dtype=np.uint8)
    for r in range(64):
        for c in range(64):
            if ((r // cell_size) + (c // cell_size)) % 2 == 0:
                arr[r, c] = 220
            else:
                arr[r, c] = 40
    Image.fromarray(arr, mode="L").save(path)
    return str(path)


def _make_flat_png(path: Path, value: int = 100) -> str:
    """Create a uniform gray image with near-zero Laplacian variance."""
    arr = np.full((64, 64), value, dtype=np.uint8)
    Image.fromarray(arr, mode="L").save(path)
    return str(path)


def test_quality_dedup_and_audit_pipeline(tmp_path: Path) -> None:
    sharp_cam = _make_checkerboard_png(tmp_path / "sharp.png")
    flat_cam = _make_flat_png(tmp_path / "flat.png")

    dense_lidar = tmp_path / "dense.txt"
    dense_lidar.write_text("0.1 0.2 0.3 0.8\n" * 50, encoding="utf-8")

    sparse_lidar = tmp_path / "sparse.txt"
    sparse_lidar.write_text("0.1 0.2 0.3 0.8\n" * 2, encoding="utf-8")

    df = pd.DataFrame(
        [
            {
                "cam_path": sharp_cam,
                "lidar_path": str(dense_lidar),
                "lat": 49.0100,
                "lon": 8.4000,
                "is_valid": True,
            },
            {
                # Identical location and identical camera image -> near-duplicate
                "cam_path": sharp_cam,
                "lidar_path": str(dense_lidar),
                "lat": 49.0100,
                "lon": 8.4000,
                "is_valid": True,
            },
            {
                # Moved ~111 m north (~0.001 deg lat) with sharp image -> distinct keyframe
                "cam_path": sharp_cam,
                "lidar_path": str(dense_lidar),
                "lat": 49.0110,
                "lon": 8.4000,
                "is_valid": True,
            },
            {
                # Flat low-contrast image and sparse scan -> fails quality check
                "cam_path": flat_cam,
                "lidar_path": str(sparse_lidar),
                "lat": 49.0120,
                "lon": 8.4000,
                "is_valid": True,
            },
        ]
    )

    scored_df, q_report = score_manifest(df, min_blur_var=50.0, min_lidar_points=10)
    assert q_report["curated_candidates"] == 3
    assert bool(scored_df.loc[3, "low_blur_quality"]) is True
    assert bool(scored_df.loc[3, "low_lidar_density"]) is True

    dedup_df, d_report = deduplicate_manifest(
        scored_df, min_displacement_m=1.0, max_hamming_dist=6
    )
    assert d_report["near_duplicates_flagged"] == 1
    assert d_report["final_curated_frames"] == 2
    assert bool(dedup_df.loc[1, "is_near_duplicate"]) is True

    full_df, exported_df, audit = build_audit_and_splits(
        dedup_df, train_ratio=0.5, val_ratio=0.5
    )
    assert audit["funnel"]["raw_frames"] == 4
    assert audit["funnel"]["final_curated_frames"] == 2
    assert len(exported_df) == 2
    assert set(exported_df["split"].dropna().unique()).issubset({"train", "val", "test"})
    assert "split" in full_df.columns