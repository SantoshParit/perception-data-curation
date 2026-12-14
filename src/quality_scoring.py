import argparse
import json
from pathlib import Path
from typing import Any, Dict, Optional, Tuple
import numpy as np
import pandas as pd

try:
    import cv2  # type: ignore
except ImportError:
    cv2 = None


def score_camera_image(img_path: Optional[str]) -> Tuple[float, float, float]:
    """Return (blur_laplacian_var, mean_luma, clipped_ratio) for an image path."""
    if not img_path:
        return (np.nan, np.nan, np.nan)
    p = Path(img_path)
    if not p.exists():
        return (np.nan, np.nan, np.nan)

    if cv2 is not None:
        gray = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            return (np.nan, np.nan, np.nan)
        blur_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    else:
        from PIL import Image  # type: ignore

        with Image.open(p) as im:
            gray = np.asarray(im.convert("L"), dtype=np.float64)
        if gray.size < 9:
            return (np.nan, np.nan, np.nan)
        # 3x3 discrete Laplacian approximation without OpenCV
        lap = (
            -4.0 * gray[1:-1, 1:-1]
            + gray[:-2, 1:-1]
            + gray[2:, 1:-1]
            + gray[1:-1, :-2]
            + gray[1:-1, 2:]
        )
        blur_var = float(np.var(lap))

    mean_luma = float(np.mean(gray))
    clipped = float(np.mean((gray <= 5.0) | (gray >= 250.0)))
    return (blur_var, mean_luma, clipped)


def count_lidar_points(lidar_path: Optional[str]) -> int:
    """Count LiDAR points in a KITTI .bin (float32 x,y,z,remission) or .txt scan."""
    if not lidar_path:
        return 0
    p = Path(lidar_path)
    if not p.exists():
        return 0
    suffix = p.suffix.lower()
    if suffix == ".bin":
        n_bytes = p.stat().st_size
        return int(n_bytes // (4 * 4))
    if suffix == ".txt":
        lines = p.read_text(encoding="utf-8", errors="ignore").splitlines()
        return int(sum(1 for line in lines if line.strip()))
    return 0


def score_manifest(
    df: pd.DataFrame,
    min_blur_var: float = 50.0,
    min_lidar_points: int = 10000,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Compute image blur/exposure and LiDAR point count metrics across manifest rows."""
    out = df.copy()

    cam_scores = out["cam_path"].apply(score_camera_image)
    out["blur_laplacian_var"] = [x[0] for x in cam_scores]
    out["mean_luma"] = [x[1] for x in cam_scores]
    out["clipped_pixel_ratio"] = [x[2] for x in cam_scores]

    out["lidar_point_count"] = out["lidar_path"].apply(count_lidar_points)

    out["low_blur_quality"] = (
        out["blur_laplacian_var"].isna() | (out["blur_laplacian_var"] < min_blur_var)
    )
    out["low_lidar_density"] = out["lidar_point_count"] < min_lidar_points

    base_valid = out["is_valid"] if "is_valid" in out.columns else pd.Series(True, index=out.index)
    out["is_curated_candidate"] = (
        base_valid & (~out["low_blur_quality"]) & (~out["low_lidar_density"])
    )

    report: Dict[str, Any] = {
        "total_frames": int(len(out)),
        "valid_before_quality": int(base_valid.sum()),
        "curated_candidates": int(out["is_curated_candidate"].sum()),
        "thresholds": {
            "min_blur_var": min_blur_var,
            "min_lidar_points": min_lidar_points,
        },
        "quality_flags": {
            "low_blur_quality": int(out["low_blur_quality"].sum()),
            "low_lidar_density": int(out["low_lidar_density"].sum()),
        },
        "metrics_summary": {
            "blur_laplacian_var_median": (
                float(out["blur_laplacian_var"].median())
                if out["blur_laplacian_var"].notna().any()
                else None
            ),
            "mean_luma_median": (
                float(out["mean_luma"].median()) if out["mean_luma"].notna().any() else None
            ),
            "lidar_point_count_median": (
                float(out["lidar_point_count"].median()) if len(out) > 0 else None
            ),
        },
    }
    return out, report


def main() -> None:
    parser = argparse.ArgumentParser(description="Score camera and LiDAR quality on manifest.")
    parser.add_argument("--input", type=Path, required=True, help="Input manifest_validated.parquet path.")
    parser.add_argument("--output-manifest", type=Path, required=True, help="Output scored Parquet path.")
    parser.add_argument("--output-report", type=Path, required=True, help="Output quality JSON report path.")
    parser.add_argument("--min-blur-var", type=float, default=50.0, help="Minimum Laplacian variance.")
    parser.add_argument("--min-lidar-points", type=int, default=10000, help="Minimum LiDAR points per scan.")
    args = parser.parse_args()

    df = pd.read_parquet(args.input)
    scored_df, report = score_manifest(
        df,
        min_blur_var=args.min_blur_var,
        min_lidar_points=args.min_lidar_points,
    )

    args.output_manifest.parent.mkdir(parents=True, exist_ok=True)
    args.output_report.parent.mkdir(parents=True, exist_ok=True)
    scored_df.to_parquet(args.output_manifest, index=False)
    args.output_report.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"Wrote {args.output_manifest}")
    print(f"Wrote {args.output_report}")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()