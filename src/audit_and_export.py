import argparse
import json
from pathlib import Path
from typing import Any, Dict, Tuple
import numpy as np
import pandas as pd


def assign_sequential_splits(
    df: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
) -> pd.Series:
    """Assign sequential splits to reduce adjacent-frame leakage within a drive."""
    n = len(df)
    if n == 0:
        return pd.Series([], dtype="object", index=df.index)
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))
    splits = []
    for idx in range(n):
        if idx < train_end:
            splits.append("train")
        elif idx < val_end:
            splits.append("val")
        else:
            splits.append("test")
    return pd.Series(splits, index=df.index, dtype="object")


def build_audit_and_splits(
    curated_df: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Build full audited manifest, exported curated dataset, and Before/After summary."""
    out = curated_df.copy()

    raw_count = int(len(out))
    valid_count = int(out["is_valid"].sum()) if "is_valid" in out.columns else raw_count
    quality_count = (
        int(out["is_curated_candidate"].sum())
        if "is_curated_candidate" in out.columns
        else valid_count
    )
    final_count = (
        int(out["is_final_curated"].sum())
        if "is_final_curated" in out.columns
        else quality_count
    )

    curated_only = (
        out[out["is_final_curated"]].copy()
        if "is_final_curated" in out.columns
        else out.copy()
    )
    curated_only = curated_only.reset_index(drop=True)
    curated_only["split"] = assign_sequential_splits(
        curated_only, train_ratio=train_ratio, val_ratio=val_ratio
    )

    out["split"] = None
    if "is_final_curated" in out.columns:
        out.loc[out["is_final_curated"], "split"] = curated_only["split"].values

    split_counts = curated_only["split"].value_counts().to_dict() if len(curated_only) > 0 else {}

    audit: Dict[str, Any] = {
        "funnel": {
            "raw_frames": raw_count,
            "after_validation": valid_count,
            "after_quality_scoring": quality_count,
            "final_curated_frames": final_count,
            "total_removed": raw_count - final_count,
            "retention_rate": float(final_count / raw_count) if raw_count > 0 else 0.0,
        },
        "stage_reductions": {
            "validation_rejected": raw_count - valid_count,
            "quality_rejected": valid_count - quality_count,
            "dedup_removed": quality_count - final_count,
        },
        "metric_comparison_before_vs_after": {
            "lidar_point_count_median_raw": (
                float(out["lidar_point_count"].median())
                if "lidar_point_count" in out.columns and out["lidar_point_count"].notna().any()
                else None
            ),
            "lidar_point_count_median_curated": (
                float(curated_only["lidar_point_count"].median())
                if "lidar_point_count" in curated_only.columns and len(curated_only) > 0
                else None
            ),
            "blur_laplacian_var_median_raw": (
                float(out["blur_laplacian_var"].median())
                if "blur_laplacian_var" in out.columns and out["blur_laplacian_var"].notna().any()
                else None
            ),
            "blur_laplacian_var_median_curated": (
                float(curated_only["blur_laplacian_var"].median())
                if "blur_laplacian_var" in curated_only.columns and len(curated_only) > 0
                else None
            ),
            "displacement_m_median_raw": (
                float(out["displacement_from_prev_m"].median())
                if "displacement_from_prev_m" in out.columns and out["displacement_from_prev_m"].notna().any()
                else None
            ),
            "displacement_m_median_curated": (
                float(curated_only["displacement_from_prev_m"].median())
                if "displacement_from_prev_m" in curated_only.columns and len(curated_only) > 0
                else None
            ),
        },
        "splits": {
            "ratios": {
                "train": train_ratio,
                "val": val_ratio,
                "test": round(max(0.0, 1.0 - train_ratio - val_ratio), 4),
            },
            "counts": {
                "train": int(split_counts.get("train", 0)),
                "val": int(split_counts.get("val", 0)),
                "test": int(split_counts.get("test", 0)),
            },
        },
    }
    return out, curated_only, audit


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate curation audit and split manifests.")
    parser.add_argument("--input", type=Path, required=True, help="Input manifest_curated.parquet path.")
    parser.add_argument("--output-full", type=Path, required=True, help="Output audited manifest path.")
    parser.add_argument("--output-curated", type=Path, required=True, help="Output curated split manifest.")
    parser.add_argument("--output-audit", type=Path, required=True, help="Output audit JSON path.")
    parser.add_argument("--train-ratio", type=float, default=0.70, help="Train split ratio.")
    parser.add_argument("--val-ratio", type=float, default=0.15, help="Validation split ratio.")
    args = parser.parse_args()

    curated_df = pd.read_parquet(args.input)
    full_df, exported_df, audit = build_audit_and_splits(
        curated_df,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
    )

    args.output_full.parent.mkdir(parents=True, exist_ok=True)
    args.output_curated.parent.mkdir(parents=True, exist_ok=True)
    args.output_audit.parent.mkdir(parents=True, exist_ok=True)

    full_df.to_parquet(args.output_full, index=False)
    exported_df.to_parquet(args.output_curated, index=False)
    args.output_audit.write_text(json.dumps(audit, indent=2), encoding="utf-8")

    print(f"Wrote {args.output_full}")
    print(f"Wrote {args.output_curated}")
    print(f"Wrote {args.output_audit}")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()