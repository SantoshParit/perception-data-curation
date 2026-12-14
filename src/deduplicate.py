import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, Optional, Tuple
import numpy as np
import pandas as pd

try:
    from PIL import Image  # type: ignore
except ImportError:
    Image = None


def haversine_meters(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in meters between two WGS84 latitude/longitude pairs."""
    if any(math.isnan(v) for v in (lat1, lon1, lat2, lon2)):
        return math.inf
    r_earth = 6371000.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    d_phi = math.radians(lat2 - lat1)
    d_lambda = math.radians(lon2 - lon1)
    a = (
        math.sin(d_phi / 2.0) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(d_lambda / 2.0) ** 2
    )
    return 2.0 * r_earth * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))


def compute_dhash(img_path: Optional[str], hash_size: int = 8) -> Optional[int]:
    """Compute a 64-bit difference hash (dHash) integer for near-duplicate image checks."""
    if not img_path or Image is None:
        return None
    p = Path(img_path)
    if not p.exists():
        return None
    try:
        with Image.open(p) as im:
            resized = im.convert("L").resize((hash_size + 1, hash_size))
            arr = np.asarray(resized, dtype=np.float64)
    except Exception:
        return None

    diff = arr[:, 1:] > arr[:, :-1]
    bits = diff.flatten()
    val = 0
    for bit in bits:
        val = (val << 1) | int(bool(bit))
    return int(val)


def hamming_distance_64(h1: Optional[int], h2: Optional[int]) -> int:
    """Bitwise Hamming distance between two integer hashes, or 64 if unavailable."""
    if h1 is None or h2 is None:
        return 64
    xor_val = h1 ^ h2
    return int(xor_val.bit_count()) if hasattr(int, "bit_count") else int(bin(xor_val).count("1"))


def deduplicate_manifest(
    df: pd.DataFrame,
    min_displacement_m: float = 1.0,
    max_hamming_dist: int = 6,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Mark near-duplicate frames based on small GPS displacement and low image hash delta."""
    out = df.copy()
    has_lat = "lat" in out.columns
    has_lon = "lon" in out.columns

    dhashes = out["cam_path"].apply(compute_dhash)
    out["dhash"] = dhashes

    displacement_m = [0.0]
    hamming_from_prev = [64]
    is_near_duplicate = [False]

    for idx in range(1, len(out)):
        prev_row = out.iloc[idx - 1]
        cur_row = out.iloc[idx]

        if has_lat and has_lon:
            dist = haversine_meters(
                float(prev_row["lat"]) if pd.notna(prev_row["lat"]) else math.nan,
                float(prev_row["lon"]) if pd.notna(prev_row["lon"]) else math.nan,
                float(cur_row["lat"]) if pd.notna(cur_row["lat"]) else math.nan,
                float(cur_row["lon"]) if pd.notna(cur_row["lon"]) else math.nan,
            )
        else:
            dist = math.inf

        h_dist = hamming_distance_64(dhashes.iloc[idx - 1], dhashes.iloc[idx])
        displacement_m.append(float(dist) if math.isfinite(dist) else np.nan)
        hamming_from_prev.append(int(h_dist))

        cur_candidate = bool(cur_row["is_curated_candidate"]) if "is_curated_candidate" in out.columns else True
        dup = cur_candidate and (dist < min_displacement_m) and (h_dist <= max_hamming_dist)
        is_near_duplicate.append(bool(dup))

    out["displacement_from_prev_m"] = displacement_m
    out["dhash_hamming_from_prev"] = hamming_from_prev
    out["is_near_duplicate"] = is_near_duplicate

    if "is_curated_candidate" in out.columns:
        out["is_final_curated"] = out["is_curated_candidate"] & (~out["is_near_duplicate"])
    else:
        out["is_final_curated"] = ~out["is_near_duplicate"]

    report: Dict[str, Any] = {
        "total_frames": int(len(out)),
        "curated_candidates_before_dedup": (
            int(out["is_curated_candidate"].sum()) if "is_curated_candidate" in out.columns else int(len(out))
        ),
        "near_duplicates_flagged": int(out["is_near_duplicate"].sum()),
        "final_curated_frames": int(out["is_final_curated"].sum()),
        "thresholds": {
            "min_displacement_m": min_displacement_m,
            "max_hamming_dist": max_hamming_dist,
        },
        "displacement_m_stats": {
            "median": (
                float(pd.Series(displacement_m).dropna().median())
                if pd.Series(displacement_m).notna().any()
                else None
            ),
            "mean": (
                float(pd.Series(displacement_m).dropna().mean())
                if pd.Series(displacement_m).notna().any()
                else None
            ),
        },
    }
    return out, report


def main() -> None:
    parser = argparse.ArgumentParser(description="Deduplicate near-identical perception frames.")
    parser.add_argument("--input", type=Path, required=True, help="Input manifest_scored.parquet path.")
    parser.add_argument("--output-manifest", type=Path, required=True, help="Output curated Parquet path.")
    parser.add_argument("--output-report", type=Path, required=True, help="Output deduplication JSON report.")
    parser.add_argument("--min-displacement-m", type=float, default=1.0, help="Min motion between frames (m).")
    parser.add_argument("--max-hamming-dist", type=int, default=6, help="Max dHash Hamming distance for dupes.")
    args = parser.parse_args()

    df = pd.read_parquet(args.input)
    curated_df, report = deduplicate_manifest(
        df,
        min_displacement_m=args.min_displacement_m,
        max_hamming_dist=args.max_hamming_dist,
    )

    args.output_manifest.parent.mkdir(parents=True, exist_ok=True)
    args.output_report.parent.mkdir(parents=True, exist_ok=True)
    curated_df.to_parquet(args.output_manifest, index=False)
    args.output_report.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"Wrote {args.output_manifest}")
    print(f"Wrote {args.output_report}")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()