import argparse
import json
from pathlib import Path
from typing import List, Optional, Tuple

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd


def load_manifest(path: Optional[Path]) -> Optional[pd.DataFrame]:
    if path is None or not path.exists():
        return None
    return pd.read_parquet(path)


def extract_curated_mask(df: pd.DataFrame) -> pd.Series:
    if "is_final_curated" in df.columns:
        return df["is_final_curated"].fillna(False).astype(bool)
    if "split" in df.columns:
        return df["split"].isin(["train", "val", "test"])
    mask = pd.Series(True, index=df.index)
    for col in ("is_valid", "low_blur_quality", "low_lidar_density", "is_near_duplicate"):
        if col not in df.columns:
            continue
        vals = df[col].fillna(False).astype(bool)
        if col == "is_valid":
            mask &= vals
        else:
            mask &= ~vals
    return mask


def find_metric_column(
    df: pd.DataFrame,
    exact_candidates: List[str],
    keywords: List[str],
    exclude_keywords: Optional[List[str]] = None,
) -> Optional[str]:
    lower_to_orig = {col.lower(): col for col in df.columns}
    for cand in exact_candidates:
        if cand.lower() in lower_to_orig:
            col = lower_to_orig[cand.lower()]
            if pd.api.types.is_numeric_dtype(df[col]):
                return col

    excluded = [k.lower() for k in (exclude_keywords or [])]
    for col in df.columns:
        low = col.lower()
        if any(ex in low for ex in excluded):
            continue
        if any(kw.lower() in low for kw in keywords) and pd.api.types.is_numeric_dtype(df[col]):
            return col
    return None


def compute_summary_stats(series: pd.Series) -> Tuple[float, float, float]:
    clean = pd.to_numeric(series, errors="coerce").dropna().to_numpy(dtype=float)
    if clean.size == 0:
        return 0.0, 0.0, 0.0
    q25, median, q75 = np.percentile(clean, [25.0, 50.0, 75.0])
    return float(median), float(q25), float(q75)


def get_funnel_counts(
    audit_path: Optional[Path],
    raw_df: Optional[pd.DataFrame],
    scored_df: Optional[pd.DataFrame],
    final_df: Optional[pd.DataFrame],
) -> List[Tuple[str, int]]:
    if audit_path is not None and audit_path.exists():
        with audit_path.open("r", encoding="utf-8") as f:
            audit = json.load(f)
        funnel = audit.get("funnel", audit)
        mapping = [
            ("Raw Ingest", ["raw_frames", "raw_count", "total_raw"]),
            ("Validated", ["validated_frames", "valid_frames", "validated_count"]),
            ("Quality Passed", ["quality_passed_frames", "scored_valid_frames", "quality_count"]),
            ("Curated", ["curated_frames", "final_curated_frames", "curated_count"]),
        ]
        extracted: List[Tuple[str, int]] = []
        for label, keys in mapping:
            for key in keys:
                if key in funnel and funnel[key] is not None:
                    extracted.append((label, int(funnel[key])))
                    break
        if len(extracted) >= 2:
            return extracted

    counts: List[Tuple[str, int]] = []
    if raw_df is not None:
        counts.append(("Raw Ingest", int(len(raw_df))))
    if scored_df is not None and "is_valid" in scored_df.columns:
        counts.append(("Validated", int(scored_df["is_valid"].fillna(False).astype(bool).sum())))
    if scored_df is not None:
        q_pass = (
            scored_df["is_valid"].fillna(False).astype(bool)
            if "is_valid" in scored_df.columns
            else pd.Series(True, index=scored_df.index)
        )
        if "low_blur_quality" in scored_df.columns:
            q_pass &= ~scored_df["low_blur_quality"].fillna(False).astype(bool)
        if "low_lidar_density" in scored_df.columns:
            q_pass &= ~scored_df["low_lidar_density"].fillna(False).astype(bool)
        counts.append(("Quality Passed", int(q_pass.sum())))
    if final_df is not None:
        counts.append(("Curated", int(extract_curated_mask(final_df).sum())))
    return counts


def get_split_text(final_df: Optional[pd.DataFrame], audit_path: Optional[Path]) -> str:
    if final_df is not None and "split" in final_df.columns:
        vc = final_df["split"].value_counts().to_dict()
        parts = [f"{k}: {int(vc.get(k, 0))}" for k in ("train", "val", "test") if k in vc]
        if parts:
            return "Final Splits  ·  " + "  |  ".join(parts)
    if audit_path is not None and audit_path.exists():
        with audit_path.open("r", encoding="utf-8") as f:
            audit = json.load(f)
        splits = audit.get("splits", {})
        if isinstance(splits, dict) and splits:
            parts = [f"{k}: {int(v)}" for k, v in splits.items()]
            return "Final Splits  ·  " + "  |  ".join(parts)
    return ""


def style_axis(ax: plt.Axes, grid_axis: str = "x") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.tick_params(colors="#334155", labelsize=9.5)
    ax.grid(axis=grid_axis, linestyle="--", linewidth=0.6, alpha=0.55, color="#CBD5E1")
    ax.set_axisbelow(True)


def plot_before_vs_after(
    raw_path: Path,
    scored_path: Path,
    final_path: Path,
    audit_path: Path,
    output_path: Path,
    save_svg: bool = False,
) -> None:
    raw_df = load_manifest(raw_path)
    scored_df = load_manifest(scored_path)
    final_df = load_manifest(final_path)

    metric_source = final_df if final_df is not None else scored_df
    if metric_source is None:
        raise FileNotFoundError("Could not find scored or final manifest to compute sensor metrics.")

    curated_mask = extract_curated_mask(metric_source)
    before_df = metric_source
    after_df = metric_source.loc[curated_mask]

    lidar_col = find_metric_column(
        metric_source,
        exact_candidates=[
            "lidar_points",
            "lidar_point_count",
            "num_lidar_points",
            "velodyne_points_count",
            "point_count",
        ],
        keywords=["lidar", "velodyne", "point"],
        exclude_keywords=["low_", "flag", "is_", "drift", "lat", "lon"],
    )
    blur_col = find_metric_column(
        metric_source,
        exact_candidates=[
            "laplacian_var",
            "laplacian_variance",
            "blur_score",
            "image_blur_score",
            "sharpness_score",
            "sharpness",
        ],
        keywords=["laplacian", "blur", "sharp"],
        exclude_keywords=["low_", "flag", "is_", "thresh", "threshold"],
    )

    print(f"Detected LiDAR column: {lidar_col}")
    print(f"Detected Blur column:  {blur_col}")
    if blur_col is None:
        numeric_cols = [c for c in metric_source.columns if pd.api.types.is_numeric_dtype(metric_source[c])]
        print(f"Available numeric columns: {numeric_cols}")

    funnel_counts = get_funnel_counts(audit_path, raw_df, scored_df, final_df)
    split_text = get_split_text(final_df, audit_path)

    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "sans-serif"]
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.2), gridspec_kw={"width_ratios": [1.25, 1.0, 1.0]})
    fig.patch.set_facecolor("#FFFFFF")

    # Panel 1: Curation Funnel
    ax_funnel = axes[0]
    ax_funnel.set_facecolor("#FFFFFF")
    style_axis(ax_funnel, grid_axis="x")
    if funnel_counts:
        stages = [item[0] for item in funnel_counts]
        values = [item[1] for item in funnel_counts]
        raw_total = max(values[0], 1)
        palette = ["#94A3B8", "#64748B", "#0284C7", "#0D9488"][: len(stages)]

        y_pos = np.arange(len(stages))[::-1]
        bars = ax_funnel.barh(
            y_pos,
            values,
            color=palette,
            edgecolor="none",
            height=0.52,
        )
        ax_funnel.set_yticks(y_pos)
        ax_funnel.set_yticklabels(stages, fontweight="medium", color="#0F172A")
        ax_funnel.set_xlim(0, max(values) * 1.24)
        ax_funnel.xaxis.set_major_formatter(mticker.StrMethodFormatter("{x:,.0f}"))

        for bar, val in zip(bars, values):
            pct = 100.0 * val / raw_total
            ax_funnel.text(
                val + max(values) * 0.02,
                bar.get_y() + bar.get_height() / 2.0,
                f"{val:,}  ({pct:.1f}%)",
                va="center",
                ha="left",
                fontsize=9,
                fontweight="bold",
                color="#1E293B",
            )

    ax_funnel.set_title("Curation Funnel", fontsize=11.5, fontweight="bold", loc="left", pad=12, color="#0F172A")
    ax_funnel.set_xlabel("Frames Remaining", fontsize=9.5, color="#475569", labelpad=6)
    if split_text:
        ax_funnel.text(
            0.0,
            -0.21,
            split_text,
            transform=ax_funnel.transAxes,
            fontsize=9,
            fontweight="medium",
            color="#0F766E",
        )

    # Panel 2: LiDAR Density
    ax_lidar = axes[1]
    ax_lidar.set_facecolor("#FFFFFF")
    style_axis(ax_lidar, grid_axis="y")
    if lidar_col is not None:
        b_med, b_q25, b_q75 = compute_summary_stats(before_df[lidar_col])
        a_med, a_q25, a_q75 = compute_summary_stats(after_df[lidar_col])
        groups = ["Before\n(All)", "After\n(Curated)"]
        meds = [b_med, a_med]
        yerr_low = [max(0.0, b_med - b_q25), max(0.0, a_med - a_q25)]
        yerr_high = [max(0.0, b_q75 - b_med), max(0.0, a_q75 - a_med)]
        x = np.arange(len(groups))

        bars_l = ax_lidar.bar(
            x,
            meds,
            yerr=[yerr_low, yerr_high],
            capsize=6,
            width=0.45,
            color=["#CBD5E1", "#0D9488"],
            edgecolor=["#94A3B8", "#0F766E"],
            linewidth=1.0,
            error_kw={"ecolor": "#0F172A", "lw": 1.3, "capthick": 1.3},
        )
        ax_lidar.set_xticks(x)
        ax_lidar.set_xticklabels(groups, fontweight="medium", color="#0F172A")
        upper = max(meds + [b_q75, a_q75] + [1.0]) * 1.24
        ax_lidar.set_ylim(0, upper)
        ax_lidar.yaxis.set_major_formatter(mticker.StrMethodFormatter("{x:,.0f}"))

        for bar, val, q75 in zip(bars_l, meds, [b_q75, a_q75]):
            top_y = max(val, q75) + upper * 0.025
            ax_lidar.text(
                bar.get_x() + bar.get_width() / 2.0,
                top_y,
                f"{val:,.0f}",
                ha="center",
                va="bottom",
                fontsize=9.5,
                fontweight="bold",
                color="#0F172A",
            )

        if b_med > 0:
            delta_pct = 100.0 * (a_med - b_med) / b_med
            sign = "+" if delta_pct >= 0 else ""
            ax_lidar.text(
                0.5,
                0.94,
                f"Median Δ: {sign}{delta_pct:.2f}%  (bars show IQR)",
                transform=ax_lidar.transAxes,
                ha="center",
                va="top",
                fontsize=8.5,
                color="#475569",
            )
        ax_lidar.set_ylabel("Points per Scan", fontsize=9.5, color="#475569", labelpad=6)
    else:
        ax_lidar.text(0.5, 0.5, "LiDAR metric column not found", ha="center", va="center", color="#64748B")
    ax_lidar.set_title("LiDAR Scan Density", fontsize=11.5, fontweight="bold", loc="left", pad=12, color="#0F172A")

    # Panel 3: Camera Sharpness
    ax_blur = axes[2]
    ax_blur.set_facecolor("#FFFFFF")
    style_axis(ax_blur, grid_axis="y")
    if blur_col is not None:
        b_med, b_q25, b_q75 = compute_summary_stats(before_df[blur_col])
        a_med, a_q25, a_q75 = compute_summary_stats(after_df[blur_col])
        groups = ["Before\n(All)", "After\n(Curated)"]
        meds = [b_med, a_med]
        yerr_low = [max(0.0, b_med - b_q25), max(0.0, a_med - a_q25)]
        yerr_high = [max(0.0, b_q75 - b_med), max(0.0, a_q75 - a_med)]
        x = np.arange(len(groups))

        bars_b = ax_blur.bar(
            x,
            meds,
            yerr=[yerr_low, yerr_high],
            capsize=6,
            width=0.45,
            color=["#CBD5E1", "#0284C7"],
            edgecolor=["#94A3B8", "#0369A1"],
            linewidth=1.0,
            error_kw={"ecolor": "#0F172A", "lw": 1.3, "capthick": 1.3},
        )
        ax_blur.set_xticks(x)
        ax_blur.set_xticklabels(groups, fontweight="medium", color="#0F172A")
        upper = max(meds + [b_q75, a_q75] + [1.0]) * 1.24
        ax_blur.set_ylim(0, upper)
        ax_blur.yaxis.set_major_formatter(mticker.StrMethodFormatter("{x:,.0f}"))

        for bar, val, q75 in zip(bars_b, meds, [b_q75, a_q75]):
            top_y = max(val, q75) + upper * 0.025
            ax_blur.text(
                bar.get_x() + bar.get_width() / 2.0,
                top_y,
                f"{val:,.1f}",
                ha="center",
                va="bottom",
                fontsize=9.5,
                fontweight="bold",
                color="#0F172A",
            )

        if b_med > 0:
            delta_pct = 100.0 * (a_med - b_med) / b_med
            sign = "+" if delta_pct >= 0 else ""
            ax_blur.text(
                0.5,
                0.94,
                f"Median Δ: {sign}{delta_pct:.2f}%  (bars show IQR)",
                transform=ax_blur.transAxes,
                ha="center",
                va="top",
                fontsize=8.5,
                color="#475569",
            )
        ax_blur.set_ylabel("Laplacian Variance", fontsize=9.5, color="#475569", labelpad=6)
    else:
        ax_blur.text(0.5, 0.5, "Blur metric column not found", ha="center", va="center", color="#64748B")
    ax_blur.set_title("Camera Sharpness", fontsize=11.5, fontweight="bold", loc="left", pad=12, color="#0F172A")

    fig.suptitle(
        "Perception Data Curation — Before vs. After Summary",
        fontsize=14,
        fontweight="bold",
        x=0.02,
        ha="left",
        y=0.99,
        color="#0F172A",
    )
    fig.subplots_adjust(wspace=0.32, bottom=0.18, top=0.84)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches="tight", pad_inches=0.18, facecolor="#FFFFFF")
    if save_svg:
        plt.savefig(output_path.with_suffix(".svg"), bbox_inches="tight", pad_inches=0.18, facecolor="#FFFFFF")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot Before vs. After curation metrics.")
    parser.add_argument(
        "--raw-manifest",
        type=Path,
        default=Path("/work/dlclarge2/parits-master_thesis/perception_artifacts/manifest_raw.parquet"),
    )
    parser.add_argument(
        "--scored-manifest",
        type=Path,
        default=Path("artifacts/manifest_scored.parquet"),
    )
    parser.add_argument(
        "--final-manifest",
        type=Path,
        default=Path("artifacts/manifest_final.parquet"),
    )
    parser.add_argument(
        "--audit-json",
        type=Path,
        default=Path("artifacts/curation_audit.json"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("artifacts/curation_before_vs_after.png"),
    )
    parser.add_argument(
        "--svg",
        action="store_true",
        help="Also save a scalable vector SVG alongside the PNG.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    plot_before_vs_after(
        raw_path=args.raw_manifest,
        scored_path=args.scored_manifest,
        final_path=args.final_manifest,
        audit_path=args.audit_json,
        output_path=args.output,
        save_svg=args.svg,
    )
    print(f"Saved chart to {args.output}")


if __name__ == "__main__":
    main()