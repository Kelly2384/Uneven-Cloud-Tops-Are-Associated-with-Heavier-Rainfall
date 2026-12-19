"""Classify complete tracks by simple two-sided OLS slopes and draw review figures."""

from __future__ import annotations

import argparse
import gc
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from plot_track_sequence import TB_THRESHOLD, draw_event
from cloud_domain import validate_cloud_metadata


VALID_STATUS = {"center", "matched"}
GROUP_ORDER = (
    "cooling_cooling",
    "cooling_warming",
    "stable_stable",
    "warming_warming",
    "other_review",
)


def trend_name(slope: float, threshold: float) -> str:
    if slope <= -threshold:
        return "cooling"
    if slope >= threshold:
        return "warming"
    return "stable"


def candidate_group(pre_trend: str, post_trend: str) -> str:
    direct = {
        ("cooling", "cooling"): "cooling_cooling",
        ("cooling", "warming"): "cooling_warming",
        ("stable", "stable"): "stable_stable",
        ("warming", "warming"): "warming_warming",
    }
    return direct.get((pre_trend, post_trend), "other_review")


def fit_side(group: pd.DataFrame, center: datetime, side: str) -> tuple[float, int, float]:
    valid = group[
        group["status"].isin(VALID_STATUS) & group["tb_mean"].notna()
    ].copy()
    valid["when"] = pd.to_datetime(valid["datetime"], format="%Y%m%d_%H%M")
    valid["hour"] = (valid["when"] - pd.Timestamp(center)).dt.total_seconds() / 3600.0
    if side == "pre":
        valid = valid[valid["hour"] <= 0]
    else:
        valid = valid[valid["hour"] >= 0]
    valid = valid.sort_values("hour")
    if len(valid) < 3 or valid["hour"].nunique() < 3:
        return np.nan, len(valid), 0.0
    span = float(valid["hour"].max() - valid["hour"].min())
    if span < 1.0:
        return np.nan, len(valid), span
    slope = float(np.polyfit(valid["hour"], valid["tb_mean"].astype(float), 1)[0])
    return slope, len(valid), span


def classify(events: pd.DataFrame, tracks: pd.DataFrame, quality: pd.DataFrame,
             threshold: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    eligible = quality[quality["window_quality_pass"].astype(bool)].copy()
    excluded = quality[~quality["window_quality_pass"].astype(bool)].copy()
    event_ids = set(events["track_id"])
    groups = dict(tuple(tracks.groupby("track_id", sort=False)))
    rows = []
    for _, q in eligible.sort_values("track_id").iterrows():
        track_id = q.track_id
        if track_id not in event_ids or track_id not in groups:
            raise ValueError(f"Missing event or tracking rows for {track_id}")
        group = groups[track_id]
        center_rows = group[group["status"].eq("center")]
        if len(center_rows) != 1:
            raise ValueError(f"Expected exactly one center row for {track_id}")
        center = datetime.strptime(str(center_rows.iloc[0].datetime), "%Y%m%d_%H%M")
        pre_slope, pre_points, pre_span = fit_side(group, center, "pre")
        post_slope, post_points, post_span = fit_side(group, center, "post")
        if not (np.isfinite(pre_slope) and np.isfinite(post_slope)):
            raise ValueError(f"Quality-pass track has insufficient slope data: {track_id}")
        pre_trend = trend_name(pre_slope, threshold)
        post_trend = trend_name(post_slope, threshold)
        rows.append({
            "track_id": track_id,
            "candidate_group": candidate_group(pre_trend, post_trend),
            "pre_trend": pre_trend,
            "post_trend": post_trend,
            "pre_slope_k_h": pre_slope,
            "post_slope_k_h": post_slope,
            "threshold_k_h": threshold,
            "pre_points_including_center": pre_points,
            "post_points_including_center": post_points,
            "pre_span_h": pre_span,
            "post_span_h": post_span,
            "n_valid": int(q.n_valid),
            "mcs_n_pixels": int(q.mcs_n_pixels),
            "event_type": q.event_type,
        })
    classified = pd.DataFrame(rows)
    order = {name: i for i, name in enumerate(GROUP_ORDER)}
    classified["_order"] = classified["candidate_group"].map(order)
    classified = classified.sort_values(["_order", "track_id"]).drop(columns="_order")
    return classified, excluded.sort_values("track_id")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--events", required=True, type=Path)
    parser.add_argument("--tracking", required=True, type=Path)
    parser.add_argument("--quality", required=True, type=Path)
    parser.add_argument("--h5", required=True, type=Path)
    parser.add_argument("--h9-dir", required=True, type=Path)
    parser.add_argument("--rc-pixels-dir", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--threshold-k-h", type=float, default=1.0)
    parser.add_argument("--classify-only", action="store_true")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    events = pd.read_csv(args.events, encoding="utf-8-sig")
    tracks = pd.read_csv(args.tracking, encoding="utf-8-sig")
    quality = pd.read_csv(args.quality, encoding="utf-8-sig")
    minimum = int(events["cloud_min_pixels"].iloc[0])
    validate_cloud_metadata(events, TB_THRESHOLD, minimum)

    classified, excluded = classify(events, tracks, quality, args.threshold_k_h)
    classified.to_csv(args.out_dir / "two_sided_slope_classification.csv",
                      index=False, encoding="utf-8-sig")
    excluded.to_csv(args.out_dir / "not_plotted_incomplete_tracks.csv",
                    index=False, encoding="utf-8-sig")
    counts = classified["candidate_group"].value_counts().reindex(GROUP_ORDER, fill_value=0)
    print("CLASSIFICATION", counts.to_dict(), flush=True)
    if args.classify_only:
        return

    event_by_id = events.set_index("track_id", drop=False)
    track_groups = dict(tuple(tracks.groupby("track_id", sort=False)))
    index_rows = []
    total = len(classified)
    for number, row in enumerate(classified.itertuples(index=False), 1):
        folder = args.out_dir / row.candidate_group
        folder.mkdir(exist_ok=True)
        output = folder / f"{row.track_id}.png"
        if not output.exists():
            draw_event(event_by_id.loc[row.track_id], None, track_groups[row.track_id],
                       args.h5, args.h9_dir, output, rc_dir=args.rc_pixels_dir)
        index_rows.append({
            "track_id": row.track_id,
            "candidate_group": row.candidate_group,
            "pre_slope_k_h": row.pre_slope_k_h,
            "post_slope_k_h": row.post_slope_k_h,
            "image": str(output.relative_to(args.out_dir)),
        })
        print(f"FIGURE {number}/{total} {row.candidate_group} {row.track_id}", flush=True)
        gc.collect()
    pd.DataFrame(index_rows).to_csv(args.out_dir / "sample_index.csv",
                                    index=False, encoding="utf-8-sig")
    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "events": str(args.events),
        "tracking": str(args.tracking),
        "quality": str(args.quality),
        "h5": str(args.h5),
        "h9_directory": str(args.h9_dir),
        "rc_pixels_directory": str(args.rc_pixels_dir),
        "threshold_k_h": args.threshold_k_h,
        "method": "ordinary linear regression of tb_mean separately for times <=0 and >=0; center included in both sides",
        "candidate_groups": counts.to_dict(),
        "plotted_tracks": total,
        "incomplete_tracks_not_plotted": len(excluded),
        "figure_annotation": "no automatic class, slope, support or threshold text",
    }
    (args.out_dir / "run_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"DONE {total} figures -> {args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
