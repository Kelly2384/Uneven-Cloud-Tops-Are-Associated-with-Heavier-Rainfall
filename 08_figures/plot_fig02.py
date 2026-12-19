"""Figure 2 variant comparing TB_SD with TB$_{\mathrm{avg}}$ minus TB$_{\mathrm{min}}$."""

from __future__ import annotations

import sys
from pathlib import Path
import json

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from study_config import parse_study_args

from figure2_binning import (
    MIN_COUNT, SD_EDGES, X_EDGES, add_bins, empty_stats, plot,
)


GAP_EDGES = np.linspace(0, 60, 40)
def main() -> None:
    config = parse_study_args()
    config.output_dir.mkdir(parents=True, exist_ok=True)
    out_png = config.output_dir / "fig02.png"
    out_svg = config.output_dir / "fig02.svg"
    out_json = config.output_dir / "fig02.json"
    sd_count, sd_sum = empty_stats(SD_EDGES)
    gap_count, gap_sum = empty_stats(GAP_EDGES)
    monthly = {}
    excluded_sd_above = 0
    excluded_gap_above = 0
    for month in config.months:
        path = config.matched_file(month)
        total = 0
        with h5py.File(path, "r") as source:
            for group in source.values():
                lon = np.asarray(group["lon"][:])
                lat = np.asarray(group["lat"][:])
                avg = np.asarray(group["tb_mean"][:])
                sd = np.asarray(group["tb_std"][:])
                minimum = np.asarray(group["tb_min"][:])
                rain = np.asarray(group["precip_near_surface"][:])
                valid = (
                    np.isfinite(lon) & np.isfinite(lat) & np.isfinite(avg)
                    & np.isfinite(sd) & np.isfinite(minimum) & np.isfinite(rain)
                    & (lon >= 90) & (lon <= 150) & (lat >= 10) & (lat <= 50)
                    & (rain > 0.1)
                )
                if not valid.any():
                    continue
                avg, sd, minimum, rain = (
                    values[valid] for values in (avg, sd, minimum, rain)
                )
                gap = avg - minimum
                total += len(avg)
                in_x = (avg >= X_EDGES[0]) & (avg <= X_EDGES[-1])
                excluded_sd_above += int(np.sum(in_x & (sd > SD_EDGES[-1])))
                excluded_gap_above += int(np.sum(in_x & (gap > GAP_EDGES[-1])))
                add_bins(sd_count, sd_sum, avg, sd, rain, SD_EDGES)
                add_bins(gap_count, gap_sum, avg, gap, rain, GAP_EDGES)
        monthly[month] = total
        print(f"{month}: {total:,} valid precipitation pixels", flush=True)

    plot(
        sd_count, sd_sum, gap_count, gap_sum,
        feature_edges=GAP_EDGES,
        feature_ylabel="$\Delta TB_{\mathrm{cold}}$ (K)",
        output_png=out_png, output_svg=out_svg,
    )
    audit = {
        "months": list(config.months),
        "domain": "90–150 E, 10–50 N",
        "rain_filter_mm_h": "> 0.1",
        "monthly_valid_pixels": monthly,
        "minimum_count_per_displayed_bin": MIN_COUNT,
        "tb_avg_edges_k": X_EDGES.tolist(),
        "tb_sd_edges_k": SD_EDGES.tolist(),
        "tb_avg_minus_tb_min_edges_k": GAP_EDGES.tolist(),
        "tb_sd_in_range_pixels": int(sd_count.sum()),
        "tb_avg_minus_tb_min_in_range_pixels": int(gap_count.sum()),
        "tb_sd_displayed_bins": int(np.sum(sd_count >= MIN_COUNT)),
        "tb_avg_minus_tb_min_displayed_bins": int(np.sum(gap_count >= MIN_COUNT)),
        "tb_sd_above_display_range_within_avg_range": excluded_sd_above,
        "tb_avg_minus_tb_min_above_display_range_within_avg_range": excluded_gap_above,
        "png": out_png.name,
        "svg": out_svg.name,
    }
    out_json.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps(audit, indent=2), flush=True)


if __name__ == "__main__":
    main()
