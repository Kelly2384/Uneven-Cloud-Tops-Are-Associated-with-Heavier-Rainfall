"""Plot the cold-end TB contrast on Figure 2's TB$_{\mathrm{avg}}$–TB$_{\mathrm{sd}}$ grid."""

from __future__ import annotations

import sys
import csv
import json
from pathlib import Path

import h5py
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from study_config import parse_study_args

from figure2_binning import X_EDGES, SD_EDGES, MIN_COUNT


STEM = "fig_s01"
GAP_BOUNDS = [0, 2, 4, 6, 8, 10, 12, 14, 16, 20, 24, 28, 32, 36, 40]


def read_stats(config):
    shape = (len(X_EDGES) - 1, len(SD_EDGES) - 1)
    count = np.zeros(shape, dtype=np.int64)
    gap_sum = np.zeros(shape, dtype=np.float64)
    monthly = {}
    for month in config.months:
        valid_pixels = 0
        with h5py.File(config.matched_file(month), "r") as source:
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
                    & (rain > .1)
                )
                if not valid.any():
                    continue
                avg, sd, minimum = (v[valid] for v in (avg, sd, minimum))
                valid_pixels += len(avg)
                count += np.histogram2d(avg, sd, bins=(X_EDGES, SD_EDGES))[0].astype(np.int64)
                gap_sum += np.histogram2d(
                    avg, sd, bins=(X_EDGES, SD_EDGES), weights=avg - minimum
                )[0]
        monthly[month] = valid_pixels
        print(f"{month}: {valid_pixels:,} valid precipitation pixels", flush=True)
    return count, gap_sum, monthly


def plot(count, gap_sum, output):
    mpl.rcParams.update({
        "font.family": "Arial", "mathtext.fontset": "cm", "font.size": 17,
        "axes.linewidth": .9, "svg.fonttype": "none",
    })
    supported = count >= MIN_COUNT
    mean_gap = np.divide(
        gap_sum, count, out=np.full(count.shape, np.nan), where=count > 0
    )
    fig, ax = plt.subplots(figsize=(7.6, 5.5), dpi=300, layout="constrained")
    bounds = GAP_BOUNDS
    gap_cmap = mpl.colormaps["GnBu"].resampled(len(bounds) - 1)
    gap_cmap.set_bad("white")
    gap_cmap.set_over("#08306b")
    gap_mesh = ax.pcolormesh(
        X_EDGES, SD_EDGES, np.ma.masked_where(~supported, mean_gap).T,
        cmap=gap_cmap, norm=BoundaryNorm(bounds, gap_cmap.N), shading="flat"
    )
    ax.set_xlim(X_EDGES[0], X_EDGES[-1])
    ax.set_ylim(SD_EDGES[0], SD_EDGES[-1])
    ax.set_xlabel("TB$_{\mathrm{avg}}$ (K)")
    ax.set_ylabel("TB$_{\mathrm{sd}}$ (K)")
    ax.tick_params(direction="out", length=3.5)
    cb_gap = fig.colorbar(
        gap_mesh, ax=ax, shrink=.88, pad=.02, extend="max",
        boundaries=bounds, spacing="uniform"
    )
    cb_gap.set_label("Mean $\Delta TB_{\mathrm{cold}}$ (K)")
    cb_gap.set_ticks([0, 4, 8, 12, 16, 24, 32, 40])
    # Match the 600 dpi submission export for this supplementary figure.
    fig.savefig(output / f"{STEM}.png", dpi=600, facecolor="white")
    fig.savefig(output / f"{STEM}.svg", facecolor="white")
    plt.close(fig)
    return mean_gap


def main():
    config = parse_study_args()
    output = config.output_dir
    output.mkdir(parents=True, exist_ok=True)
    count, gap_sum, monthly = read_stats(config)
    mean_gap = plot(count, gap_sum, output)
    with (output / f"{STEM}.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("tb_avg_left_k", "tb_avg_right_k", "tb_sd_left_k",
                         "tb_sd_right_k", "n", "mean_tb_avg_minus_min_k", "displayed"))
        for i in range(count.shape[0]):
            for j in range(count.shape[1]):
                writer.writerow((X_EDGES[i], X_EDGES[i+1], SD_EDGES[j],
                                 SD_EDGES[j+1], count[i, j], mean_gap[i, j],
                                 bool(count[i, j] >= MIN_COUNT)))
    audit = {
        "months": list(config.months),
        "sample": f"{config.period}, 90–150 E, 10–50 N, rain > 0.1 mm/h",
        "monthly_valid_pixels": monthly,
        "tb_avg_edges_k": X_EDGES.tolist(), "tb_sd_edges_k": SD_EDGES.tolist(),
        "minimum_count_per_displayed_bin": MIN_COUNT,
        "tb_avg_minus_min_color_boundaries_k": GAP_BOUNDS,
        "in_range_pixels": int(count.sum()),
        "displayed_bins": int(np.sum(count >= MIN_COUNT)),
        "displayed_mean_tb_avg_minus_min_range_k": [
            float(np.min(mean_gap[count >= MIN_COUNT])),
            float(np.max(mean_gap[count >= MIN_COUNT])),
        ],
        "png": f"{STEM}.png",
        "svg": f"{STEM}.svg",
        "csv": f"{STEM}.csv",
    }
    (output / f"{STEM}.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(audit, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
