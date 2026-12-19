"""Full-sample Figure 2: within-footprint TB variability and minimum TB.

Columns compare TB$_{\mathrm{sd}}$ and TB$_{\mathrm{min}}$ at the same TB$_{\mathrm{avg}}$. The top row shows
mean near-surface rain rate; the bottom row shows sample support. All four
panels use the same JJA 2024 East Asia precipitation pixels.
"""

from __future__ import annotations


import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm
import numpy as np


MIN_COUNT = 20
X_EDGES = np.linspace(200, 300, 40)
SD_EDGES = np.linspace(0, 15, 40)
MIN_EDGES = np.arange(180, 302.5, 2.5)


def empty_stats(y_edges):
    shape = (len(X_EDGES) - 1, len(y_edges) - 1)
    return np.zeros(shape, dtype=np.int64), np.zeros(shape, dtype=np.float64)


def add_bins(count, rain_sum, avg, feature, rain, y_edges):
    count += np.histogram2d(avg, feature, bins=(X_EDGES, y_edges))[0].astype(np.int64)
    rain_sum += np.histogram2d(avg, feature, bins=(X_EDGES, y_edges), weights=rain)[0]




def plot(
    sd_count, sd_sum, min_count, min_sum,
    feature_edges=MIN_EDGES, feature_ylabel="TB$_{\mathrm{min}}$ (K)",
    *, output_png, output_svg,
):
    mpl.rcParams.update({"font.family": "Arial", "mathtext.fontset": "cm", "font.size": 17,
                         "axes.linewidth": 0.9, "svg.fonttype": "none"})
    fig, axes = plt.subplots(2, 2, figsize=(12.4, 8.8), dpi=300,
                             sharex="col", layout="constrained")
    rain_bounds = [0, .4, .6, .8, 1, 1.3, 1.5, 1.7, 2, 2.5, 3, 3.5, 4, 5, 6, 8, 10]
    count_bounds = [20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000, 30000]
    rain_cmap = mpl.colormaps["GnBu"].resampled(len(rain_bounds) - 1)
    rain_cmap.set_bad("white")
    rain_cmap.set_over("#08306b")
    count_cmap = mpl.colormaps["PuBu"].resampled(len(count_bounds) - 1)
    count_cmap.set_bad("white")
    count_cmap.set_over("#023858")
    count_norm = BoundaryNorm(count_bounds, count_cmap.N)
    rain_norm = BoundaryNorm(rain_bounds, rain_cmap.N)
    count_mesh = rain_mesh = None
    for col, (edges, counts, sums, ylabel) in enumerate((
        (SD_EDGES, sd_count, sd_sum, "TB$_{\mathrm{sd}}$ (K)"),
        (feature_edges, min_count, min_sum, feature_ylabel),
    )):
        supported = counts >= MIN_COUNT
        mean = np.divide(sums, counts, out=np.full(counts.shape, np.nan), where=counts > 0)
        rain_mesh = axes[0, col].pcolormesh(
            X_EDGES, edges, np.ma.masked_where(~supported, mean).T,
            cmap=rain_cmap, norm=rain_norm, shading="flat")
        count_mesh = axes[1, col].pcolormesh(
            X_EDGES, edges, np.ma.masked_where(~supported, counts).T,
            cmap=count_cmap, norm=count_norm, shading="flat")
        for row in range(2):
            ax = axes[row, col]
            ax.set_xlim(200, 300)
            ax.set_ylim(edges[0], edges[-1])
            ax.set_ylabel(ylabel)
            ax.tick_params(direction="out", length=3.5)
        axes[1, col].set_xlabel("TB$_{\mathrm{avg}}$ (K)")
    for ax, label in zip(axes.flat, ("(a)", "(b)", "(c)", "(d)")):
        ax.set_title(label, loc="left", pad=5)
    cb_rain = fig.colorbar(rain_mesh, ax=axes[0, :], shrink=.88, pad=.02,
                           extend="max", spacing="uniform")
    cb_rain.set_label("Mean near-surface rain rate (mm h$^{-1}$)")
    cb_rain.set_ticks([0, .6, 1, 1.5, 2, 3, 4, 6, 10])
    cb_rain.set_ticklabels(["0.0", "0.6", "1.0", "1.5", "2.0", "3.0", "4.0", "6.0", "10.0"])
    cb_count = fig.colorbar(count_mesh, ax=axes[1, :], shrink=.88, pad=.02,
                            extend="max", spacing="uniform")
    cb_count.set_label("Precipitation pixels per bin")
    cb_count.set_ticks([20, 100, 500, 2000, 10000, 30000])
    cb_count.set_ticklabels(["20", "100", "500", "2,000", "10,000", "30,000"])
    fig.savefig(output_png, dpi=300, facecolor="white")
    fig.savefig(output_svg, facecolor="white")
    plt.close(fig)
