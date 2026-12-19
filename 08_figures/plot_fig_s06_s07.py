"""Style the verified Figure 3 IQR supplements and replace the high-resolution exports."""

import sys
import csv
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.ticker import AutoMinorLocator
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from study_config import parse_study_args

TB_RANGES = ((233, 243), (243, 253), (253, 263), (263, 273))
SD_RANGES = ((0, 2), (2, 6), (6, 10))
COLORS = ("#2878B5", "#F0A13A", "#C83E4D")
NAMES = ("Low", "Medium", "High")
HEIGHTS = np.arange(0, 10.01, 0.25)
PPI = 600


def read_statistics(config):
    group_path, profile_path, reference = config.products(
        "group_iqr.csv", "profile_iqr.csv", "figure3_combined_stats.npz", allow_reference=True,
    )
    groups = {
        name: {key: np.full((4, 3), np.nan)
               for key in ("p25", "p50", "p75", "iqr", "valid_n", "matched_n")}
        for name in ("CAPE", "echo_top")
    }
    with group_path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 24
    for row in rows:
        t = TB_RANGES.index((int(float(row["tb_avg_low_k"])),
                             int(float(row["tb_avg_high_k"]))))
        s = SD_RANGES.index((int(float(row["tb_sd_low_k"])),
                             int(float(row["tb_sd_high_k"]))))
        for key in groups[row["variable"]]:
            groups[row["variable"]][key][t, s] = float(row[key])
    for group in groups.values():
        np.testing.assert_allclose(group["iqr"], group["p75"] - group["p25"])
        assert np.all(group["p25"] <= group["p50"])
        assert np.all(group["p50"] <= group["p75"])

    profiles = {key: np.full((4, 3, len(HEIGHTS)), np.nan)
                for key in ("p25", "p50", "p75", "valid_n")}
    with profile_path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 4 * 3 * len(HEIGHTS)
    for row in rows:
        t = TB_RANGES.index((int(float(row["tb_avg_low_k"])),
                             int(float(row["tb_avg_high_k"]))))
        s = SD_RANGES.index((int(float(row["tb_sd_low_k"])),
                             int(float(row["tb_sd_high_k"]))))
        h = int(round(float(row["height_km"]) / 0.25))
        assert np.isclose(HEIGHTS[h], float(row["height_km"]))
        for quantile in ("p25", "p50", "p75"):
            profiles[quantile][t, s, h] = float(row[quantile + "_dbz"])
        profiles["valid_n"][t, s, h] = int(row["valid_n"])
    supported = profiles["valid_n"] >= 30
    for quantile in ("p25", "p50", "p75"):
        profiles[quantile][~supported] = np.nan
    assert np.all(profiles["p25"][supported] <= profiles["p50"][supported])
    assert np.all(profiles["p50"][supported] <= profiles["p75"][supported])

    with np.load(reference) as main:
        np.testing.assert_array_equal(groups["CAPE"]["matched_n"], main["selected_n"])
        np.testing.assert_array_equal(groups["echo_top"]["matched_n"], main["selected_n"])
        np.testing.assert_allclose(groups["CAPE"]["p50"], main["cape_med"])
        np.testing.assert_allclose(groups["echo_top"]["p50"], main["top_med"])
        np.testing.assert_array_equal(groups["CAPE"]["valid_n"], main["cape_n"])
        np.testing.assert_array_equal(groups["echo_top"]["valid_n"], main["top_n"])
        for key, original in (("p25", "q25"), ("p50", "med"), ("p75", "q75"),
                              ("valid_n", "height_n")):
            np.testing.assert_allclose(profiles[key], main[original], equal_nan=True)
        radar_n = main["radar_n"].copy()
    return groups, profiles, radar_n


def text_color(cmap, norm, value):
    red, green, blue, _ = cmap(norm(value))
    brightness = 0.299 * red + 0.587 * green + 0.114 * blue
    return "white" if brightness < 0.5 else "#222222"


def save_figure(fig, output_dir, stem):
    for extension in ("png", "pdf"):
        target = output_dir / f"{stem}.{extension}"
        staged = output_dir / f"{stem}.staged.{extension}"
        fig.savefig(staged, dpi=PPI, bbox_inches="tight",
                    pad_inches=0.10, facecolor="white")
        if extension == "png":
            with Image.open(staged) as image:
                assert min(image.info["dpi"]) > 330
                image.verify()
        else:
            assert staged.read_bytes().startswith(b"%PDF-")
        os.replace(staged, target)
    plt.close(fig)


def draw_heatmaps(groups, radar_n, output_dir):
    fig = plt.figure(figsize=(9.6, 4.1), dpi=PPI)
    lefts = (0.105, 0.550)
    width = 0.39
    panels = [fig.add_axes([left, 0.300, width, 0.595]) for left in lefts]
    color_axes = [fig.add_axes([left + 0.025, 0.140, width - 0.05, 0.035])
                  for left in lefts]
    specifications = (
        ("CAPE", "(a) CAPE IQR", "CAPE IQR (J kg$^{-1}$)", "YlOrRd"),
        ("echo_top", "(b) ≥20-dBZ echo-top height IQR", "Echo-top height IQR (km)", "YlGnBu"),
    )
    for index, (ax, color_ax, specification) in enumerate(
            zip(panels, color_axes, specifications, strict=True)):
        key, title, unit, palette = specification
        values = groups[key]["iqr"]
        cmap = plt.get_cmap(palette).copy()
        cmap.set_bad("white")
        norm = Normalize(0, np.nanmax(values))
        image = ax.pcolormesh(np.arange(4) - 0.5, np.arange(5) - 0.5,
                             np.ma.masked_invalid(values), cmap=cmap,
                             norm=norm, shading="flat")
        ax.set_xlim(-0.5, 2.5)
        ax.set_ylim(3.5, -0.5)
        ax.set_xticks(range(3), [f"{low}–{high}" for low, high in SD_RANGES])
        ax.set_yticks(range(4), [f"{low}–{high}" for low, high in TB_RANGES])
        ax.set_xlabel(r"TB$_{\mathrm{sd}}$ (K)", fontsize=13, labelpad=5)
        if index == 0:
            ax.set_ylabel(r"TB$_{\mathrm{avg}}$ (K)", fontsize=13, labelpad=7)
        else:
            ax.tick_params(axis="y", left=False, labelleft=False)
        ax.set_title(title, loc="left", fontsize=12.5, pad=7)
        ax.tick_params(labelsize=12, length=3.5)
        ax.set_xticks(np.arange(-0.5, 3, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, 4, 1), minor=True)
        ax.grid(which="minor", color="white", linewidth=1.2)
        ax.tick_params(which="minor", bottom=False, left=False)
        for t in range(4):
            for s in range(3):
                value = values[t, s]
                n = groups[key]["valid_n"][t, s]
                weak = groups[key]["matched_n"][t, s] < 1000 or radar_n[t, s] < 100
                if n == 0 or not np.isfinite(value):
                    label = "NA"
                    color = "#222222"
                else:
                    label = f"{value:.0f}" if key == "CAPE" else f"{value:.2f}"
                    if weak:
                        label += "*"
                    color = text_color(cmap, norm, value)
                ax.text(s, t, label, ha="center", va="center",
                        fontsize=12.5, color=color)
        cbar = fig.colorbar(image, cax=color_ax, orientation="horizontal")
        cbar.set_label(unit, fontsize=11.5, labelpad=3)
        cbar.ax.tick_params(labelsize=11, length=3, pad=2)
        cbar.outline.set_linewidth(0.8)
    save_figure(fig, output_dir, "fig_s06")


def draw_profiles(profiles, output_dir):
    fig, axes = plt.subplots(4, 3, figsize=(12.2, 10.6), dpi=PPI,
                             sharex=True, sharey=True, layout="constrained")
    fig.get_layout_engine().set(w_pad=0.04, h_pad=0.05, wspace=0.035, hspace=0.05)
    for t, (low, high) in enumerate(TB_RANGES):
        for s, (sd_low, sd_high) in enumerate(SD_RANGES):
            ax = axes[t, s]
            ax.fill_betweenx(HEIGHTS, profiles["p25"][t, s],
                             profiles["p75"][t, s], color=COLORS[s],
                             alpha=0.18, linewidth=0, zorder=2)
            ax.plot(profiles["p50"][t, s], HEIGHTS,
                    color=COLORS[s], linewidth=2.0, zorder=3)
            ax.set_xlim(10, 35)
            ax.set_ylim(0, 10)
            ax.set_xticks(np.arange(10, 36, 5))
            ax.set_yticks(np.arange(0, 11, 2))
            ax.xaxis.set_minor_locator(AutoMinorLocator(5))
            ax.yaxis.set_minor_locator(AutoMinorLocator(2))
            ax.tick_params(which="major", direction="out",
                           length=3.5, width=0.7, labelsize=12)
            ax.tick_params(which="minor", direction="out", length=2, width=0.5)
            ax.grid(which="major", color="0.70", linestyle="--",
                    linewidth=0.65, alpha=0.8)
            ax.set_axisbelow(True)
            if s == 0:
                ax.set_ylabel(r"TB$_{\mathrm{avg}}$" + f" = {low}–{high} K\nHeight (km)",
                              fontsize=12.5, labelpad=7)
            else:
                ax.tick_params(axis="y", which="both", left=False, labelleft=False)
            if t == 0:
                ax.set_title(f"{NAMES[s]} ({sd_low}–{sd_high} K)",
                             fontsize=14, pad=9)
            if not np.any(np.isfinite(profiles["p50"][t, s])):
                ax.text(0.5, 0.5, "Insufficient valid data", ha="center",
                        va="center", transform=ax.transAxes, fontsize=12)
    fig.supxlabel("Ku-band radar reflectivity (dBZ)", fontsize=14)
    save_figure(fig, output_dir, "fig_s07")




def main():
    config = parse_study_args()
    config.output_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "Arial", "mathtext.fontset": "cm", "font.size": 12,
        "pdf.fonttype": 42, "axes.linewidth": 0.9,
    })
    groups, profiles, radar_n = read_statistics(config)
    draw_heatmaps(groups, radar_n, config.output_dir)
    draw_profiles(profiles, config.output_dir)
    print("Verified medians, quantiles and sample counts against main Figure 3.")
    print("Updated PNG and PDF supplements at 600 ppi in", config.output_dir)


if __name__ == "__main__":
    main()
