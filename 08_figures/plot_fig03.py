"""Render Figure 3 with eight equally sized panels and inclusive echo thresholds."""

import sys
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

COLORS = ("#2878B5", "#F0A13A", "#C83E4D")
TB_LABELS = ("233–243", "243–253", "253–263", "263–273")
SD_LABELS = ("0–2", "2–6", "6–10")
SD_NAMES = ("Low", "Medium", "High")
HEIGHTS = np.arange(0, 10.01, .25)
PPI = 600


def ink(cmap, norm, value):
    red, green, blue, _ = cmap(norm(value))
    return "white" if .299 * red + .587 * green + .114 * blue < .5 else "#222222"


def heatmap(fig, ax, bar, values, counts, title, unit, palette, limits,
            *, left=False, occurrence=False, denominator=None):
    cmap = plt.get_cmap(palette).copy()
    cmap.set_bad("white")
    norm = Normalize(*limits)
    finite = values[np.isfinite(values)]
    assert np.all((finite >= norm.vmin) & (finite <= norm.vmax))
    image = ax.pcolormesh(np.arange(4) - .5, np.arange(5) - .5,
                         np.ma.masked_invalid(values), cmap=cmap, norm=norm)
    ax.set_xlim(-.5, 2.5)
    ax.set_ylim(3.5, -.5)
    ax.set_xticks(range(3), SD_LABELS)
    ax.set_yticks(range(4), TB_LABELS)
    ax.set_xlabel(r"TB$_{\mathrm{sd}}$ (K)", fontsize=12)
    if left:
        ax.set_ylabel(r"TB$_{\mathrm{avg}}$ (K)", fontsize=12)
    else:
        ax.tick_params(axis="y", which="both", left=False, labelleft=False)
    ax.set_title(title, loc="left", fontsize=12.5, pad=7)
    ax.tick_params(labelsize=11)
    ax.set_xticks(np.arange(-.5, 3, 1), minor=True)
    ax.set_yticks(np.arange(-.5, 4, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.1)
    ax.tick_params(which="minor", bottom=False, left=False)
    for t in range(4):
        for s in range(3):
            value = values[t, s]
            if not np.isfinite(value):
                ax.text(s, t, "NA", ha="center", va="center")
                continue
            label = f"{value:.1f}%" if occurrence else f"{value:.2f}"
            if "CAPE" in title:
                label = f"{value:.0f}"
            nlabel = f"n={counts[t, s]:,}"
            if occurrence:
                nlabel = f"n={denominator[t, s]:,}"  # Valid native-radar occurrence denominator.
            color = ink(cmap, norm, value)
            ax.text(s, t - .13, label, ha="center", va="center", fontsize=12, color=color)
            ax.text(s, t + .21, nlabel, ha="center", va="center", fontsize=8.5, color=color)
    cbar = fig.colorbar(image, cax=bar, orientation="horizontal")
    cbar.set_label(unit, fontsize=10.5, labelpad=3)
    cbar.ax.tick_params(labelsize=9.5, length=2.5, pad=2)
    if limits == (3.0, 5.0):
        cbar.set_ticks([3, 3.5, 4, 4.5, 5])
        cbar.set_ticklabels(["3", "3.5", "4", "4.5", "5"])


def main():
    config = parse_study_args()
    product, = config.products("figure3_combined_stats.npz", allow_reference=True)
    output = config.output_dir
    output.mkdir(parents=True, exist_ok=True)
    with np.load(product) as source:
        data = {key: source[key] for key in source.files}
    # Every n label counts the valid samples of the plotted statistic.
    np.testing.assert_array_equal(data["top_n"], data["echo_n"][0])
    assert np.all(data["cape_n"] <= data["selected_n"])
    assert np.all(data["native_valid_n"] <= data["selected_n"])
    assert np.all(data["echo_n"] <= data["native_valid_n"][None, :, :])
    assert np.all(data["native_valid_n"] > 0)
    plt.rcParams.update({
        "font.family": "Arial", "mathtext.fontset": "cm", "font.size": 11,
        "pdf.fonttype": 42, "axes.linewidth": .9,
    })
    width, height = 10.4, 13.1
    panel_width, panel_height = 4.425, 2.20
    lefts = (.90, 5.775)
    bottoms = (10.52, 6.97, 3.42, .74)
    fig = plt.figure(figsize=(width, height), dpi=PPI)
    axes = np.array([[fig.add_axes([x / width, y / height,
                                  panel_width / width, panel_height / height])
                      for x in lefts] for y in bottoms])
    bars = [[fig.add_axes([(x + .25) / width, (y - .60) / height,
                          (panel_width - .50) / width, .12 / height])
             for x in lefts] for y in bottoms[:2]]
    top20 = data["top_med"]
    heatmap(fig, axes[0, 0], bars[0][0], data["cape_med"], data["cape_n"],
            "(a) CAPE", "CAPE (J kg$^{-1}$)", "YlOrRd",
            (float(np.nanmin(data["cape_med"])), float(np.nanmax(data["cape_med"]))), left=True)
    heatmap(fig, axes[0, 1], bars[0][1], top20, data["top_n"],
            "(b) Conditional ≥20-dBZ echo-top height", "Median echo-top height (km)",
            "YlGnBu", (float(np.nanmin(top20)), float(np.nanmax(top20))))
    percent = 100 * data["echo_n"][1] / data["native_valid_n"]
    heatmap(fig, axes[1, 0], bars[1][0], percent, data["echo_n"][1],
            "(c) ≥40-dBZ echo occurrence", "Occurrence (%)", "YlOrRd", (0.0, 10.0),
            left=True, occurrence=True, denominator=data["native_valid_n"])
    heatmap(fig, axes[1, 1], bars[1][1], data["echo_top_quantiles_km"][1, :, :, 1],
            data["echo_n"][1], "(d) Conditional ≥40-dBZ echo-top height",
            "Median echo-top height (km)", "YlGnBu", (3.0, 5.0))

    profiles = (axes[2, 0], axes[2, 1], axes[3, 0], axes[3, 1])
    for t, ax in enumerate(profiles):
        for s in range(3):
            ax.plot(data["med"][t, s], HEIGHTS, color=COLORS[s], linewidth=2.0,
                    label=f"{SD_NAMES[s]} ({SD_LABELS[s]} K)")
        ax.set_xlim(12, 36)
        ax.set_xticks([15, 20, 25, 30, 35])
        ax.set_ylim(0, 10)
        ax.set_yticks(np.arange(0, 11, 2))
        ax.xaxis.set_minor_locator(AutoMinorLocator(5))
        ax.yaxis.set_minor_locator(AutoMinorLocator(2))
        ax.tick_params(which="major", direction="out", length=3.5, width=.7, labelsize=11)
        ax.tick_params(which="minor", direction="out", length=2, width=.5)
        ax.grid(which="major", color="0.70", linestyle="--", linewidth=.65, alpha=.8)
        ax.set_axisbelow(True)
        ax.set_title(f"({chr(ord('e') + t)}) {TB_LABELS[t]} K",
                     loc="left", fontsize=12.5, pad=7)
        if t % 2 == 0:
            ax.set_ylabel("Height (km)", fontsize=12)
        else:
            ax.tick_params(axis="y", which="both", left=False, labelleft=False)
        if t >= 2:
            ax.set_xlabel("Ku-band radar reflectivity (dBZ)", fontsize=12)
    profiles[0].legend(loc="upper right", frameon=False, fontsize=10,
                       handlelength=2.0)
    fig.canvas.draw()
    sizes = np.array([(ax.get_position().width * width, ax.get_position().height * height)
                      for ax in axes.ravel()])
    np.testing.assert_allclose(sizes, np.tile([panel_width, panel_height], (8, 1)),
                               rtol=0, atol=1e-10)
    for extension in ("png", "pdf", "svg"):
        fig.savefig(output / f"fig03.{extension}", dpi=PPI,
                    facecolor="white", bbox_inches="tight", pad_inches=.1)
    plt.close(fig)
    image = output / "fig03.png"
    with Image.open(image) as check:
        assert min(check.info["dpi"]) > 330
        dimensions = check.size
    print("Verified eight equal plotting rectangles:", panel_width, "x", panel_height, "inches")
    print("Saved fig03.png/pdf/svg:", dimensions, flush=True)


if __name__ == "__main__":
    main()
