"""Redraw Figure 1 with only the numerical color-class boundaries changed.

All plotting code, colormaps, marker sizes, outlines, colorbar construction,
layout, and typography come directly from the original case template.
"""

from __future__ import annotations

from pathlib import Path

import h5py
import matplotlib.patheffects as path_effects
import matplotlib.pyplot as plt
import numpy as np


WORKSPACE = Path(__file__).resolve().parent
PMR_FILENAME = "FY3G_PMR--_ORBD_L2_KuR_MLT_NUL_20240616_1913_5000M_V0.HDF"
EXTENT = (110.00, 110.50, 25.15, 25.65)


# Only the numerical color classes and their displayed temperature ticks differ
# from the original plotting code.  The number of intervals remains nine for
# rainfall and eleven for temperature, so the original colormap sampling,
# scatter styling, and colorbar construction are preserved.
RAIN_BOUNDS = [0, 0.2, 0.4, 0.8, 1.5, 3, 5, 7, 9, 50]
TB_BOUNDS = [195, 200, 205, 210, 215, 225, 235, 237.5, 240, 245, 255, 270]
TB_TICKS = [195, 205, 215, 235, 240, 255, 270]

POINTS = {
    "A": {
        "lon": 110.37551879882812,
        "lat": 25.48358726501465,
        "color": "#ff2d9a",
        "offset": (17, 18),
    },
    "B": {
        "lon": 110.19993591308594,
        "lat": 25.453012466430664,
        "color": "#ffd60a",
        "offset": (17, -25),
    },
}


def find_mersi_granule(mersi_dir) -> tuple[Path, Path]:
    matches: list[Path] = []
    for geo_path in sorted(mersi_dir.glob("FY3G_MERSI_GRAN_L1_20240616_*_GEOHK_V1.HDF")):
        with h5py.File(geo_path, "r") as source:
            lat = source["Geolocation/Latitude"][:]
            lon = source["Geolocation/Longitude"][:]
        inside = (
            np.isfinite(lat)
            & np.isfinite(lon)
            & (lon >= EXTENT[0])
            & (lon <= EXTENT[1])
            & (lat >= EXTENT[2])
            & (lat <= EXTENT[3])
        )
        if np.any(inside):
            matches.append(geo_path)
    if len(matches) != 1:
        raise RuntimeError(f"Expected one MERSI GEOHK granule, found {matches}")
    geo_path = matches[0]
    mersi_path = geo_path.with_name(geo_path.name.replace("GEOHK", "0500M"))
    if not mersi_path.exists():
        raise FileNotFoundError(mersi_path)
    return geo_path, mersi_path


def add_ab_markers(axes) -> None:
    for axis in axes:
        for label, point in POINTS.items():
            x, y = point["lon"], point["lat"]
            color = point["color"]
            axis.scatter(
                [x], [y], s=1320, facecolors="none", edgecolors="#111827",
                linewidths=6.0, zorder=20,
            )
            axis.scatter(
                [x], [y], s=1320, facecolors="none", edgecolors=color,
                linewidths=3.0, zorder=21,
            )
            annotation = axis.annotate(
                label,
                xy=(x, y),
                xytext=point["offset"],
                textcoords="offset points",
                fontsize=17,
                fontweight="bold",
                color=color,
                zorder=22,
            )
            annotation.set_path_effects(
                [path_effects.withStroke(linewidth=3.2, foreground="#111827")]
            )
