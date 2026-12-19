"""Create the preferred hybrid Figure 1 preview.

Panel (a) keeps the original precipitation colormap while extending the class
boundaries through 10, 20, and 30 mm h-1. Panels (b) and (c) use the selected
high-contrast temperature palette. All scatter geometry, outlines, layout,
typography, and panel (d) remain inherited from the original case-study code.
"""

from __future__ import annotations

from matplotlib.colors import ListedColormap
RAIN_BOUNDS = [0, 0.5, 1, 2, 5, 10, 15, 20, 30, 60]
RAIN_TICKS = RAIN_BOUNDS

TB_COLORS = [
    "#313695", "#4575b4", "#74add1", "#abd9e9", "#ffffbf",
    "#fee090", "#fdae61", "#f46d43", "#d73027", "#b2182b",
    "#67001f",
]
TB_CMAP = ListedColormap(TB_COLORS, name="tb_high_contrast")


def replace_rain_colorbar(source: str) -> str:
    start = source.index("cbar=fig.colorbar(sc3")
    end = source.index("#------------------------------------------------------------------------------", start)
    block = source[start:end]
    expected_ticks = "boundaries=bounds, ticks=bounds,"
    expected_labels = "ticklabels = [str(t) for t in bounds]"
    if expected_ticks not in block or expected_labels not in block:
        raise RuntimeError("Expected original rain colorbar block was not found")
    block = block.replace(expected_ticks, "boundaries=bounds, ticks=rain_ticks,")
    block = block.replace(expected_labels, "ticklabels = [str(t) for t in rain_ticks]")
    return source[:start] + block + source[end:]
