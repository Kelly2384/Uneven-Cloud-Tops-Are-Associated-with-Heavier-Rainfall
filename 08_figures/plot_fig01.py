"""Draw the selected Figure 1 case with a fifth, TB$_{\mathrm{min}}$, panel."""

from __future__ import annotations

import os
import argparse
import sys
from pathlib import Path

from matplotlib.colors import BoundaryNorm, ListedColormap
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "03_case_study"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from study_config import add_study_args, config_from_args

from case_style import (
    RAIN_BOUNDS,
    RAIN_TICKS,
    TB_CMAP,
    replace_rain_colorbar,
)
from case_inputs import PMR_FILENAME, WORKSPACE, add_ab_markers, find_mersi_granule


# The minimum uses temperature class boundaries and the BoundaryNorm approach
# of the other panels. Its palette follows TB_SD.
TB_MIN_BOUNDS = [0, 2.5, 5, 7.5, 10, 12.5, 15, 17.5, 20, 22.5, 25, 27.5, 30]
TB_MIN_TICKS = [0, 5, 10, 15, 20, 25, 30]


def replace_once(source: str, old: str, new: str) -> str:
    if source.count(old) != 1:
        raise RuntimeError(f"Expected one occurrence of: {old}")
    return source.replace(old, new, 1)


def main(bottom_aligned_left: bool = False) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_study_args(parser, select_months=False)
    parser.add_argument("--pmr-file", type=Path)
    parser.add_argument("--mersi-dir", type=Path)
    args = parser.parse_args()
    config = config_from_args(parser, args)
    pmr_path = args.pmr_file or Path(os.environ.get("FIG01_PMR") or
                                     config.data_root / "PMR" / "240616" / PMR_FILENAME)
    mersi_dir = args.mersi_dir or Path(os.environ.get("FIG01_MERSI_DIR") or
                                       config.data_root / "MERSI" / "240616")
    if not pmr_path.is_file():
        raise FileNotFoundError(pmr_path)
    geo_path, mersi_path = find_mersi_granule(mersi_dir)

    source_path = WORKSPACE / "case_template.py"
    source = source_path.read_text(encoding="utf-8")
    replacements = {
        'path_pmr = ".../FY3G_PMR--_ORBD_L2_KuR_MLT_NUL_20240726_0233_5000M_V0.HDF"':
            f'path_pmr = {str(pmr_path)!r}',
        'path_mersi=".../FY3G_MERSI_GRAN_L1_20240726_0235_0500M_V1.HDF"':
            f'path_mersi={str(mersi_path)!r}',
        'path_mersi_g=".../FY3G_MERSI_GRAN_L1_20240726_0235_GEOHK_V1.HDF"':
            f'path_mersi_g={str(geo_path)!r}',
        'extent=[71.3,71.8,48.5,49]': 'extent=[110.00,110.50,25.15,25.65]',
        '[71.3,71.8]': '[110.00,110.50]',
        '[48.5,49]': '[25.15,25.65]',
        'bounds = [0, 0.1, 0.2, 0.4,0.6,0.8, 1, 2, 4, 6]':
            f'bounds = {RAIN_BOUNDS!r}',
    }
    for old, new in replacements.items():
        if old not in source:
            raise RuntimeError(f"Expected original-code fragment not found: {old}")
        source = source.replace(old, new)

    for old, new in (
        ("norm = BoundaryNorm(bounds, ncolors=cmap1.N)",
         "norm = BoundaryNorm(bounds, ncolors=tb_cmap.N)"),
        ("cmap=cmap1,norm=norm", "cmap=tb_cmap,norm=norm"),
        ("       cmap=cmap1,\n       norm=norm,",
         "       cmap=tb_cmap,\n       norm=norm,"),
    ):
        if old not in source:
            raise RuntimeError(f"Expected original-code fragment not found: {old}")
        source = source.replace(old, new, 1)
    source = replace_rain_colorbar(source)
    if source.count("\nplt.savefig(\n") != 1:
        raise RuntimeError("Expected original Figure 1 save block")
    source = source.split("\nplt.savefig(\n", 1)[0]

    # Keep the existing panel content while arranging a–c above d–e.
    source = replace_once(
        source,
        "fig = plt.figure(figsize=(12,12),dpi=300,constrained_layout=True)",
        "fig = plt.figure(figsize=(18,12),dpi=300,constrained_layout=True)\n"
        "grid = fig.add_gridspec(2, 6)",
    )
    lower_left = "grid[1, 0:2]" if bottom_aligned_left else "grid[1, 1:3]"
    positions = {
        "fig.add_subplot(2, 2, 1, projection=proj)":
            "fig.add_subplot(grid[0, 0:2], projection=proj)",
        "fig.add_subplot(2,2,2, projection=proj)":
            "fig.add_subplot(grid[0, 2:4], projection=proj)",
        "fig.add_subplot(2, 2, 3, projection=proj)":
            "fig.add_subplot(grid[0, 4:6], projection=proj)",
        "fig.add_subplot(2,2,4, projection=proj)":
            f"fig.add_subplot({lower_left}, projection=proj)",
    }
    for old, new in positions.items():
        source = replace_once(source, old, new)

    # Use the same valid subpixels already gathered for TB$_{\mathrm{avg}}$ and TB_SD.
    source = replace_once(
        source,
        "    tb_range = np.full(len(tb_list), np.nan)",
        "    tb_min = np.full(len(tb_list), np.nan)\n"
        "    tb_range = np.full(len(tb_list), np.nan)",
    )
    source = replace_once(
        source,
        "            tb_range[i] = np.nanmax(arr) - np.nanmin(arr)",
        "            tb_min[i] = np.nanmin(arr)\n"
        "            tb_range[i] = np.nanmax(arr) - tb_min[i]",
    )
    source = replace_once(
        source,
        "    return tb_mean,tb_std,idx,tb_range",
        "    return tb_mean,tb_std,idx,tb_range,tb_min",
    )
    source = replace_once(
        source,
        "tb_mean,tb_std,idx,tb_range=data_weighted_average(",
        "tb_mean,tb_std,idx,tb_range,tb_min=data_weighted_average(",
    )
    source = replace_once(
        source,
        "tb_std2=tb_std[mask]",
        "tb_std2=tb_std[mask]\ntb_min2=tb_min[mask]",
    )

    namespace = {
        "__name__": "__main__",
        "tb_cmap": TB_CMAP,
        "rain_ticks": RAIN_TICKS,
    }
    exec(compile(source, str(source_path), "exec"), namespace)

    fig = namespace["fig"]
    proj = namespace["proj"]
    extent = namespace["extent"]
    lower_middle = slice(2, 4) if bottom_aligned_left else slice(3, 5)
    ax5 = fig.add_subplot(namespace["grid"][1, lower_middle], projection=proj)
    ax5.set_extent(extent)
    ax5.set_title("(e) $\Delta TB_{\mathrm{cold}}$", loc="left")
    ax5.set_xticks(namespace["ax4"].get_xticks())
    ax5.set_yticks(namespace["ax4"].get_yticks())
    ax5.xaxis.set_major_formatter(namespace["ax4"].xaxis.get_major_formatter())
    ax5.yaxis.set_major_formatter(namespace["ax4"].yaxis.get_major_formatter())
    ax5.minorticks_on()

    # Keep the panel-d color family, placing yellow near 10 K.
    import numpy as np
    palette = namespace["cmap1"]
    positions = np.interp(np.linspace(0, 1, 12),
                          [0, 1/3, 2/3, 1], [0, 0.57, 0.80, 1])
    gap_cmap = ListedColormap(palette(positions), name="gap_early_yellow")
    scatter = ax5.scatter(
        namespace["lon2"], namespace["lat2"], c=namespace["tb_mean2"] - namespace["tb_min2"],
        s=940, cmap=gap_cmap,
        norm=BoundaryNorm(TB_MIN_BOUNDS, ncolors=gap_cmap.N),
        transform=proj, rasterized=True,
    )
    colorbar = fig.colorbar(
        scatter, ax=ax5, orientation="horizontal", shrink=0.9,
        boundaries=TB_MIN_BOUNDS, ticks=TB_MIN_TICKS, spacing="proportional", pad=0.05, aspect=20,
    )
    ticklabels = [str(value) for value in TB_MIN_TICKS]
    colorbar.set_label("K")
    colorbar.set_ticklabels(ticklabels)
    colorbar.ax.tick_params(which="minor", bottom=False, top=False)

    add_ab_markers([namespace[name] for name in ("ax3", "ax2", "ax1", "ax4")] + [ax5])
    stem = "fig01" if bottom_aligned_left else "fig01_alternate"
    config.output_dir.mkdir(parents=True, exist_ok=True)
    output_svg = config.output_dir / f"{stem}.svg"
    output_png = config.output_dir / f"{stem}.png"
    fig.savefig(output_svg, dpi=300, format="svg", bbox_inches="tight")
    fig.savefig(output_png, dpi=300, format="png", bbox_inches="tight")
    plt.close(fig)
    print(output_svg)
    print(output_png)


if __name__ == "__main__":
    main(bottom_aligned_left=True)
