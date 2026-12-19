"""Recompute and plot three environmental heatmaps with the current Figure 3 groups.

Read-only inputs: monthly PMR-MERSI clean matches and ERA5 NetCDFs.
Example: python 08_figures/plot_fig_s05.py --data-root /path/to/study_data
Use --plot-only to redraw the saved, validated statistics without raw-data reads.
Dependencies: numpy, matplotlib, h5py, netCDF4, pillow.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.ticker import MaxNLocator
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "06_environment"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from study_config import add_study_args, config_from_args

from calculate_environment import (
    PPI, SD_LABELS, TB_LABELS, VARIABLES, compute,
)


def ink(cmap, norm, value):
    red, green, blue, _ = cmap(norm(value))
    return 'white' if .299*red + .587*green + .114*blue < .5 else '#222222'


def plot(product, output):
    with np.load(product) as data:
        medians, counts = data['quantiles'][...,1], data['valid_n']
    plt.rcParams.update({'font.family':'Arial', 'mathtext.fontset':'cm', 'font.size':11,
                         'pdf.fonttype':42, 'axes.linewidth':.9})
    width, height = 15.3, 4.2
    panel_width, panel_height = 4.425, 2.20
    lefts, bottom = (.90, 5.775, 10.65), 1.28
    specs = [(1, '(a) 850\u2013500-hPa wind shear', r'Median wind shear (m s$^{-1}$)', 'Blues', (5.0, 9.5), np.arange(5.0, 9.51, .5)),
             (2, '(b) 850\u2013500-hPa temperature difference', 'Median temperature difference (K)', 'OrRd', (21.5, 23.5), np.arange(21.5, 23.51, .5)),
             (3, '(c) 850-hPa specific humidity', r'Median specific humidity (g kg$^{-1}$)', 'YlGn', (11.4, 13.8), np.arange(11.4, 13.81, .4))]
    fig = plt.figure(figsize=(width,height), dpi=PPI)
    axes = []
    scale_details = []
    for col, (j,title,unit,palette,limits,ticks) in enumerate(specs):
        x = lefts[col]
        ax = fig.add_axes([x/width, bottom/height, panel_width/width, panel_height/height])
        bar = fig.add_axes([(x+.25)/width, (bottom-.60)/height, (panel_width-.50)/width, .12/height])
        axes.append(ax)
        values = medians[j]
        finite = values[np.isfinite(values)]
        # Independent linear scales retain every group median without clipping.
        assert len(finite) and np.all((finite >= limits[0]) & (finite <= limits[1]))
        norm = Normalize(*limits)
        cmap = plt.get_cmap(palette).copy()
        cmap.set_bad('white')
        image = ax.pcolormesh(np.arange(4)-.5, np.arange(5)-.5,
                              np.ma.masked_invalid(values), cmap=cmap, norm=norm)
        ax.set_xlim(-.5,2.5)
        ax.set_ylim(3.5,-.5)
        ax.set_xticks(range(3),SD_LABELS)
        ax.set_yticks(range(4),TB_LABELS)
        ax.set_xlabel(r'TB$_{\mathrm{sd}}$ (K)',fontsize=12)
        if col == 0:
            ax.set_ylabel(r'TB$_{\mathrm{avg}}$ (K)',fontsize=12)
        else:
            ax.tick_params(axis='y',which='both',left=False,labelleft=False)
        ax.set_title(title,loc='left',fontsize=12.5,pad=7)
        ax.tick_params(labelsize=11)
        ax.set_xticks(np.arange(-.5,3,1),minor=True)
        ax.set_yticks(np.arange(-.5,4,1),minor=True)
        ax.grid(which='minor',color='white',linewidth=1.1)
        ax.tick_params(which='minor',bottom=False,left=False)
        for t in range(4):
            for s in range(3):
                v = values[t,s]
                if not np.isfinite(v):
                    ax.text(s,t,'NA',ha='center',va='center')
                    continue
                color = ink(cmap,norm,v)
                ax.text(s,t-.13,f'{v:.2f}',ha='center',va='center',fontsize=12,color=color)
                ax.text(s,t+.21,f'n={counts[j,t,s]:,}',ha='center',va='center',fontsize=8.5,color=color)
        cbar = fig.colorbar(image,cax=bar,orientation='horizontal')
        cbar.set_label(unit,fontsize=10.5,labelpad=3)
        cbar.ax.tick_params(labelsize=9.5,length=2.5,pad=2)
        cbar.set_ticks(ticks)
        cbar.set_ticklabels([f'{tick:g}' for tick in ticks])
        scale_details.append(dict(variable=VARIABLES[j], palette=palette, minimum=limits[0], maximum=limits[1], ticks=ticks.tolist(), data_minimum=float(finite.min()), data_maximum=float(finite.max()), normalization='linear', clipped_groups=0))
    fig.canvas.draw()
    sizes = [(ax.get_position().width*width,ax.get_position().height*height) for ax in axes]
    np.testing.assert_allclose(sizes,np.tile([4.425,2.20],(3,1)),rtol=0,atol=1e-10)
    for extension in ('png','pdf','svg'):
        fig.savefig(output/f'fig_s05.{extension}',dpi=PPI,facecolor='white',
                    bbox_inches='tight',pad_inches=.1)
    plt.close(fig)
    with Image.open(output/'fig_s05.png') as im:
        assert min(im.info['dpi']) > 330
        preview=im.copy()
        preview.thumbnail((1800,900))
        preview.save(output/'fig_s05_preview.png')
        print('Saved',im.size,'pixels at',im.info['dpi'],'ppi',flush=True)
    (output/'fig_s05_validation.json').write_text(json.dumps(dict(
        ppi=PPI, panel_size_inches=[panel_width,panel_height], scales=scale_details),indent=2),encoding='utf-8')
    caption = ('Environmental conditions across cloud-top brightness-temperature groups. '
               'Heatmap colors and cell values show median (a) 850-500-hPa wind shear (m s^-1), '
               '(b) 850-500-hPa temperature difference (K), and (c) 850-hPa specific humidity '
               '(g kg^-1) for each TB_avg and TB_sd group. Small numbers give the valid pixel '
               'count for each variable. The grouping and ERA5 interpolation follow Figure 3. '
               'Medians are computed directly from all finite matched-pixel samples within each group.\n')
    (output/'fig_s05_caption.txt').write_text(caption,encoding='ascii')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    add_study_args(parser)
    parser.add_argument('--plot-only',action='store_true')
    args = parser.parse_args()
    config = config_from_args(parser, args)
    if not args.plot_only:
        compute(config)
    product, = config.products("environmental_statistics.npz", allow_reference=args.plot_only)
    config.output_dir.mkdir(parents=True, exist_ok=True)
    plot(product, config.output_dir)

if __name__ == '__main__':
    main()
