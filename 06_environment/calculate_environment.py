"""Collocate ERA5 fields and summarize the groups used in Figure S5."""

from __future__ import annotations

import sys
import csv
from datetime import datetime, timezone
import json
from pathlib import Path

import h5py
import numpy as np
from netCDF4 import Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from study_config import parse_study_args

TB_EDGES = np.array([233., 243., 253., 263., 273.])
SD_EDGES = np.array([0., 2., 6., 10.])
TB_LABELS = ('233\u2013243', '243\u2013253', '253\u2013263', '263\u2013273')
SD_LABELS = ('0\u20132', '2\u20136', '6\u201310')
VARIABLES = ('cape_j_kg', 'shear_850_500_m_s', 'delta_t_850_500_k', 'q850_g_kg')
PPI = 600


def grid_slices(ds):
    lat, lon = np.asarray(ds['latitude'][:]), np.asarray(ds['longitude'][:])
    yi = np.flatnonzero((lat >= 9.5) & (lat <= 50.5))
    xi = np.flatnonzero((lon >= 89.5) & (lon <= 150.5))
    if len(yi) != 165 or len(xi) != 245:
        raise RuntimeError('Unexpected ERA5 grid coverage or spacing')
    ys, xs = slice(int(yi[0]), int(yi[-1])+1), slice(int(xi[0]), int(xi[-1])+1)
    return ys, xs, lat[ys], lon[xs]


def bilinear(field, lat_grid, lon_grid, lat, lon):
    if lat_grid[0] > lat_grid[-1]:
        lat_grid, field = lat_grid[::-1], field[::-1, :]
    iy = np.clip(np.searchsorted(lat_grid, lat)-1, 0, len(lat_grid)-2)
    ix = np.clip(np.searchsorted(lon_grid, lon)-1, 0, len(lon_grid)-2)
    wy = (lat-lat_grid[iy]) / (lat_grid[iy+1]-lat_grid[iy])
    wx = (lon-lon_grid[ix]) / (lon_grid[ix+1]-lon_grid[ix])
    return ((1-wy)*(1-wx)*field[iy, ix] + (1-wy)*wx*field[iy, ix+1]
            + wy*(1-wx)*field[iy+1, ix] + wy*wx*field[iy+1, ix+1])


def time_pair(times, stamp):
    hi = int(np.searchsorted(times, stamp, side='right'))
    if hi == 0 or hi >= len(times) or int(times[hi]-times[hi-1]) != 3600:
        return None
    lo = hi-1
    return lo, hi, float((stamp-times[lo])/3600.)


def matched_ids(group):
    lat, lon = group['lat'][:], group['lon'][:]
    tb, sd, rain = group['tb_mean'][:], group['tb_std'][:], group['precip_near_surface'][:]
    keep = ((lat >= 10) & (lat <= 50) & (lon >= 90) & (lon <= 150)
            & np.isfinite(tb) & (tb >= 233) & (tb <= 273)
            & np.isfinite(sd) & (sd >= 0) & (sd <= 10)
            & np.isfinite(rain) & (rain > .1))
    ids = np.flatnonzero(keep)
    tb_bin = np.clip(np.searchsorted(TB_EDGES, tb[ids], side='right')-1, 0, 3)
    sd_bin = np.clip(np.searchsorted(SD_EDGES, sd[ids], side='right')-1, 0, 2)
    return ids, tb_bin, sd_bin, lat[ids], lon[ids], tb[ids], sd[ids]


def read_field(ds, name, ys, xs, level=None):
    raw = ds[name][:, ys, xs] if level is None else ds[name][:, level, ys, xs]
    return np.asarray(np.ma.filled(raw, np.nan), dtype=np.float32)


def compute(config):
    reference_path, = config.products("figure3_combined_stats.npz")
    chunks = {k: [] for k in ('stamp_utc', 'pixel_index', 'tb_group', 'sd_group',
                              'tb_avg_k', 'tb_sd_k', *VARIABLES)}
    selected = np.zeros((4, 3), dtype=np.int64)
    monthly = {}
    sources = []
    for month in config.months:
        match_path = config.matched_file(month)
        single_path = config.era5_file(month, "cape")
        pressure_path = config.era5_file(month, "environment")
        for p in (match_path, single_path, pressure_path):
            stat = p.stat()
            sources.append(dict(path=str(p), bytes=stat.st_size, mtime_ns=stat.st_mtime_ns))
        with h5py.File(match_path, 'r') as matched, Dataset(single_path) as single, Dataset(pressure_path) as pressure:
            sy, sx, slat, slon = grid_slices(single)
            py, px, plat, plon = grid_slices(pressure)
            times = np.asarray(single['valid_time'][:], dtype=np.int64)
            np.testing.assert_array_equal(times, pressure['valid_time'][:])
            levels = np.asarray(pressure['pressure_level'][:])
            i850, i500 = [int(np.flatnonzero(levels == lev)[0]) for lev in (850, 500)]
            print(month, 'loading ERA5 fields', flush=True)
            fields = {'cape': read_field(single, 'cape', sy, sx)}
            for name in ('u', 'v', 't'):
                fields[name+'850'] = read_field(pressure, name, py, px, i850)
                fields[name+'500'] = read_field(pressure, name, py, px, i500)
            fields['q850'] = read_field(pressure, 'q', py, px, i850)
            month_n = 0
            print(month, 'ERA5 loaded', flush=True)
            for index, key in enumerate(sorted(matched), 1):
                ids, tbin, sbin, lat, lon, tb, sd = matched_ids(matched[key])
                if not len(ids):
                    continue
                month_n += len(ids)
                selected += np.bincount(3*tbin+sbin, minlength=12).reshape(4, 3)
                stamp = int(datetime.strptime(key, '%Y%m%d_%H%M').replace(tzinfo=timezone.utc).timestamp())
                pair = time_pair(times, stamp)
                values = {name: np.full(len(ids), np.nan, dtype=np.float32) for name in VARIABLES}
                if pair is not None:
                    lo, hi, weight = pair
                    def interpolate(name):
                        glat, glon = (slat, slon) if name == 'cape' else (plat, plon)
                        a = bilinear(fields[name][lo], glat, glon, lat, lon)
                        b = bilinear(fields[name][hi], glat, glon, lat, lon)
                        return (1-weight)*a + weight*b
                    cape = interpolate('cape')
                    u850, u500 = interpolate('u850'), interpolate('u500')
                    v850, v500 = interpolate('v850'), interpolate('v500')
                    t850, t500 = interpolate('t850'), interpolate('t500')
                    q850 = interpolate('q850')
                    values = dict(zip(VARIABLES, (cape, np.hypot(u500-u850, v500-v850),
                                                 t850-t500, q850*1000.), strict=True))
                metadata = dict(stamp_utc=np.full(len(ids), stamp, dtype=np.int64),
                                pixel_index=ids.astype(np.int32), tb_group=tbin.astype(np.int8),
                                sd_group=sbin.astype(np.int8), tb_avg_k=tb, tb_sd_k=sd)
                for name, value in {**metadata, **values}.items():
                    chunks[name].append(np.asarray(value, dtype=np.float32) if name in VARIABLES else value)
                if index % 100 == 0:
                    print(month, 'processed', index, 'overpasses', flush=True)
            monthly[month] = month_n
        del fields
        print(month, 'selected', month_n, flush=True)
    samples = {k: np.concatenate(v) for k, v in chunks.items()}
    n = np.zeros((4, 4, 3), dtype=np.int64)
    quantiles = np.full((4, 4, 3, 3), np.nan)
    mean = np.full((4, 4, 3), np.nan)
    for j, name in enumerate(VARIABLES):
        for t in range(4):
            for s in range(3):
                take = (samples['tb_group'] == t) & (samples['sd_group'] == s) & np.isfinite(samples[name])
                x = samples[name][take]
                n[j,t,s] = len(x)
                if len(x):
                    quantiles[j,t,s] = np.percentile(x, [25, 50, 75])
                    # Match Figure 3's float32 median rounding exactly.
                    quantiles[j,t,s,1] = np.median(x)
                    mean[j,t,s] = np.mean(x, dtype=np.float64)
    with np.load(reference_path) as ref:
        np.testing.assert_array_equal(selected, ref['selected_n'])
        np.testing.assert_array_equal(n[0], ref['cape_n'])
        np.testing.assert_allclose(quantiles[0,:,:,1], ref['cape_med'], rtol=0, atol=1e-5)
        cape_delta = float(np.max(np.abs(quantiles[0,:,:,1]-ref['cape_med'])))
    np.savez_compressed(config.work_dir / 'environmental_samples.npz', **samples)
    np.savez_compressed(config.work_dir / 'environmental_statistics.npz', selected_n=selected,
                        valid_n=n, quantiles=quantiles, mean=mean, variables=np.array(VARIABLES),
                        tb_edges_k=TB_EDGES, sd_edges_k=SD_EDGES)
    rows = []
    for j, name in enumerate(VARIABLES):
        for t in range(4):
            for s in range(3):
                p25, p50, p75 = quantiles[j,t,s]
                rows.append(dict(variable=name, tb_avg_low_k=TB_EDGES[t], tb_avg_high_k=TB_EDGES[t+1],
                                 tb_sd_low_k=SD_EDGES[s], tb_sd_high_k=SD_EDGES[s+1],
                                 matched_n=int(selected[t,s]), valid_n=int(n[j,t,s]),
                                 p25=p25, p50=p50, p75=p75, iqr=p75-p25, mean=mean[j,t,s]))
    with (config.work_dir / 'environmental_group_statistics.csv').open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    details = dict(
        months=config.months, selected_by_month=monthly,
        selection='90 <= longitude <= 150 E, 10 <= latitude <= 50 N, finite rain > 0.1 mm/h; finite TB_avg in [233,273] K and TB_sd in [0,10] K.',
        intervals='Left-closed, right-open, with final upper bounds 273 K and 10 K included.',
        sample_unit='One selected PMR precipitation pixel. All valid pixels pooled within each of the 12 groups, without event averaging.',
        interpolation='Monthly ERA5 fields: bilinear spatial interpolation to pixel centers, then linear interpolation between bracketing hourly fields. Missing hourly brackets remain missing. No cross-month extrapolation.',
        finite_rule='Finite samples selected separately for each environmental variable. Joint completeness of the four environmental variables is not required by the current Figure 3 CAPE method.',
        definitions=dict(cape_j_kg='ERA5 CAPE, unchanged physical values.',
                         shear_850_500_m_s='sqrt((u500-u850)^2 + (v500-v850)^2), after interpolation of wind components.',
                         delta_t_850_500_k='T850 - T500, after interpolation of temperature.',
                         q850_g_kg='ERA5 q at 850 hPa in kg/kg, multiplied by 1000 for g/kg.'),
        quantiles='P25 and P75: NumPy percentile with default linear interpolation. P50: NumPy median, preserving float32 rounding used in Figure 3. Direct finite pixel samples; IQR=P75-P25.',
        display='Linear color scales, rounded outward from the full 12-group median range; no clipped values and no offsets or nonlinear transformations. Small text n is the valid sample count for that variable.',
        validation=dict(reference=reference_path.name, matched_total=int(selected.sum()),
                        cape_valid_total=int(n[0].sum()), max_cape_median_difference=cape_delta,
                        selected_counts_identical=True, cape_valid_counts_identical=True,
                        cape_medians_reproduced=True),
        sources=sources)
    (config.work_dir / 'environment_methods_and_validation.json').write_text(json.dumps(details, indent=2), encoding='utf-8')
    print('VALIDATED', details['validation'], flush=True)

def main():
    compute(parse_study_args())


if __name__ == "__main__":
    main()
