"""Regenerate the archived IQR tables for Figures S6 and S7."""

from __future__ import annotations

import csv
from datetime import datetime, timezone
from itertools import product
from pathlib import Path
import sys

import h5py
import numpy as np
from netCDF4 import Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "06_environment"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from study_config import parse_study_args

from match_era5 import grid_slices
from bin_reflectivity import PROFILE_HEIGHT_KM, radar_profiles
from collect_radar_statistics import (
    SD_EDGES, SD_NAMES, TB_EDGES, MIN_HEIGHT, cape_at_pixels, matched_ids,
)



def collect(config):
    selected_n = np.zeros((4, 3), dtype=np.int64)
    cape_parts = [[[] for _ in range(3)] for _ in range(4)]
    top_parts = [[[] for _ in range(3)] for _ in range(4)]
    profile_parts = [[[] for _ in range(3)] for _ in range(4)]
    radar_n = np.zeros((4, 3), dtype=np.int64)
    total_monthly = {}

    for month in config.months:
        match_path = config.matched_file(month)
        cape_path = config.era5_file(month, "cape")
        month_n = 0
        with h5py.File(match_path, "r") as matched, Dataset(cape_path) as ds:
            ys, xs, lat_grid, lon_grid = grid_slices(ds)
            cape_field = np.asarray(np.ma.filled(ds["cape"][:, ys, xs], np.nan), dtype=np.float32)
            times = np.asarray(ds["valid_time"][:], dtype=np.int64)
            for overpass_i, key in enumerate(sorted(matched.keys()), 1):
                group = matched[key]
                ids, tb_group, sd_group = matched_ids(group)
                if not len(ids):
                    continue
                month_n += len(ids)
                both = 3 * tb_group + sd_group
                selected_n += np.bincount(both, minlength=12).reshape(4, 3)

                stamp = int(datetime.strptime(key, "%Y%m%d_%H%M").replace(tzinfo=timezone.utc).timestamp())
                cape = cape_at_pixels(cape_field, times, stamp, lat_grid, lon_grid,
                                      group["lat"][ids], group["lon"][ids])
                if cape is not None:
                    cape = np.asarray(cape, dtype=np.float32)

                height = group["height"][:, ids] / 1000.0
                ze = group["ze"][:, ids]
                prof = radar_profiles(height, ze)
                valid_prof = np.isfinite(prof).sum(axis=0) >= 20
                echo = np.isfinite(height) & np.isfinite(ze) & (height >= 0) & (ze > 20)
                top = np.max(np.where(echo, height, -np.inf), axis=0)
                top[~np.isfinite(top)] = np.nan

                for t in range(4):
                    for s in range(3):
                        same = (tb_group == t) & (sd_group == s)
                        if not np.any(same):
                            continue
                        if cape is not None:
                            v = cape[same & np.isfinite(cape)]
                            if len(v):
                                cape_parts[t][s].append(v)
                        v = top[same & np.isfinite(top)]
                        if len(v):
                            top_parts[t][s].append(v.astype(np.float32))
                        radar = same & valid_prof
                        nr = int(radar.sum())
                        radar_n[t, s] += nr
                        if nr:
                            profile_parts[t][s].append(prof[:, radar].T.astype(np.float32))
                if overpass_i % 100 == 0:
                    print(month, "processed", overpass_i, "overpasses", flush=True)
        total_monthly[month] = month_n
        print(month, "selected", month_n, "pixels", flush=True)

    cape_med = np.full((4, 3, 3), np.nan)
    top_med = np.full((4, 3, 3), np.nan)
    cape_n = np.zeros((4, 3), dtype=np.int64)
    top_n = np.zeros((4, 3), dtype=np.int64)
    med = np.full((4, 3, len(PROFILE_HEIGHT_KM)), np.nan)
    q25 = np.full_like(med, np.nan)
    q75 = np.full_like(med, np.nan)
    height_n = np.zeros(med.shape, dtype=np.int64)
    for t in range(4):
        for s in range(3):
            if cape_parts[t][s]:
                v = np.concatenate(cape_parts[t][s])
                cape_n[t, s] = len(v)
                cape_med[t, s] = np.percentile(v, [25, 50, 75])
            if top_parts[t][s]:
                v = np.concatenate(top_parts[t][s])
                top_n[t, s] = len(v)
                top_med[t, s] = np.percentile(v, [25, 50, 75])
            if profile_parts[t][s]:
                p = np.concatenate(profile_parts[t][s], axis=0)
                height_n[t, s] = np.isfinite(p).sum(axis=0)
                for h in range(len(PROFILE_HEIGHT_KM)):
                    v = p[np.isfinite(p[:, h]), h]
                    if len(v) >= MIN_HEIGHT:
                        q25[t, s, h], med[t, s, h], q75[t, s, h] = np.percentile(v, [25, 50, 75])
    return (selected_n, cape_n, top_n, radar_n, height_n,
            cape_med, top_med, med, q25, q75, total_monthly)


GROUPS = list(product(range(4), range(3)))


def export(work_dir, name, headers, rows):
    with (work_dir / name).open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(headers)
        writer.writerows(rows)


def label(t,s):
    return (*TB_EDGES[t:t+2], *SD_EDGES[s:s+2], SD_NAMES[s])


def statistics(q):
    return (*q, q[2]-q[0])


def export_tables(data, work_dir):
    selected, cape_n, top_n, radar_n, height_n, cape, top, med, lo, hi, months = data
    headers = ('tb_avg_low_k','tb_avg_high_k','tb_sd_low_k','tb_sd_high_k','tb_sd_group')
    export(work_dir, 'group_iqr.csv', (*headers,'variable','unit','matched_n','valid_n','p25','p50','p75','iqr'),
           ((*label(t,s), key, unit, selected[t,s], n[t,s], *statistics(q[t,s]))
            for key,unit,n,q in [('CAPE','J kg^-1',cape_n,cape),('echo_top','km',top_n,top)] for t,s in GROUPS))
    export(work_dir, 'profile_iqr.csv', (*headers,'height_km','valid_n','p25_dbz','p50_dbz','p75_dbz','iqr_dbz'),
           ((*label(t,s), height,height_n[t,s,h],*statistics([lo[t,s,h],med[t,s,h],hi[t,s,h]]))
            for t,s in GROUPS for h,height in enumerate(PROFILE_HEIGHT_KM)))


def main():
    config = parse_study_args()
    reference, = config.products("tb_sd_joint_stats.npz")
    data = collect(config)
    keys=('selected_n','cape_n','top_n','radar_n','height_n','cape_med','top_med','med','q25','q75')
    with np.load(reference) as old:
        for key, value in zip(keys,data[:10],strict=True):
            if key in ('cape_med','top_med'):
                value=value[:,:,1]
            np.testing.assert_allclose(value,old[key],rtol=1e-6,atol=1e-6,err_msg=key)
    print('Counts, medians, and profile quartiles match Figure 3.',flush=True)
    export_tables(data, config.work_dir)


if __name__ == "__main__":
    main()
