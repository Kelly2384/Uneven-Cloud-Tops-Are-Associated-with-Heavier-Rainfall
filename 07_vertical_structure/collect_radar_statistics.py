"""Collect the CAPE and radar-profile statistics used by Figure 3."""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path
import csv

import h5py

import numpy as np
from netCDF4 import Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "06_environment"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from study_config import parse_study_args

from match_era5 import bilinear, grid_slices, time_pair
from bin_reflectivity import PROFILE_HEIGHT_KM, radar_profiles


TB_EDGES = np.array([233, 243, 253, 263, 273], dtype=float)
SD_EDGES = np.array([0, 2, 6, 10], dtype=float)
TB_LABELS = ("233–243", "243–253", "253–263", "263–273")
SD_LABELS = ("0–2", "2–6", "6–10")
SD_NAMES = ("Low", "Medium", "High")
COLORS = ("#2878B5", "#F0A13A", "#C83E4D")
MIN_SELECTED = 1000
MIN_RADAR = 100
MIN_HEIGHT = 30


def matched_ids(group: h5py.Group) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    lat = group["lat"][:]
    lon = group["lon"][:]
    tb = group["tb_mean"][:]
    sd = group["tb_std"][:]
    rain = group["precip_near_surface"][:]
    keep = (
        (lat >= 10) & (lat <= 50) & (lon >= 90) & (lon <= 150)
        & np.isfinite(tb) & (tb >= TB_EDGES[0]) & (tb <= TB_EDGES[-1])
        & np.isfinite(sd) & (sd >= SD_EDGES[0]) & (sd <= SD_EDGES[-1])
        & np.isfinite(rain) & (rain > 0.1)
    )
    ids = np.flatnonzero(keep)
    if not len(ids):
        return ids, np.array([], dtype=np.int8), np.array([], dtype=np.int8)
    # searchsorted/right yields [left, right); clip includes the final upper bound.
    tb_group = np.clip(np.searchsorted(TB_EDGES, tb[ids], side="right") - 1, 0, 3)
    sd_group = np.clip(np.searchsorted(SD_EDGES, sd[ids], side="right") - 1, 0, 2)
    return ids, tb_group, sd_group


def cape_at_pixels(cape_field, times, stamp, lat_grid, lon_grid, lat, lon):
    pair = time_pair(times, stamp)
    if pair is None:
        return None
    lo, hi, weight = pair
    return ((1 - weight) * bilinear(cape_field[lo], lat_grid, lon_grid, lat, lon)
            + weight * bilinear(cape_field[hi], lat_grid, lon_grid, lat, lon))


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

    cape_med = np.full((4, 3), np.nan)
    top_med = np.full((4, 3), np.nan)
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
                cape_med[t, s] = np.median(v)
            if top_parts[t][s]:
                v = np.concatenate(top_parts[t][s])
                top_n[t, s] = len(v)
                top_med[t, s] = np.median(v)
            if profile_parts[t][s]:
                p = np.concatenate(profile_parts[t][s], axis=0)
                height_n[t, s] = np.isfinite(p).sum(axis=0)
                for h in range(len(PROFILE_HEIGHT_KM)):
                    v = p[np.isfinite(p[:, h]), h]
                    if len(v) >= MIN_HEIGHT:
                        q25[t, s, h], med[t, s, h], q75[t, s, h] = np.percentile(v, [25, 50, 75])
    return (selected_n, cape_n, top_n, radar_n, height_n,
            cape_med, top_med, med, q25, q75, total_monthly)


def write_counts(out_csv, selected_n, cape_n, top_n, radar_n, height_n, cape_med, top_med):
    heights = [0, 5, 8, 10]
    hi = [int(np.flatnonzero(PROFILE_HEIGHT_KM == h)[0]) for h in heights]
    fieldnames = ["tb_avg_group_k", "tb_sd_group", "tb_sd_group_k", "matched_n",
                  "cape_valid_n", "cape_median_j_kg", "echo_top_valid_n",
                  "echo_top_median_km", "radar_profile_valid_n", "radar_valid_pct",
                  *[f"valid_ze_at_{h}km_n" for h in heights],
                  "valid_ze_at_8km_pct_of_radar", "valid_ze_at_10km_pct_of_radar",
                  "min_valid_ze_n_over_0_10km", "status"]
    with out_csv.open("w", newline="", encoding="utf-8-sig") as out:
        writer = csv.DictWriter(out, fieldnames=fieldnames)
        writer.writeheader()
        for t in range(4):
            for s in range(3):
                n = int(selected_n[t, s])
                nr = int(radar_n[t, s])
                flags = []
                if n == 0:
                    flags.append("EMPTY")
                elif n < MIN_SELECTED:
                    flags.append("LOW_MATCHED_N")
                if nr < MIN_RADAR:
                    flags.append("LOW_RADAR_N")
                if nr and np.any(height_n[t, s] < MIN_HEIGHT):
                    flags.append("SPARSE_HEIGHTS")
                if nr and height_n[t, s, hi[2]] / nr < 0.10:
                    flags.append("UPPER_LEVEL_VALIDITY_DROP")
                row = {
                    "tb_avg_group_k": TB_LABELS[t], "tb_sd_group": SD_NAMES[s],
                    "tb_sd_group_k": SD_LABELS[s], "matched_n": n,
                    "cape_valid_n": int(cape_n[t, s]),
                    "cape_median_j_kg": f"{cape_med[t, s]:.3f}" if cape_n[t, s] else "",
                    "echo_top_valid_n": int(top_n[t, s]),
                    "echo_top_median_km": f"{top_med[t, s]:.3f}" if top_n[t, s] else "",
                    "radar_profile_valid_n": nr,
                    "radar_valid_pct": f"{100 * nr / n:.2f}" if n else "",
                    "min_valid_ze_n_over_0_10km": int(height_n[t, s].min()),
                    "valid_ze_at_8km_pct_of_radar": f"{100 * height_n[t, s, hi[2]] / nr:.2f}" if nr else "",
                    "valid_ze_at_10km_pct_of_radar": f"{100 * height_n[t, s, hi[3]] / nr:.2f}" if nr else "",
                    "status": ";".join(flags) if flags else "OK",
                }
                row.update({f"valid_ze_at_{h}km_n": int(height_n[t, s, j])
                            for h, j in zip(heights, hi)})
                writer.writerow(row)




def main():
    config = parse_study_args()
    config.work_dir.mkdir(parents=True, exist_ok=True)
    out_stats = config.work_dir / "tb_sd_joint_stats.npz"
    out_csv = config.work_dir / "tb_sd_group_counts.csv"
    result = collect(config)
    selected_n, cape_n, top_n, radar_n, height_n, cape_med, top_med, med, q25, q75, monthly = result
    np.savez_compressed(out_stats, selected_n=selected_n, cape_n=cape_n,
                        top_n=top_n, radar_n=radar_n, height_n=height_n,
                        cape_med=cape_med, top_med=top_med, med=med,
                        q25=q25, q75=q75)
    write_counts(out_csv, selected_n, cape_n, top_n, radar_n, height_n, cape_med, top_med)
    print("monthly selected", monthly, flush=True)
    print("matched counts\n", selected_n, flush=True)
    print("radar profile valid fraction (%)\n",
          np.round(100 * radar_n / np.maximum(selected_n, 1), 1), flush=True)
    print("saved", out_stats, out_csv, flush=True)





if __name__ == "__main__":
    main()
