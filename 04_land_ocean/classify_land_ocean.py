"""为现有PMR-MERSI匹配H5补充MERSI-RM海陆分类（轻量版）。

本脚本不重算降水、亮温统计或400层雷达廓线。它读取现有匹配H5中的
逐像元经纬度，并复用原匹配流程的时间窗口、2.5 km BallTree邻域和切片
认领顺序，输出一个按group和数组位置与源H5严格对齐的小型H5文件。

为复现原v4代码的“只有亮温均值有限时才认领”规则，脚本只读取
MERSI 10.8 um通道原始DN来判断邻域亮温是否全部有效，不计算亮温值。
"""

from __future__ import annotations

import calendar
import os
import argparse
import gc
import re
import sys
import time
import traceback
from datetime import datetime, timedelta
from pathlib import Path

import h5py
import numpy as np
from scipy.spatial import cKDTree


try:
    sys.stdout.reconfigure(line_buffering=True)
except Exception:
    pass


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from study_config import add_study_args, config_from_args

CLASSIFICATION_THRESHOLD = 0.8
APPLY_TB_MIN_CLEAN = True


EARTH_RADIUS_KM = 6371.0
SEARCH_RADIUS_KM = 2.5
N_SLICES = 10
GRANULE_MIN = 5
MERSI_TIME_RE = re.compile(r"_(\d{8})_(\d{4})_")
GROUP_TIME_RE = re.compile(r"^(\d{8})_(\d{4})$")


def parse_args():
    parser = argparse.ArgumentParser(description="Extract MERSI LandSeaMask for matched H5 files.")
    add_study_args(parser)
    parser.add_argument("--mersi-root", type=Path,
                        help="Parent of the YYYY/MM MERSI directories.")
    parser.add_argument("--matched-h5", type=Path)
    parser.add_argument("--mersi-dir", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--start-date")
    parser.add_argument("--end-date", help="Inclusive calendar date.")
    parser.add_argument("--threshold", type=float, default=CLASSIFICATION_THRESHOLD)
    parser.add_argument("--no-clean-filter", action="store_true",
                        help="Keep records where tb_min is approximately 96.86 K.")
    args = parser.parse_args()
    config = config_from_args(parser, args)
    if len(config.months) != 1 and any(
        (args.matched_h5, args.mersi_dir, args.output, args.start_date, args.end_date)
    ):
        parser.error("File and date overrides require one explicit --months value.")
    return args, config


def jobs_for(args, config):
    mersi_root = args.mersi_root or Path(os.environ.get("STUDY_MERSI_ROOT") or config.data_root / "MERSI")
    for month in config.months:
        year, month_number = month[:4], month[4:]
        last_day = calendar.monthrange(int(year), int(month_number))[1]
        yield {
            "label": month,
            "matched_h5": args.matched_h5 or config.matched_file(month, "v3"),
            "mersi_dir": args.mersi_dir or mersi_root / year / month_number,
            "output": args.output or config.surface_file(month),
            "start_date": args.start_date or f"{year}-{month_number}-01",
            "end_date": args.end_date or f"{year}-{month_number}-{last_day:02}",
        }


class Tee:
    """把终端输出同时写入日志，便于过夜运行后检查。"""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, text):
        for stream in self.streams:
            stream.write(text)
        return len(text)

    def flush(self):
        for stream in self.streams:
            stream.flush()

    def isatty(self):
        return False


def timestamp_from_name(path: Path) -> datetime:
    match = MERSI_TIME_RE.search(path.name)
    if not match:
        raise ValueError(f"Cannot parse MERSI time: {path.name}")
    return datetime.strptime("_".join(match.groups()), "%Y%m%d_%H%M")


def timestamp_from_group(group_name: str) -> datetime:
    match = GROUP_TIME_RE.match(group_name)
    if not match:
        raise ValueError(f"Cannot parse group time: {group_name}")
    return datetime.strptime("_".join(match.groups()), "%Y%m%d_%H%M")


def build_mersi_index(mersi_dir: Path):
    files = sorted(mersi_dir.rglob("*0500M_V1.HDF"))
    by_time: dict[datetime, list[Path]] = {}
    missing_geo = []
    for file in files:
        geo = file.with_name(file.name.replace("0500M", "GEOHK"))
        if not geo.exists():
            missing_geo.append(geo)
            continue
        by_time.setdefault(timestamp_from_name(file), []).append(file)
    return files, by_time, missing_geo


def files_for_group(group_time: datetime, by_time):
    t0 = group_time - timedelta(minutes=group_time.minute % GRANULE_MIN)
    pairs = []
    for step in range(N_SLICES):
        key = t0 + timedelta(minutes=GRANULE_MIN * step)
        for radiance_file in by_time.get(key, []):
            geo_file = radiance_file.with_name(
                radiance_file.name.replace("0500M", "GEOHK")
            )
            pairs.append((radiance_file, geo_file))
    return pairs


def read_granule(radiance_file: Path, geo_file: Path):
    with h5py.File(geo_file, "r") as geo:
        lat = geo["Geolocation/Latitude"][:].reshape(-1).astype(np.float32)
        lon = geo["Geolocation/Longitude"][:].reshape(-1).astype(np.float32)
        surface = geo["Geolocation/LandSeaMask"][:].reshape(-1).astype(np.uint8)

    # 原v4代码中，DN<=0经Planck逆变换后为NaN，DN>=65533也被设为NaN。
    # np.average只要邻域里含NaN就会返回NaN，因此只有全部邻域DN有效时才认领。
    with h5py.File(radiance_file, "r") as radiance:
        dn = radiance["Data/EV_Emissive"][1, :].reshape(-1)
        tb_valid = (dn > 0) & (dn < 65533)

    valid_geo = (np.abs(lon) <= 360.0) & (np.abs(lat) <= 90.0)
    return (
        lon[valid_geo],
        lat[valid_geo],
        surface[valid_geo],
        tb_valid[valid_geo],
    )


def latlon_to_unit_xyz(lat, lon):
    """经纬度转换为单位球笛卡尔坐标，供cKDTree做球面邻域查询。"""
    lat_rad = np.radians(lat)
    lon_rad = np.radians(lon)
    cos_lat = np.cos(lat_rad)
    return np.column_stack(
        (cos_lat * np.cos(lon_rad), cos_lat * np.sin(lon_rad), np.sin(lat_rad))
    )


def classify_group(pmr_lon, pmr_lat, file_pairs, threshold):
    n = pmr_lon.size
    land_fraction = np.full(n, np.nan, dtype=np.float32)
    ocean_fraction = np.full(n, np.nan, dtype=np.float32)
    mixed_fraction = np.full(n, np.nan, dtype=np.float32)
    surface_count = np.zeros(n, dtype=np.int16)
    claimed = np.zeros(n, dtype=bool)

    radius_rad = SEARCH_RADIUS_KM / EARTH_RADIUS_KM
    # 单位球上大圆角距theta对应的弦长为2*sin(theta/2)。
    chord_radius = 2.0 * np.sin(radius_rad / 2.0)
    pmr_xyz_all = latlon_to_unit_xyz(pmr_lat, pmr_lon)

    for number, (radiance_file, geo_file) in enumerate(file_pairs, 1):
        lon_m, lat_m, surface_m, tb_valid_m = read_granule(
            radiance_file, geo_file
        )
        if lon_m.size == 0:
            continue

        in_box = (
            (~claimed)
            & (pmr_lon >= lon_m.min())
            & (pmr_lon <= lon_m.max())
            & (pmr_lat >= lat_m.min())
            & (pmr_lat <= lat_m.max())
        )
        target = np.flatnonzero(in_box)
        if target.size == 0:
            continue

        mersi_xyz = latlon_to_unit_xyz(lat_m, lon_m)
        tree = cKDTree(mersi_xyz, leafsize=100)
        neighbours = tree.query_ball_point(
            pmr_xyz_all[target], r=chord_radius, workers=-1
        )

        hits = 0
        for local_index, indices in enumerate(neighbours):
            indices = np.asarray(indices, dtype=np.intp)
            if indices.size == 0:
                continue

            # 严格复现原v4的claimed规则。
            if not np.all(tb_valid_m[indices]):
                continue

            output_index = target[local_index]
            values = surface_m[indices]
            values = values[values <= 7]
            if values.size:
                surface_count[output_index] = values.size
                land_fraction[output_index] = np.mean(values == 1)
                ocean_fraction[output_index] = np.mean(
                    np.isin(values, (0, 6, 7))
                )
                mixed_fraction[output_index] = np.mean(
                    np.isin(values, (2, 3, 4, 5))
                )

            claimed[output_index] = True
            hits += 1

        print(
            f"    slice {number}/{len(file_pairs)} {geo_file.name}: "
            f"candidates={target.size}, claimed={hits}"
        )
        del lon_m, lat_m, surface_m, tb_valid_m, mersi_xyz, tree, neighbours
        gc.collect()

    surface_class = np.full(n, -1, dtype=np.int8)
    known = np.isfinite(land_fraction) & np.isfinite(ocean_fraction)
    surface_class[known] = 2
    surface_class[known & (land_fraction >= threshold)] = 1
    surface_class[known & (ocean_fraction >= threshold)] = 0
    return {
        "land_fraction": land_fraction,
        "ocean_fraction": ocean_fraction,
        "mixed_fraction": mixed_fraction,
        "surface_count": surface_count,
        "surface_class": surface_class,
        "claimed": claimed,
    }


def write_group(output_file, group_name, result, source_file, threshold):
    with h5py.File(output_file, "a") as out:
        if group_name in out:
            print(f"  skip existing group {group_name}")
            return False
        partial_name = f"__partial__{group_name}"
        if partial_name in out:
            del out[partial_name]
        group = out.create_group(partial_name)
        for name, values in result.items():
            group.create_dataset(name, data=values, compression="gzip")
        group.attrs["source_matched_h5"] = str(source_file)
        group.attrs["classification_threshold"] = threshold
        group.attrs["records_after_clean_filter"] = result["surface_class"].size
        group["surface_class"].attrs["flag_values"] = np.array(
            [-1, 0, 1, 2], dtype=np.int8
        )
        group["surface_class"].attrs["flag_meanings"] = (
            "unknown ocean land coastal_or_mixed"
        )
        group["land_fraction"].attrs["MERSI_LandSeaMask_codes"] = "1"
        group["ocean_fraction"].attrs["MERSI_LandSeaMask_codes"] = "0,6,7"
        group["mixed_fraction"].attrs["MERSI_LandSeaMask_codes"] = "2,3,4,5"
        out.flush()
        out.move(partial_name, group_name)
        out.flush()
    return True


def run_one_job(
    matched_h5, mersi_dir, output, start_date, end_date,
    threshold, no_clean_filter=False, label="single",
):
    if not 0.5 <= threshold <= 1.0:
        raise ValueError("--threshold must be between 0.5 and 1.0")
    if output.resolve() == matched_h5.resolve():
        raise ValueError("Output must be a separate file; do not overwrite matched H5.")
    if not matched_h5.is_file():
        raise FileNotFoundError(f"Matched H5 not found: {matched_h5}")
    if not mersi_dir.is_dir():
        raise NotADirectoryError(f"MERSI directory not found: {mersi_dir}")

    start = datetime.strptime(start_date, "%Y-%m-%d") if start_date else None
    end = datetime.strptime(end_date, "%Y-%m-%d") if end_date else None
    if end:
        end += timedelta(days=1)

    print(f"\n{'=' * 78}\nSTART {label}  {datetime.now():%Y-%m-%d %H:%M:%S}\n{'=' * 78}")
    print(f"matched_h5: {matched_h5}")
    print(f"mersi_dir:  {mersi_dir}")
    print(f"output_h5: {output}")
    files, by_time, missing_geo = build_mersi_index(mersi_dir)
    print(
        f"Indexed {len(files)} 0500M files, {len(by_time)} usable timestamps; "
        f"missing GEOHK pairs={len(missing_geo)}"
    )

    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        with h5py.File(output, "r") as out:
            previous_source = out.attrs.get("source_matched_h5", "")
            if previous_source and str(previous_source) != str(matched_h5):
                raise RuntimeError(
                    f"Existing output belongs to another source: {previous_source}"
                )
    with h5py.File(output, "a") as out:
        out.attrs["source_matched_h5"] = str(matched_h5)
        out.attrs["mersi_directory"] = str(mersi_dir)
        out.attrs["search_radius_km"] = SEARCH_RADIUS_KM
        out.attrs["classification_threshold"] = threshold
        out.attrs["tb_min_clean_filter_applied"] = bool(
            APPLY_TB_MIN_CLEAN and not no_clean_filter
        )
        out.attrs["tb_min_clean_rule"] = (
            "drop records where np.isclose(tb_min, 96.86, atol=0.01)"
        )
        out.attrs["alignment"] = (
            "Each group and array index aligns with the source matched H5."
        )

    saved_groups = 0
    skipped_groups = 0
    no_file_groups = 0
    job_started = time.time()
    with h5py.File(matched_h5, "r") as source:
        group_names = sorted(source.keys())
        for position, group_name in enumerate(group_names, 1):
            group_time = timestamp_from_group(group_name)
            if start and group_time < start:
                continue
            if end and group_time >= end:
                continue

            with h5py.File(output, "r") as out:
                if group_name in out:
                    print(f"[{position}/{len(group_names)}] skip {group_name}")
                    skipped_groups += 1
                    continue

            pairs = files_for_group(group_time, by_time)
            if not pairs:
                print(f"[{position}/{len(group_names)}] no MERSI files for {group_name}")
                no_file_groups += 1
                continue

            group = source[group_name]
            pmr_lon_all = group["lon"][:].astype(np.float64)
            pmr_lat_all = group["lat"][:].astype(np.float64)
            source_count = pmr_lon_all.size
            if APPLY_TB_MIN_CLEAN and not no_clean_filter:
                tb_min = group["tb_min"][:]
                keep = ~np.isclose(tb_min, 96.86, atol=0.01)
                del tb_min
            else:
                keep = np.ones(source_count, dtype=bool)
            source_index = np.flatnonzero(keep).astype(np.int64)
            pmr_lon = pmr_lon_all[keep]
            pmr_lat = pmr_lat_all[keep]
            dropped_clean = int(source_count - pmr_lon.size)
            print(
                f"[{position}/{len(group_names)}] {group_name}: "
                f"source_pixels={source_count}, clean_removed={dropped_clean}, "
                f"pixels={pmr_lon.size}, slices={len(pairs)}"
            )
            started = time.time()
            result = classify_group(pmr_lon, pmr_lat, pairs, threshold)
            result["source_index"] = source_index
            if any(values.size != pmr_lon.size for values in result.values()):
                raise RuntimeError(f"Output length mismatch in {group_name}")
            unknown = int((result["surface_class"] < 0).sum())
            unclaimed = int((~result["claimed"]).sum())
            write_group(
                output, group_name, result, matched_h5, threshold
            )
            saved_groups += 1
            print(
                f"  saved {group_name}; unknown={unknown}, "
                f"unclaimed={unclaimed}, elapsed={time.time() - started:.1f}s"
            )
            del pmr_lon_all, pmr_lat_all, keep, source_index, pmr_lon, pmr_lat, result
            gc.collect()

    with h5py.File(output, "r") as out:
        output_groups = sum(not key.startswith("__partial__") for key in out.keys())
        partial_groups = sum(key.startswith("__partial__") for key in out.keys())
    print(
        f"FINISH {label}  {datetime.now():%Y-%m-%d %H:%M:%S}; "
        f"new={saved_groups}, skipped={skipped_groups}, no_files={no_file_groups}, "
        f"output_groups={output_groups}, partial_groups={partial_groups}, "
        f"elapsed={time.time() - job_started:.1f}s"
    )


def main():
    args, config = parse_args()
    jobs = list(jobs_for(args, config))
    if len(jobs) > 1:
        log_path = config.work_dir / "mersi_landsea.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        original_stdout, original_stderr = sys.stdout, sys.stderr
        failures = []
        with log_path.open("a", encoding="utf-8", buffering=1) as log:
            sys.stdout = Tee(original_stdout, log)
            sys.stderr = Tee(original_stderr, log)
            print(f"\nBATCH START {datetime.now():%Y-%m-%d %H:%M:%S}")
            print(f"log: {log_path}")
            for job in jobs:
                try:
                    run_one_job(
                        **job,
                        threshold=args.threshold,
                        no_clean_filter=args.no_clean_filter,
                    )
                except Exception:
                    failures.append(job.get("label", str(job["output_h5"])))
                    print(f"FAILED {failures[-1]}  {datetime.now():%Y-%m-%d %H:%M:%S}")
                    traceback.print_exc()
            print(f"BATCH FINISH {datetime.now():%Y-%m-%d %H:%M:%S}; failures={failures}")
            sys.stdout, sys.stderr = original_stdout, original_stderr
        if failures:
            raise SystemExit(1)
    else:
        run_one_job(
            **jobs[0],
            threshold=args.threshold,
            no_clean_filter=args.no_clean_filter,
        )


if __name__ == "__main__":
    main()
