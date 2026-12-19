"""Shared data selection and fit routines for Table S1(a)."""


import h5py
import numpy as np
from scipy.stats import linregress, t




PHASES = ((213.0, 233.0), (233.0, 253.0), (253.0, 273.0), (273.0, 293.0))


def read_pixels(config) -> tuple[dict[str, np.ndarray], dict[str, int]]:
    parts = {name: [] for name in ("avg", "minimum", "sd", "rain", "cluster")}
    monthly = {}
    cluster_id = 0
    for month in config.months:
        count = 0
        path = config.matched_file(month)
        with h5py.File(path, "r") as source:
            for key in source:
                group = source[key]
                lon = np.asarray(group["lon"][:], dtype=np.float64)
                lat = np.asarray(group["lat"][:], dtype=np.float64)
                arrays = {
                    "avg": np.asarray(group["tb_mean"][:], dtype=np.float64),
                    "minimum": np.asarray(group["tb_min"][:], dtype=np.float64),
                    "sd": np.asarray(group["tb_std"][:], dtype=np.float64),
                    "rain": np.asarray(group["precip_near_surface"][:], dtype=np.float64),
                }
                valid = (
                    np.isfinite(lon) & np.isfinite(lat)
                    & np.isfinite(arrays["avg"]) & np.isfinite(arrays["minimum"])
                    & np.isfinite(arrays["sd"]) & np.isfinite(arrays["rain"])
                    & (lon >= 90.0) & (lon <= 150.0)
                    & (lat >= 10.0) & (lat <= 50.0)
                    & (arrays["rain"] > 0.1)
                )
                n = int(valid.sum())
                if n:
                    for name, array in arrays.items():
                        parts[name].append(array[valid])
                    parts["cluster"].append(np.full(n, cluster_id, dtype=np.int32))
                    count += n
                cluster_id += 1
        monthly[month] = count
        print(f"{month}: {count:,} valid rainy pixels", flush=True)
    return {name: np.concatenate(parts[name]) for name in parts}, monthly


def fit(x: np.ndarray, rain: np.ndarray) -> dict:
    y = np.log10(rain.astype(np.float64))
    result = linregress(x.astype(np.float64), y)
    critical = t.ppf(0.975, len(x) - 2)
    return {
        "coefficient": float(10.0 ** result.intercept),
        "slope": float(result.slope),
        "ci_low": float(result.slope - critical * result.stderr),
        "ci_high": float(result.slope + critical * result.stderr),
        "p_value": float(result.pvalue),
        "pearson_r": float(result.rvalue),
        "r_squared": float(result.rvalue ** 2),
        "n": int(len(x)),
    }
