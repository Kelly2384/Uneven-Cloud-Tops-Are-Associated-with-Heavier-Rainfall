"""ERA5 spatial and hourly interpolation helpers used by Figure 3."""

import numpy as np
from netCDF4 import Dataset


def grid_slices(ds: Dataset) -> tuple[slice, slice, np.ndarray, np.ndarray]:
    lat = np.asarray(ds["latitude"][:])
    lon = np.asarray(ds["longitude"][:])
    yi = np.flatnonzero((lat >= 9.5) & (lat <= 50.5))
    xi = np.flatnonzero((lon >= 89.5) & (lon <= 150.5))
    if len(yi) != 165 or len(xi) != 245:
        raise RuntimeError("ERA5 grid does not include the expected East Asia bounds")
    ys = slice(int(yi[0]), int(yi[-1]) + 1)
    xs = slice(int(xi[0]), int(xi[-1]) + 1)
    return ys, xs, lat[ys], lon[xs]


def bilinear(field: np.ndarray, lat_grid: np.ndarray, lon_grid: np.ndarray,
             latitude: np.ndarray, longitude: np.ndarray) -> np.ndarray:
    """Interpolate one 2-D field to pixel centers, respecting descending latitude."""
    if lat_grid[0] > lat_grid[-1]:
        lat_grid = lat_grid[::-1]
        field = field[::-1, :]
    iy = np.clip(np.searchsorted(lat_grid, latitude) - 1, 0, len(lat_grid) - 2)
    ix = np.clip(np.searchsorted(lon_grid, longitude) - 1, 0, len(lon_grid) - 2)
    wy = (latitude - lat_grid[iy]) / (lat_grid[iy + 1] - lat_grid[iy])
    wx = (longitude - lon_grid[ix]) / (lon_grid[ix + 1] - lon_grid[ix])
    return (
        (1 - wy) * (1 - wx) * field[iy, ix]
        + (1 - wy) * wx * field[iy, ix + 1]
        + wy * (1 - wx) * field[iy + 1, ix]
        + wy * wx * field[iy + 1, ix + 1]
    )


def time_pair(times: np.ndarray, stamp: int) -> tuple[int, int, float] | None:
    hi = int(np.searchsorted(times, stamp, side="right"))
    if hi == 0 or hi >= len(times):
        return None
    lo = hi - 1
    if int(times[hi] - times[lo]) != 3600:
        return None
    return lo, hi, float((stamp - times[lo]) / 3600.0)
