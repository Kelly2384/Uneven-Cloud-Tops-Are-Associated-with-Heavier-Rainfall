"""Shared spatial definitions for rain-cluster selection and cold-cloud detection."""

import numpy as np
from netCDF4 import Dataset
from scipy.ndimage import label


# Bounds are (lon_min, lon_max, lat_min, lat_max), inclusive.
RC_CENTER_BOUNDS = (90.0, 150.0, 10.0, 50.0)
CLOUD_BOUNDS = (80.0, 170.0, 0.0, 60.0)
SPATIAL_METHOD = "rc_center_cloud_domain_v1"
CLOUD_BOUND_COLUMNS = (
    "cloud_lon_min", "cloud_lon_max", "cloud_lat_min", "cloud_lat_max",
)


def read_cloud_objects(nc_path, tb_threshold=235, min_mcs_pixels=0):
    """Crop to the tracking domain BEFORE labelling; preserve surviving label IDs.

    All callers use the same finite-data mask, eight-neighbour connectivity,
    threshold and small-object handling. Latitude may ascend or descend.
    Return (longitude_1d, latitude_1d, brightness_temperature, labels).
    """
    lon_min, lon_max, lat_min, lat_max = CLOUD_BOUNDS
    with Dataset(nc_path) as nc:
        lon = np.asarray(nc.variables["longitude"][:], dtype=float)
        lat = np.asarray(nc.variables["latitude"][:], dtype=float)
        if lon.ndim != 1 or lat.ndim != 1:
            raise ValueError("H9 longitude and latitude must be one-dimensional.")
        if not (np.all(np.isfinite(lon)) and np.all(np.isfinite(lat))):
            raise ValueError("H9 coordinate axes contain invalid values.")
        for axis in (lon, lat):
            delta = np.diff(axis)
            if len(delta) and not (np.all(delta > 0) or np.all(delta < 0)):
                raise ValueError("H9 coordinate axes must be strictly monotonic.")
        cols = np.flatnonzero((lon >= lon_min) & (lon <= lon_max))
        rows = np.flatnonzero((lat >= lat_min) & (lat <= lat_max))
        if not len(rows) or not len(cols):
            raise ValueError("H9 data do not intersect the 80–170 E, 0–60 N domain.")
        row_slice = slice(int(rows[0]), int(rows[-1]) + 1)
        col_slice = slice(int(cols[0]), int(cols[-1]) + 1)
        variable = nc.variables["tbb_13"]
        if variable.ndim == 2:
            raw = variable[row_slice, col_slice]
        elif variable.ndim == 3 and variable.shape[0] == 1:
            raw = variable[0, row_slice, col_slice]
        else:
            raise ValueError("Expected tbb_13(lat, lon) or tbb_13(1, lat, lon).")
        tb = np.ma.filled(np.ma.asarray(raw, dtype=np.float32), np.nan)
        lon, lat = lon[col_slice], lat[row_slice]
    if tb.shape != (len(lat), len(lon)):
        raise ValueError("H9 brightness-temperature shape disagrees with its axes.")
    cold = np.isfinite(tb) & (tb < tb_threshold)
    labels, _ = label(cold, structure=np.ones((3, 3), dtype=np.int8))
    if min_mcs_pixels > 1:
        ids, counts = np.unique(labels, return_counts=True)
        small = ids[(ids > 0) & (counts < min_mcs_pixels)]
        if small.size:
            labels[np.isin(labels, small)] = 0
    return lon, lat, tb, labels


def spatial_metadata(tb_threshold, min_mcs_pixels):
    """Metadata stored with each new event to prevent mixing incompatible IDs."""
    return {
        "spatial_method": SPATIAL_METHOD,
        **dict(zip(CLOUD_BOUND_COLUMNS, CLOUD_BOUNDS)),
        "cloud_tb_threshold": float(tb_threshold),
        "cloud_min_pixels": int(min_mcs_pixels),
    }


def validate_cloud_metadata(events, tb_threshold, min_mcs_pixels):
    """Refuse legacy or mismatched tables rather than silently reidentify clouds."""
    expected = spatial_metadata(tb_threshold, min_mcs_pixels)
    for column, value in expected.items():
        if column not in events.columns:
            raise ValueError(
                f"Missing {column}: regenerate the event table with the main.py "
                "in this workspace; old full-disk cloud IDs are incompatible."
            )
        if isinstance(value, str):
            valid = events[column].eq(value).all()
        else:
            values = np.asarray(events[column], dtype=float)
            valid = np.isfinite(values).all() and np.allclose(values, value)
        if not valid:
            raise ValueError(
                f"Cloud configuration mismatch for {column}; "
                "main, tracking and review must use the same cloud definition."
            )
