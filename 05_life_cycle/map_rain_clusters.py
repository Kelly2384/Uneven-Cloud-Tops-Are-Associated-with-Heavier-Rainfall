import numpy as np


def _axis_indices(coord, grid):
    """Return nearest grid indices and a validity mask for one axis."""
    n = len(grid)
    ascending = grid[0] <= grid[-1]
    if ascending:
        valid = (coord >= grid[0]) & (coord <= grid[-1])
        idx = np.searchsorted(grid, coord, side="left")
    else:
        valid = (coord <= grid[0]) & (coord >= grid[-1])
        grid_asc = grid[::-1]
        idx = n - np.searchsorted(grid_asc, coord, side="right")
    return np.clip(idx, 0, n - 1), valid


def remap_to_grid(lon_rc, lat_rc, lon2d, lat2d):
    """
    Map RC coordinates to the nearest H9 grid cell.

    Returns row/column indices plus a validity mask. Coordinates outside the
    grid range are marked invalid instead of being silently clipped to the
    grid edge.
    """
    lon_1d = lon2d[0, :]
    lat_1d = lat2d[:, 0]

    col_idx, valid_lon = _axis_indices(lon_rc, lon_1d)
    row_idx, valid_lat = _axis_indices(lat_rc, lat_1d)
    valid = valid_lon & valid_lat

    # Nearest-neighbor correction, only for coordinates inside the grid.
    for i in range(len(lon_rc)):
        if not valid[i]:
            continue
        if col_idx[i] > 0 and abs(lon_rc[i] - lon_1d[col_idx[i] - 1]) < abs(lon_rc[i] - lon_1d[col_idx[i]]):
            col_idx[i] -= 1
        if row_idx[i] > 0 and abs(lat_rc[i] - lat_1d[row_idx[i] - 1]) < abs(lat_rc[i] - lat_1d[row_idx[i]]):
            row_idx[i] -= 1

    return row_idx, col_idx, valid
