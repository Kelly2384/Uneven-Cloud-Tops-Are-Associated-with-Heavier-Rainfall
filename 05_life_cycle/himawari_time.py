"""Exact 30-minute H9 slots and bounded nearest-time collocation."""

from datetime import datetime, timedelta
from functools import lru_cache
from pathlib import Path


def parse_time(name):
    parts = Path(name).name.split("_")
    return datetime.strptime(parts[2] + "_" + parts[3], "%Y%m%d_%H%M")


@lru_cache(maxsize=12)
def file_index(directory):
    """Snapshot a directory per process; never substitute a distant frame."""
    directory = Path(directory)
    result = {}
    if directory.is_dir():
        for path in sorted(directory.glob("*.nc")):
            try:
                when = parse_time(path.name)
            except (ValueError, IndexError):
                continue
            if when in result:
                raise ValueError(f"Multiple H9 images at {when}: {directory}")
            result[when] = str(path)
    return result


def month_directory(data_dir, when):
    root = Path(data_dir)
    if len(root.name) == 6 and root.name.isdigit():
        return root.parent / when.strftime("%Y%m")
    return root


def expected_path(data_dir, when):
    folder = month_directory(data_dir, when)
    return str(folder / f"NC_H09_{when:%Y%m%d_%H%M}_R21_FLDK.02401_02401.nc")


def nearest_frame(target, data_dir, max_delta_minutes=30):
    span = timedelta(minutes=max_delta_minutes)
    folders = {month_directory(data_dir, t) for t in (target - span, target, target + span)}
    candidates = {}
    for folder in folders:
        candidates.update(file_index(str(folder)))
    if not candidates:
        return None, None
    when = min(candidates, key=lambda t: (abs(t - target), t))
    delta = (when - target).total_seconds() / 60
    return (candidates[when] if abs(delta) <= max_delta_minutes else None), delta


def expected_frames(center, data_dir, n_steps=4, step_minutes=30):
    """Return ALL requested slots, with nonexistent paths marking missing files."""
    directions = []
    for sign in (1, -1):
        slots = []
        for step in range(1, n_steps + 1):
            when = center + timedelta(minutes=sign * step * step_minutes)
            path = file_index(str(month_directory(data_dir, when))).get(
                when, expected_path(data_dir, when))
            slots.append((when, path))
        directions.append(slots)
    return tuple(directions)
