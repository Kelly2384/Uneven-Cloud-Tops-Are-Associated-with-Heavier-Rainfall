"""PMR reflectivity profiles on the published height grid."""

import numpy as np


PROFILE_HEIGHT_KM = np.arange(0, 10.01, 0.25)


def radar_profiles(height_km: np.ndarray, ze: np.ndarray) -> np.ndarray:
    """Mean Ze in 0.25-km bins for every pixel, vectorized within an overpass."""
    n_pixels = ze.shape[1]
    gate = np.rint(height_km / 0.25).astype(np.int32, copy=False)
    col = np.broadcast_to(np.arange(n_pixels, dtype=np.int64), gate.shape)
    valid = (
        np.isfinite(height_km) & np.isfinite(ze)
        & (gate >= 0) & (gate < len(PROFILE_HEIGHT_KM))
    )
    combined = gate[valid].astype(np.int64) * n_pixels + col[valid]
    size = len(PROFILE_HEIGHT_KM) * n_pixels
    sums = np.bincount(combined, weights=ze[valid], minlength=size).reshape(-1, n_pixels)
    counts = np.bincount(combined, minlength=size).reshape(-1, n_pixels)
    return np.divide(
        sums, counts, out=np.full_like(sums, np.nan, dtype=np.float32), where=counts > 0,
    )
