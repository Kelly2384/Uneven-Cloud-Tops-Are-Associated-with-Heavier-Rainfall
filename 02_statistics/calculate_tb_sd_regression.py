"""Calculate manuscript Table 1 regression statistics from JJA clean files."""

from __future__ import annotations

import sys
import json
from pathlib import Path

import h5py
import numpy as np
from scipy.stats import linregress, t

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from study_config import parse_study_args

PHASE_BINS = ((213.0, 233.0), (233.0, 253.0),
              (253.0, 273.0), (273.0, 293.0))


def main():
    config = parse_study_args()
    config.work_dir.mkdir(parents=True, exist_ok=True)
    output_json = config.work_dir / "table1_regression_results.json"
    fields = {key: [] for key in ("tb_mean", "tb_std", "rain")}
    for month in config.months:
        path = config.matched_file(month)
        with h5py.File(path, "r") as source:
            for key in source:
                group = source[key]
                # Preserve source precision at the phase-bin boundaries.
                lon = np.asarray(group["lon"][:], dtype=np.float64)
                lat = np.asarray(group["lat"][:], dtype=np.float64)
                tb_mean = np.asarray(group["tb_mean"][:], dtype=np.float64)
                tb_std = np.asarray(group["tb_std"][:], dtype=np.float64)
                rain = np.asarray(group["precip_near_surface"][:], dtype=np.float64)
                valid = (
                    np.isfinite(lon) & np.isfinite(lat)
                    & np.isfinite(tb_mean) & np.isfinite(tb_std)
                    & np.isfinite(rain)
                    & (lon >= 90.0) & (lon <= 150.0)
                    & (lat >= 10.0) & (lat <= 50.0)
                    & (rain > 0.1)
                )
                fields["tb_mean"].append(tb_mean[valid])
                fields["tb_std"].append(tb_std[valid])
                fields["rain"].append(rain[valid])
    values = {key: np.concatenate(parts) for key, parts in fields.items()}

    rows = []
    for lower, upper in PHASE_BINS:
        selected = ((values["tb_mean"] >= lower)
                    & (values["tb_mean"] < upper))
        x = values["tb_std"][selected].astype(np.float64)
        y = np.log10(values["rain"][selected].astype(np.float64))
        fit = linregress(x, y)
        critical = t.ppf(0.975, len(x) - 2)
        rows.append({
            "lower_tb_avg_k": lower,
            "upper_tb_avg_k": upper,
            "coefficient": 10.0 ** fit.intercept,
            "slope": fit.slope,
            "ci_low": fit.slope - critical * fit.stderr,
            "ci_high": fit.slope + critical * fit.stderr,
            "p_value": fit.pvalue,
            "pearson_r": fit.rvalue,
            "n": int(len(x)),
        })
    result = {
        "months": list(config.months),
        "domain": [90.0, 150.0, 10.0, 50.0],
        "rain_filter_mm_h": "> 0.1",
        "regression": "log10(rain) = intercept + slope * TB_SD",
        "tb_sd_cap": None,
        "rows": rows,
    }
    output_json.write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(output_json)


if __name__ == "__main__":
    main()
