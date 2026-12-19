"""Validate and calculate JJA 2024 East Asia land-sea statistics.

The source v3 files are read only.  The lightweight land-sea files are checked
against both the v3 clean mask and the corresponding clean H5 before any
statistics are calculated.
"""
from __future__ import annotations

import sys
import csv
import json
from pathlib import Path

import h5py
import numpy as np
from scipy.stats import linregress, t


TB_AVG_BINS = ((213.0, 233.0), (233.0, 253.0),
               (253.0, 273.0), (273.0, 293.0))
CLASS_NAMES = {-1: "Unknown", 0: "Ocean", 1: "Land", 2: "Coastal/mixed"}
CORE_ALIGNMENT_FIELDS = ("lon", "lat", "tb_min")
MIN_DISPLAY_COUNT = 20

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from study_config import parse_study_args

def same_values(left: np.ndarray, right: np.ndarray) -> bool:
    if left.dtype.kind in "fc" or right.dtype.kind in "fc":
        return bool(np.array_equal(left, right, equal_nan=True))
    return bool(np.array_equal(left, right))


def validate_month(config, month: str) -> dict:
    month_dir = config.matched_root / month
    source_path = month_dir / f"merge_data_{month}_v3.h5"
    clean_path = month_dir / f"merge_data_{month}_clean.h5"
    surface_path = config.surface_file(month)
    for path in (source_path, clean_path, surface_path):
        if not path.is_file():
            raise FileNotFoundError(path)

    report = {
        "month": month,
        "source_v3": str(source_path),
        "clean_h5": str(clean_path),
        "surface_h5": str(surface_path),
        "status": "PASS",
        "groups": 0,
        "source_records": 0,
        "clean_records": 0,
        "dropped_records": 0,
        "surface_records": 0,
        "class_counts_all_records": {},
        "unknown_percent_all_records": None,
    }
    class_counts = {code: 0 for code in CLASS_NAMES}

    with (
        h5py.File(source_path, "r") as source,
        h5py.File(clean_path, "r") as clean,
        h5py.File(surface_path, "r") as surface,
    ):
        source_groups = list(source.keys())
        clean_groups = list(clean.keys())
        surface_groups = list(surface.keys())
        if not (source_groups == clean_groups == surface_groups):
            raise RuntimeError(f"{month}: group names/order differ among v3, clean, and land-sea files")
        if not bool(surface.attrs.get("tb_min_clean_filter_applied", False)):
            raise RuntimeError(f"{month}: land-sea file does not declare the clean filter")

        report["groups"] = len(clean_groups)
        for key in clean_groups:
            gs, gc, gl = source[key], clean[key], surface[key]
            source_tb_min = np.asarray(gs["tb_min"][:])
            expected_index = np.flatnonzero(
                ~np.isclose(source_tb_min, 96.86, atol=0.01)
            )
            actual_index = np.asarray(gl["source_index"][:], dtype=np.int64)
            if not np.array_equal(actual_index, expected_index):
                raise RuntimeError(f"{month}/{key}: source_index does not match the clean mask")

            n_source = source_tb_min.size
            n_clean = int(gc["tb_mean"].shape[0])
            if n_clean != expected_index.size:
                raise RuntimeError(f"{month}/{key}: clean length differs from the v3 clean mask")
            if int(gl.attrs.get("records_after_clean_filter", -1)) != n_clean:
                raise RuntimeError(f"{month}/{key}: records_after_clean_filter is incorrect")

            for field in CORE_ALIGNMENT_FIELDS:
                expected = np.asarray(gs[field][:])[expected_index]
                actual = np.asarray(gc[field][:])
                if not same_values(actual, expected):
                    raise RuntimeError(f"{month}/{key}: clean {field} values are not aligned")

            for name, dataset in gc.items():
                shape = dataset.shape
                aligned_length = shape[0] if len(shape) == 1 else shape[-1]
                if aligned_length != n_clean:
                    raise RuntimeError(f"{month}/{key}: clean dataset {name} has inconsistent length")
            for name, dataset in gl.items():
                if dataset.shape != (n_clean,):
                    raise RuntimeError(f"{month}/{key}: land-sea dataset {name} has shape {dataset.shape}")

            land = np.asarray(gl["land_fraction"][:], dtype=np.float64)
            ocean = np.asarray(gl["ocean_fraction"][:], dtype=np.float64)
            mixed = np.asarray(gl["mixed_fraction"][:], dtype=np.float64)
            surface_class = np.asarray(gl["surface_class"][:], dtype=np.int8)
            known = np.isfinite(land) & np.isfinite(ocean) & np.isfinite(mixed)
            if np.any((land[known] < 0) | (land[known] > 1)):
                raise RuntimeError(f"{month}/{key}: invalid land fractions")
            if np.any((ocean[known] < 0) | (ocean[known] > 1)):
                raise RuntimeError(f"{month}/{key}: invalid ocean fractions")
            if np.any((mixed[known] < 0) | (mixed[known] > 1)):
                raise RuntimeError(f"{month}/{key}: invalid mixed fractions")
            if not np.allclose(land[known] + ocean[known] + mixed[known], 1.0, atol=2e-6):
                raise RuntimeError(f"{month}/{key}: known class fractions do not sum to one")
            expected_class = np.full(n_clean, -1, dtype=np.int8)
            expected_class[known] = 2
            expected_class[known & (land >= 0.8)] = 1
            expected_class[known & (ocean >= 0.8)] = 0
            if not np.array_equal(surface_class, expected_class):
                raise RuntimeError(f"{month}/{key}: surface_class does not match the 0.8 rule")

            report["source_records"] += n_source
            report["clean_records"] += n_clean
            report["surface_records"] += surface_class.size
            report["dropped_records"] += n_source - n_clean
            for code in class_counts:
                class_counts[code] += int(np.sum(surface_class == code))

        clean_attr_dropped = int(clean.attrs.get("dropped_total", -1))
        clean_attr_kept = int(clean.attrs.get("records_kept", -1))
        if clean_attr_dropped != report["dropped_records"]:
            raise RuntimeError(f"{month}: clean root dropped_total is inconsistent")
        if clean_attr_kept != report["clean_records"]:
            raise RuntimeError(f"{month}: clean root records_kept is inconsistent")

    report["class_counts_all_records"] = {
        CLASS_NAMES[code]: count for code, count in class_counts.items()
    }
    report["unknown_percent_all_records"] = (
        100.0 * class_counts[-1] / report["surface_records"]
    )
    return report


def read_analysis_arrays(config):
    parts = {key: [] for key in ("month", "tb_mean", "tb_std", "rain", "surface_class")}
    monthly_counts = []
    for month in config.months:
        clean_path = config.matched_file(month)
        surface_path = config.surface_file(month)
        month_classes = {code: 0 for code in CLASS_NAMES}
        with h5py.File(clean_path, "r") as clean, h5py.File(surface_path, "r") as surface:
            for key in clean:
                gc, gl = clean[key], surface[key]
                lon = np.asarray(gc["lon"][:], dtype=np.float64)
                lat = np.asarray(gc["lat"][:], dtype=np.float64)
                tb_mean = np.asarray(gc["tb_mean"][:], dtype=np.float64)
                tb_std = np.asarray(gc["tb_std"][:], dtype=np.float64)
                rain = np.asarray(gc["precip_near_surface"][:], dtype=np.float64)
                surface_class = np.asarray(gl["surface_class"][:], dtype=np.int8)
                valid = (
                    np.isfinite(lon) & np.isfinite(lat)
                    & np.isfinite(tb_mean) & np.isfinite(tb_std) & np.isfinite(rain)
                    & (lon >= 90.0) & (lon <= 150.0)
                    & (lat >= 10.0) & (lat <= 50.0)
                    & (rain > 0.1)
                    & (tb_mean >= 213.0) & (tb_mean < 293.0)
                )
                if not np.any(valid):
                    continue
                selected_class = surface_class[valid]
                count = int(np.sum(valid))
                parts["month"].append(np.full(count, month, dtype="U6"))
                parts["tb_mean"].append(tb_mean[valid])
                parts["tb_std"].append(tb_std[valid])
                parts["rain"].append(rain[valid])
                parts["surface_class"].append(selected_class)
                for code in month_classes:
                    month_classes[code] += int(np.sum(selected_class == code))
        month_total = sum(month_classes.values())
        for code, count in month_classes.items():
            monthly_counts.append({
                "period": month,
                "surface_class": CLASS_NAMES[code],
                "code": code,
                "n": count,
                "percent": 100.0 * count / month_total,
            })

    arrays = {key: np.concatenate(value) for key, value in parts.items()}
    combined_total = len(arrays["rain"])
    for code in CLASS_NAMES:
        count = int(np.sum(arrays["surface_class"] == code))
        monthly_counts.append({
            "period": config.period,
            "surface_class": CLASS_NAMES[code],
            "code": code,
            "n": count,
            "percent": 100.0 * count / combined_total,
        })
    return arrays, monthly_counts


def calculate_regressions(arrays: dict[str, np.ndarray]) -> list[dict]:
    rows = []
    for code in (0, 1, 2):
        for lower, upper in TB_AVG_BINS:
            selected = (
                (arrays["surface_class"] == code)
                & (arrays["tb_mean"] >= lower) & (arrays["tb_mean"] < upper)
            )
            x = arrays["tb_std"][selected]
            y = np.log10(arrays["rain"][selected])
            if len(x) < 3:
                raise RuntimeError(f"Too few samples for {CLASS_NAMES[code]} {lower}-{upper} K")
            fit = linregress(x, y)
            critical = t.ppf(0.975, len(x) - 2)
            rows.append({
                "surface_class": CLASS_NAMES[code],
                "code": code,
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
    return rows


def calculate_figure_data(arrays: dict[str, np.ndarray]) -> list[dict]:
    x_edges = np.linspace(200.0, 300.0, 40)
    y_edges = np.linspace(float(np.nanmin(arrays["tb_std"])), 15.0, 40)
    rows = []
    for code in (0, 1):
        class_mask = arrays["surface_class"] == code
        x_index = np.digitize(arrays["tb_mean"][class_mask], x_edges) - 1
        y_index = np.digitize(arrays["tb_std"][class_mask], y_edges) - 1
        rain = arrays["rain"][class_mask]
        for i in range(len(x_edges) - 1):
            for j in range(len(y_edges) - 1):
                selected = (x_index == i) & (y_index == j)
                n = int(np.sum(selected))
                rows.append({
                    "surface_class": CLASS_NAMES[code],
                    "code": code,
                    "tb_avg_lower_k": x_edges[i],
                    "tb_avg_upper_k": x_edges[i + 1],
                    "tb_sd_lower_k": y_edges[j],
                    "tb_sd_upper_k": y_edges[j + 1],
                    "n": n,
                    "mean_rain_mm_h": float(np.mean(rain[selected])) if n else None,
                    "displayed_n_ge_20": n >= MIN_DISPLAY_COUNT,
                })
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    config = parse_study_args()
    output = config.output_dir
    output.mkdir(parents=True, exist_ok=True)
    validation_file = output / "landsea_alignment_validation_JJA.json"
    validation = [validate_month(config, month) for month in config.months]
    validation_file.write_text(
        json.dumps({"months": validation},
                   ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    arrays, counts = read_analysis_arrays(config)
    regression = calculate_regressions(arrays)
    figure_data = calculate_figure_data(arrays)
    result = {
        "months": list(config.months),
        "domain": [90.0, 150.0, 10.0, 50.0],
        "rain_filter_mm_h": "> 0.1",
        "tb_avg_range_k": "[213, 293)",
        "surface_rule": (
            "land_fraction >= 0.8: land; ocean_fraction >= 0.8: ocean; "
            "otherwise coastal/mixed; no valid mask: unknown"
        ),
        "regression": "log10(rain) = intercept + slope * TB_SD",
        "total": int(len(arrays["rain"])),
        "counts": counts,
        "rows": regression,
        "figure_data": figure_data,
        "validation_file": str(validation_file),
    }
    (output / "landsea_table_JJA_EastAsia_results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    write_csv(output / "landsea_sample_counts_JJA_EastAsia.csv", counts)
    write_csv(output / "landsea_regression_JJA_EastAsia.csv", regression)
    write_csv(output / "landsea_figure_data_JJA_EastAsia.csv", figure_data)

    for item in validation:
        print(
            item["month"], item["status"],
            f"groups={item['groups']}",
            f"clean={item['clean_records']:,}",
            f"dropped={item['dropped_records']:,}",
            f"unknown={item['unknown_percent_all_records']:.4f}%",
            flush=True,
        )
    print(f"Selected analysis samples: {len(arrays['rain']):,}", flush=True)
    for row in counts:
        if row["period"] == config.period:
            print(row, flush=True)
    for row in regression:
        print(
            row["surface_class"],
            f"{row['lower_tb_avg_k']:.0f}-{row['upper_tb_avg_k']:.0f} K",
            f"slope={row['slope']:.5f}",
            f"CI=[{row['ci_low']:.5f}, {row['ci_high']:.5f}]",
            f"r={row['pearson_r']:.4f}",
            f"p={row['p_value']:.3g}",
            f"n={row['n']:,}",
            flush=True,
        )


if __name__ == "__main__":
    main()
