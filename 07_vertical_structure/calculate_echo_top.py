"""Recompute conditional native-gate echo tops using inclusive 20/40-dBZ thresholds."""

import sys
import csv
import json
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from study_config import parse_study_args

from collect_radar_statistics import matched_ids, TB_EDGES, SD_EDGES

THRESHOLDS = (20.0, 40.0)


def main():
    config = parse_study_args()
    baseline, strong_echo = config.products("tb_sd_joint_stats.npz", "strong_echo_statistics.npz")
    selected_n = np.zeros((4, 3), dtype=np.int64)
    native_n = np.zeros((4, 3), dtype=np.int64)
    echo_n = np.zeros((2, 4, 3), dtype=np.int64)
    pieces = [[[[] for _ in range(3)] for _ in range(4)] for _ in THRESHOLDS]
    monthly = {}
    for month in config.months:
        counts = {"matched_n": 0, "valid_native_n": 0, "ge20_n": 0, "ge40_n": 0}
        path = config.matched_file(month)
        with h5py.File(path, "r") as matched:
            for index, key in enumerate(sorted(matched), 1):
                group = matched[key]
                ids, tb_group, sd_group = matched_ids(group)
                if not len(ids):
                    continue
                height = np.asarray(group["height"][:, ids], dtype=np.float32) / 1000.0
                ze = np.asarray(group["ze"][:, ids], dtype=np.float32)
                valid_gate = np.isfinite(height) & np.isfinite(ze) & (height >= 0)
                native_valid = np.any(valid_gate, axis=0)
                tops = []
                for threshold in THRESHOLDS:
                    tops.append(np.max(np.where(valid_gate & (ze >= threshold),
                                                height, -np.inf), axis=0))
                assert np.all(tops[1] <= tops[0])
                counts["matched_n"] += len(ids)
                counts["valid_native_n"] += int(native_valid.sum())
                counts["ge20_n"] += int(np.isfinite(tops[0]).sum())
                counts["ge40_n"] += int(np.isfinite(tops[1]).sum())
                for t in range(4):
                    for s in range(3):
                        same = (tb_group == t) & (sd_group == s)
                        selected_n[t, s] += int(same.sum())
                        native_n[t, s] += int((same & native_valid).sum())
                        for k, top in enumerate(tops):
                            values = top[same & np.isfinite(top)]
                            echo_n[k, t, s] += len(values)
                            if len(values):
                                pieces[k][t][s].append(values)
                if index % 100 == 0:
                    print(month, "processed", index, "overpasses", flush=True)
        monthly[month] = counts
        print(month, counts, flush=True)

    quantiles = np.full((2, 4, 3, 3), np.nan)
    for k in range(2):
        for t in range(4):
            for s in range(3):
                if pieces[k][t][s]:
                    values = np.concatenate(pieces[k][t][s])
                    assert len(values) == echo_n[k, t, s]
                    quantiles[k, t, s] = np.percentile(values, [25, 50, 75])
    with np.load(baseline) as source:
        data = {key: source[key].copy() for key in source.files}
    np.testing.assert_array_equal(selected_n, data["selected_n"])
    assert np.all(echo_n[0] >= data["top_n"])
    old20_n = data["top_n"].copy()
    old20_med = data["top_med"].copy()
    with np.load(strong_echo) as check:
        np.testing.assert_array_equal(native_n, check["radar_n"])
        np.testing.assert_array_equal(echo_n[1], check["strong_n"])
        np.testing.assert_allclose(quantiles[1], check["top_quantiles_km"], rtol=0, atol=1e-7)

    data.update(
        top_n=echo_n[0], top_med=quantiles[0, :, :, 1],
        top_p25=quantiles[0, :, :, 0], top_p75=quantiles[0, :, :, 2],
        native_valid_n=native_n, echo_n=echo_n, echo_top_quantiles_km=quantiles,
        thresholds_dbz=np.asarray(THRESHOLDS), old_gt20_top_n=old20_n,
        old_gt20_top_med=old20_med)
    np.savez_compressed(config.work_dir / "figure3_combined_stats.npz", **data)
    rows = []
    for k, threshold in enumerate(THRESHOLDS):
        for t in range(4):
            for s in range(3):
                p25, p50, p75 = quantiles[k, t, s]
                rows.append({
                    "threshold_dbz": threshold,
                    "tb_avg_low_k": TB_EDGES[t], "tb_avg_high_k": TB_EDGES[t + 1],
                    "tb_sd_low_k": SD_EDGES[s], "tb_sd_high_k": SD_EDGES[s + 1],
                    "matched_n": selected_n[t, s], "valid_native_n": native_n[t, s],
                    "echo_n": echo_n[k, t, s],
                    "occurrence_percent": 100 * echo_n[k, t, s] / native_n[t, s],
                    "conditional_top_p25_km": p25, "conditional_top_p50_km": p50,
                    "conditional_top_p75_km": p75, "conditional_top_iqr_km": p75 - p25,
                })
    with (config.work_dir / "echo_threshold_statistics.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    details = {
        "threshold_rule": "Native radar reflectivity >= threshold, at finite nonnegative native gate height.",
        "height_statistic": "Maximum qualifying gate height for each pixel, then pooled pixel percentiles within each brightness-temperature group.",
        "occurrence_denominator": "Every matched pixel with at least one valid native radar gate, including pixels without a threshold echo.",
        "group_intervals": "Same as original Figure 3, final upper bounds 273 K and 10 K included.",
        "months": monthly,
        "previous_gt20_n": int(old20_n.sum()), "new_ge20_n": int(echo_n[0].sum()),
        "largest_20_median_change_km": float(np.nanmax(np.abs(old20_med - quantiles[0, :, :, 1]))),
        "validation": "Matched counts and >=40-dBZ statistics reproduced; CAPE and radar-profile statistics retained from validated Figure 3 arrays.",
    }
    (config.work_dir / "echo_methods_and_validation.json").write_text(json.dumps(details, indent=2), encoding="utf-8")
    print(json.dumps(details, indent=2), flush=True)


if __name__ == "__main__":
    main()
