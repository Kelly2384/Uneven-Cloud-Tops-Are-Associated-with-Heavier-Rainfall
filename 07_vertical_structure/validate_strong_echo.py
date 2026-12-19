"""Compute strong-echo diagnostics from the original Figure 3 pixel sample."""

import sys
import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import Normalize
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from study_config import add_study_args, config_from_args

from collect_radar_statistics import matched_ids, TB_EDGES, SD_EDGES
from bin_reflectivity import radar_profiles

SHAPE = (4, 3)
THRESHOLD_DBZ = 40.0
PPI = 600


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def collect(config):
    baseline, = config.products("tb_sd_joint_stats.npz")
    selected_n = np.zeros(SHAPE, dtype=np.int64)
    radar_n = np.zeros(SHAPE, dtype=np.int64)
    strong_n = np.zeros(SHAPE, dtype=np.int64)
    profile_n = np.zeros(SHAPE, dtype=np.int64)
    profile_strong_n = np.zeros(SHAPE, dtype=np.int64)
    tops = [[[] for _ in range(3)] for _ in range(4)]
    audit = []
    monthly = {}
    negative_fill_gates = 0
    for month in config.months:
        counts = {"matched": 0, "valid_radar": 0, "strong_echo": 0, "figure3_profile_valid": 0}
        path = config.matched_file(month)
        with h5py.File(path, "r") as matched:
            for index, key in enumerate(sorted(matched), 1):
                group = matched[key]
                ids, tb_group, sd_group = matched_ids(group)
                if not len(ids):
                    continue
                height = np.asarray(group["height"][:, ids], dtype=np.float32) / 1000.0
                ze = np.asarray(group["ze"][:, ids], dtype=np.float32)
                negative_fill_gates += int(np.sum(np.isfinite(ze) & (ze < -100)))
                profile = radar_profiles(height, ze)
                profile_valid = np.sum(np.isfinite(profile), axis=0) >= 20
                # Occurrence uses every matched pixel with a valid native gate,
                # preserving shallow and weak-echo pixels in its denominator.
                native_valid = np.isfinite(height) & np.isfinite(ze) & (height >= 0)
                valid = np.any(native_valid, axis=0)
                # Use native radar gates, preserving isolated strong gates.
                strong_gate = (np.isfinite(height) & np.isfinite(ze)
                               & (height >= 0) & (ze >= THRESHOLD_DBZ))
                top = np.max(np.where(strong_gate, height, -np.inf), axis=0)
                has_strong = valid & np.isfinite(top)
                counts["matched"] += len(ids)
                counts["valid_radar"] += int(valid.sum())
                counts["strong_echo"] += int(has_strong.sum())
                counts["figure3_profile_valid"] += int(profile_valid.sum())
                for t in range(4):
                    for s in range(3):
                        same = (tb_group == t) & (sd_group == s)
                        n = int(same.sum())
                        if n == 0:
                            continue
                        good = same & valid
                        strong = same & has_strong
                        nr = int(good.sum())
                        ns = int(strong.sum())
                        selected_n[t, s] += n
                        radar_n[t, s] += nr
                        strong_n[t, s] += ns
                        profile_n[t, s] += int((same & profile_valid).sum())
                        profile_strong_n[t, s] += int((strong & profile_valid).sum())
                        if ns:
                            tops[t][s].append(top[strong])
                        audit.append({
                            "month": month, "overpass": key,
                            "tb_avg_low_k": float(TB_EDGES[t]),
                            "tb_avg_high_k": float(TB_EDGES[t + 1]),
                            "tb_sd_low_k": float(SD_EDGES[s]),
                            "tb_sd_high_k": float(SD_EDGES[s + 1]),
                            "matched_n": n, "valid_radar_n": nr,
                            "strong_echo_n": ns,
                            "figure3_profile_valid_n": int((same & profile_valid).sum()),
                        })
                if index % 100 == 0:
                    print(month, "processed", index, "overpasses", flush=True)
        monthly[month] = counts
        print(month, counts, flush=True)

    with np.load(baseline) as reference:
        np.testing.assert_array_equal(selected_n, reference["selected_n"])
        np.testing.assert_array_equal(profile_n, reference["radar_n"])
    assert np.all(strong_n <= radar_n)
    assert np.all(radar_n <= selected_n)
    assert negative_fill_gates == 0, (
        "Unexpected finite reflectivity fill values require investigation", negative_fill_gates)

    rows = []
    quantiles = np.full((4, 3, 3), np.nan)
    for t in range(4):
        for s in range(3):
            values = np.concatenate(tops[t][s]) if tops[t][s] else np.array([])
            assert len(values) == strong_n[t, s]
            if len(values):
                quantiles[t, s] = np.percentile(values, [25, 50, 75])
            p25, p50, p75 = quantiles[t, s]
            rows.append({
                "tb_avg_low_k": float(TB_EDGES[t]),
                "tb_avg_high_k": float(TB_EDGES[t + 1]),
                "tb_sd_low_k": float(SD_EDGES[s]),
                "tb_sd_high_k": float(SD_EDGES[s + 1]),
                "matched_n": int(selected_n[t, s]),
                "valid_radar_n": int(radar_n[t, s]),
                "radar_invalid_n": int(selected_n[t, s] - radar_n[t, s]),
                "figure3_profile_valid_n": int(profile_n[t, s]),
                "figure3_profile_strong_echo_n": int(profile_strong_n[t, s]),
                "figure3_profile_strong_echo_percent": float(100 * profile_strong_n[t, s] / profile_n[t, s]) if profile_n[t, s] else None,
                "strong_echo_n": int(strong_n[t, s]),
                "no_strong_echo_n": int(radar_n[t, s] - strong_n[t, s]),
                "strong_echo_percent": float(100 * strong_n[t, s] / radar_n[t, s])
                if radar_n[t, s] else None,
                "conditional_top_p25_km": float(p25) if np.isfinite(p25) else None,
                "conditional_top_p50_km": float(p50) if np.isfinite(p50) else None,
                "conditional_top_p75_km": float(p75) if np.isfinite(p75) else None,
                "conditional_top_iqr_km": float(p75 - p25) if np.isfinite(p50) else None,
                "zero_degree_exceedance_percent": None,
                "zero_degree_metric_status": "not_computed_missing_full_sample_freezing_level",
            })
    write_csv(config.work_dir / "strong_echo_group_statistics.csv", rows)
    write_csv(config.work_dir / "strong_echo_overpass_counts.csv", audit)
    np.savez_compressed(config.work_dir / "strong_echo_statistics.npz",
                        matched_n=selected_n, radar_n=radar_n,
                        strong_n=strong_n, top_quantiles_km=quantiles,
                        figure3_profile_n=profile_n,
                        figure3_profile_strong_n=profile_strong_n)
    details = {
        "months": monthly,
        "sample": "Same matched-pixel selection and groups as main Figure 3; matched and original profile-subset counts verified separately.",
        "domain": "90-150 E, 10-50 N; near-surface rain > 0.1 mm/h",
        "tb_avg_intervals": "[233,243), [243,253), [253,263), [263,273] K",
        "tb_sd_intervals": "[0,2), [2,6), [6,10] K",
        "radar_validity": "At least one finite native reflectivity gate with finite nonnegative height. The >=20 valid 0.25-km height-bin criterion used for Figure 3 median profiles is audited separately and is not imposed on echo occurrence.",
        "occurrence_denominator": "All valid-radar pixels in each group, including pixels without any >=40 dBZ native gate.",
        "echo_top": "Maximum nonnegative native radar-gate height with finite reflectivity >=40 dBZ; conditional on strong-echo occurrence and valid radar profile.",
        "height_reference": "Native PMR height, converted from m to km, matching Figure 3.",
        "freezing_level_status": "Skipped at the user request because full-sample zero-degree heights are unavailable.",
        "rows": rows,
    }
    (config.work_dir / "strong_echo_results.json").write_text(
        json.dumps(details, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    return radar_n, strong_n, quantiles


def draw(radar_n, strong_n, quantiles, output_dir):
    plt.rcParams.update({
        "font.family": "Arial", "mathtext.fontset": "cm", "font.size": 12,
        "pdf.fonttype": 42, "axes.linewidth": 0.9,
    })
    occurrence = np.divide(100 * strong_n, radar_n,
                           out=np.full(SHAPE, np.nan), where=radar_n > 0)
    values = (occurrence, quantiles[:, :, 1])
    fig = plt.figure(figsize=(10.4, 4.8), dpi=PPI)
    lefts = (0.105, 0.550)
    width = 0.39
    axes = [fig.add_axes([left, 0.30, width, 0.58]) for left in lefts]
    bars = [fig.add_axes([left + 0.025, 0.14, width - 0.05, 0.030])
            for left in lefts]
    specs = (
        ("(a) ≥40-dBZ echo occurrence", "Occurrence (%)", "YlOrRd"),
        ("(b) Conditional 40-dBZ echo-top height", "Median echo-top height (km)", "YlGnBu"),
    )
    for i, (ax, bar, field, spec) in enumerate(zip(axes, bars, values, specs, strict=True)):
        title, unit, palette = spec
        cmap = plt.get_cmap(palette).copy()
        cmap.set_bad("white")
        maximum = float(np.nanmax(field)) if np.any(np.isfinite(field)) else 1
        # Round upward for readable ticks while retaining a zero baseline.
        maximum = max(2.0, 2.0 * np.ceil(maximum / 2.0))
        if i == 1:
            finite = field[np.isfinite(field)]
            assert np.all((finite >= 3.0) & (finite <= 5.0))
            norm = Normalize(3.0, 5.0)
        else:
            norm = Normalize(0, maximum)
        image = ax.pcolormesh(np.arange(4) - .5, np.arange(5) - .5,
                             np.ma.masked_invalid(field), cmap=cmap, norm=norm)
        ax.set_xlim(-.5, 2.5)
        ax.set_ylim(3.5, -.5)
        ax.set_xticks(range(3), ["0–2", "2–6", "6–10"])
        ax.set_yticks(range(4), ["233–243", "243–253", "253–263", "263–273"])
        ax.set_xlabel(r"TB$_{\mathrm{sd}}$ (K)", fontsize=13)
        if i == 0:
            ax.set_ylabel(r"TB$_{\mathrm{avg}}$ (K)", fontsize=13)
        else:
            ax.tick_params(axis="y", left=False, labelleft=False)
        ax.set_title(title, fontsize=12, loc="left", pad=8)
        ax.set_xticks(np.arange(-.5, 3, 1), minor=True)
        ax.set_yticks(np.arange(-.5, 4, 1), minor=True)
        ax.grid(which="minor", color="white", linewidth=1.2)
        ax.tick_params(which="minor", bottom=False, left=False)
        for t in range(4):
            for s in range(3):
                value = field[t, s]
                if not np.isfinite(value):
                    ax.text(s, t, "NA", ha="center", va="center")
                    continue
                red, green, blue, _ = cmap(norm(value))
                color = "white" if .299 * red + .587 * green + .114 * blue < .5 else "#222222"
                label = f"{value:.1f}%" if i == 0 else f"{value:.2f}"
                count = (f"{strong_n[t,s]:,}/{radar_n[t,s]:,}" if i == 0
                         else f"n={strong_n[t,s]:,}")
                ax.text(s, t - .13, label, ha="center", va="center",
                        fontsize=12, color=color)
                ax.text(s, t + .21, count, ha="center", va="center",
                        fontsize=7.8, color=color)
        cbar = fig.colorbar(image, cax=bar, orientation="horizontal")
        if i == 1:
            cbar.set_ticks([3, 3.5, 4, 4.5, 5])
            cbar.set_ticklabels(["3", "3.5", "4", "4.5", "5"])
        cbar.set_label(unit, fontsize=11.5, labelpad=3)
        cbar.ax.tick_params(labelsize=10, pad=2)
    for extension in ("png", "pdf"):
        fig.savefig(output_dir / f"Strong_Echo_40dBZ_Diagnostics.{extension}",
                    dpi=PPI, bbox_inches="tight", pad_inches=.10, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    add_study_args(parser)
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()
    config = config_from_args(parser, args)
    if args.plot_only:
        product, = config.products("strong_echo_statistics.npz", allow_reference=True)
        with np.load(product) as data:
            radar_n, strong_n, quantiles = (data[k] for k in
                                          ("radar_n", "strong_n", "top_quantiles_km"))
    else:
        radar_n, strong_n, quantiles = collect(config)
    config.output_dir.mkdir(parents=True, exist_ok=True)
    draw(radar_n, strong_n, quantiles, config.output_dir)
    print("Validated group counts against Figure 3; saved diagnostics.", flush=True)


if __name__ == "__main__":
    main()
