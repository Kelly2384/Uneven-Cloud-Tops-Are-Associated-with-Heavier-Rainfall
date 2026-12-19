from pathlib import Path
import json
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from study_config import parse_study_args

from regression_inputs import fit, read_pixels, PHASES

def main():
    config = parse_study_args()
    output = config.output_dir
    output.mkdir(parents=True, exist_ok=True)
    pixels, monthly = read_pixels(config)
    reference_paths = tuple(config.reference_dir / name for name in
                            ("table1_regression_results.json", "tbmin_matched_reference.json"))
    checks = None
    if config.full_season and any(path.is_file() for path in reference_paths):
        reference, legacy = (json.loads(path.read_text(encoding="utf-8")) for path in reference_paths)
        if any(tuple(item["months"]) != config.months for item in (reference, legacy)):
            raise ValueError("Table S1(a) reference months do not match the requested season.")
        checks = list(zip(reference["rows"], legacy["rows"], PHASES, strict=True))
    rows = []
    for index, (low, high) in enumerate(PHASES):
        selected = (pixels["avg"] >= low) & (pixels["avg"] < high)
        rain = pixels["rain"][selected]
        sd_fit = fit(pixels["sd"][selected], rain)
        if checks is not None:
            old, matched, _ = checks[index]
            for predictor, actual, expected in (
                ("sd", sd_fit, old),
                ("minimum", fit(pixels["minimum"][selected], rain), matched["tb_min"]),
            ):
                assert actual["n"] == expected["n"], (low, predictor, actual["n"], expected["n"])
                for key in ("coefficient", "slope", "ci_low", "ci_high"):
                    np.testing.assert_allclose(actual[key], expected[key], rtol=1e-9, atol=1e-12)
            sd_fit = old
        cold = pixels["avg"][selected] - pixels["minimum"][selected]
        rows.append({"tb_sd": sd_fit, "delta_tb_cold": fit(cold, rain)})

    def cell(result, predictor):
        return (f"$R = {result['coefficient']:.3f} \\times 10^{{{result['slope']:.5f} {predictor}}}$ "
                f"[{result['ci_low']:.5f}, {result['ci_high']:.5f}]")

    lines = [
        "**Table 1(a). Fitted relationships between brightness-temperature metrics and near-surface rain rate by footprint-mean brightness temperature.**",
        "",
        "| TB_Avg (K) | TB_SD fitted relationship [95% CI for slope] | ΔTB_cold fitted relationship [95% CI for slope] | n |",
        "|---|---|---|---:|",
    ]
    for (low, high), row in zip(PHASES, rows, strict=True):
        old, cold = row["tb_sd"], row["delta_tb_cold"]
        lines.append(f"| [{low:g}, {high:g}) | {cell(old, 'T_{B,SD}')} | {cell(cold, 'D')} | {old['n']:,} |")
    lines += [
        "",
        "ΔTB_cold (D) is the footprint-mean brightness temperature minus the footprint-minimum brightness temperature (K), computed for each matched pixel. TB_SD is the footprint brightness-temperature standard deviation (K). R is near-surface rain rate (mm h⁻¹).",
        "",
        f"Fits use matched pixels from {config.period} within 90–150°E and 10–50°N (inclusive) with finite coordinates, brightness-temperature metrics and rain rate, and R > 0.1 mm h⁻¹. Within each left-closed, right-open TB_Avg interval, ordinary least squares fits log₁₀(R) = a + bx separately for each predictor. The fitted relationship is R = 10ᵃ × 10ᵇˣ. The two-sided 95% confidence interval for b is b ± t₀.₉₇₅,ₙ₋₂ × SE(b). Both fits use the same n pixels.",
    ]
    (output / "table_s1a.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (output / "table_s1a_results.json").write_text(json.dumps({"months": config.months, "monthly_counts": monthly, "rows": rows}, indent=2), encoding="utf-8")
    print("Wrote table_s1a.md and table_s1a_results.json")

if __name__ == "__main__":
    main()
