# Uneven Cloud Tops Are Associated with Heavier Rainfall

Code for the revised manuscript and supporting information. The analyses use FY-3G PMR and MERSI-RM observations from June–August 2024 over East Asia, with Himawari-9 tracking and ERA5 environmental fields. See [archive notes](archive_notes.md) for figure and table coverage, code provenance and items to verify before release.

## Modules

| Directory | Purpose |
| --- | --- |
| `01_collocation` | Match PMR and MERSI-RM observations and apply the matched-data quality filter. |
| `02_statistics` | Fit brightness-temperature and rain-rate relationships for Table S1(a). |
| `03_case_study` | Locate the Fig. 1 inputs and provide its case and plotting helpers. |
| `04_land_ocean` | Extract MERSI-RM land/ocean classes and compute Table S1(b). |
| `05_life_cycle` | Match and track cold-cloud systems, screen slope candidates, and compute Table S1(c) using the reviewed event list. |
| `06_environment` | Obtain ERA5 inputs, interpolate fields and calculate environmental group statistics. |
| `07_vertical_structure` | Compute reflectivity profiles, inclusive echo tops, strong-echo diagnostics and supplementary quartiles. |
| `08_figures` | Draw the manuscript and supporting figures from the inputs or archived group summaries. |

## Local setup

Use Python 3.11 or newer and install the packages with `python -m pip install -r requirements.txt`. The workflow uses NumPy, SciPy, pandas, h5py and netCDF4 for analysis, scikit-learn and SciPy for spatial matching, and Matplotlib, Cartopy, cmaps, cmcrameri, seaborn and Pillow for figures. Document export uses python-docx, ReportLab and pdfplumber. ERA5 download requires cdsapi and the user's local CDS configuration. Cartopy may need its own Natural Earth cache.

### Months and paths

The default is June–August 2024 in chronological order. Use `--months 202406`, `--months 202407 202408`, or `--months 202406 202407 202408` on the general analysis entry points. Use the same selection throughout a chain. The raw collocation command retains its single-month `--month` option. The inputs and event IDs for Figs. 1 and S2–S4 are fixed to the published examples. Only their file locations are configurable.

Run the examples from the repository root. Each command-line path option takes precedence over its corresponding environment variable. Defaults below are relative to the repository or to the resolved data root. Use local data directories that you control.

| Option | Environment variable | Default or layout |
| --- | --- | --- |
| `--data-root` | `STUDY_DATA_ROOT` | `data/` |
| `--matched-root` | `PMR_MERSI_DATA_ROOT` | `<data-root>/PMR_MERSI_merge/YYYYMM/merge_data_YYYYMM_{v3,clean}.h5` and the clean report beside each clean file |
| `--surface-root` | `STUDY_SURFACE_ROOT` | Matched root, with `YYYYMM/mersi_landsea_YYYYMM.h5` |
| `--mersi-root` | `STUDY_MERSI_ROOT` | `<data-root>/MERSI/YYYY/MM/` for land–ocean extraction |
| `--era5-root` | `STUDY_ERA5_ROOT` | `<data-root>/era5_2024_east_asia/` containing `cape_YYYYMM.nc` and `environment_YYYYMM.nc` |
| `--june-era5-root` | `STUDY_JUNE_ERA5_ROOT` | `<data-root>/era5_202406/`. If present, the corresponding historical `single_level.nc` and `pressure_levels.nc` take precedence for June. Standard monthly filenames are used when the historical files are absent. |
| `--himawari-root` | `STUDY_HIMAWARI_ROOT` | `<data-root>/himawari_9/YYYYMM/` |
| `--lifecycle-root` | `STUDY_LIFECYCLE_ROOT` | Matched root, with `YYYYMM/<run-tag>/` containing event, tracking and quality CSVs and `rc_pixels/` |
| `--work-dir` | `STUDY_WORK_DIR` | `work/`, with regenerated statistical intermediates and diagnostics under the selected period |
| `--output-dir` | `STUDY_OUTPUT_DIR` | `output/`, with generated figures, tables and reports under the selected period |
| `--reference-dir` | `STUDY_REFERENCE_DIR` | `derived_data/`, used as read-only reference input when available |

The work and output directories are bases. An identical period suffix such as `202407` or `202406_202407_202408` is appended for each command. Use another work base if comparing different input snapshots for the same months. Figure 3, S5 in `--plot-only` mode, and S6–S7 can use a complete set of full-season reference files when that set is absent from the work directory. The public package omits these reference files. Generate them with the steps below or provide authorized copies. A subset requires its own generated products. If a step finds only part of the required work set, generate the missing prerequisites or use a fresh work base.

For Fig. 1, use `--pmr-file` and `--mersi-dir` or set `FIG01_PMR` and `FIG01_MERSI_DIR`. Defaults use `PMR/240616/` and `MERSI/240616/` below the data root. For Figs. S2–S4, use `--pmr-dir` or `LIFECYCLE_PMR_DIR`, defaulting to `PMR/cloud_example/`. To read a regenerated lifecycle run, pass a repeatable `--run-tag YYYYMM=TAG` to the table or figure script. The defaults are the historical run tags listed in the [archive notes](archive_notes.md).

The published plotting styles use Arial. Provide the font locally if reproducing the final appearance. Table S1(c)'s PDF export takes `STUDY_FONT_DIR` for local `arial.ttf` and `arialbd.ttf`. Use `--no-pdf` when only the statistics and audit files are needed.

## Suggested run order

1. **Match and clean.** Run `python 01_collocation/collocate_pmr_mersi.py --month YYYYMM --pmr-dir <pmr> --mersi-dir <mersi> --output <matched-root>/YYYYMM/merge_data_YYYYMM_v3.h5` once per selected month. Use optional `--start-date`, `--end-date` and repeatable `--exclude-group` for documented subruns. Run `python 01_collocation/clean_collocation.py --input <monthly_v3.h5> --output <monthly_clean.h5>`. Existing matched and clean files can be used at these paths.
2. **Brightness temperature and surface type.** Run `02_statistics/calculate_table_s1a.py`. It checks any bundled full-season references as a pair and fits the selected clean data when they are absent or a subset is requested. For a separate regenerated TBsd summary, run `calculate_tb_sd_regression.py` in the same module. Run `04_land_ocean/classify_land_ocean.py` before `04_land_ocean/calculate_table_s1b.py`. To override explicit sidecar files or date bounds, use one `--months` value and the corresponding file or date options.
3. **Lifecycle.** Use existing tracking products or run `05_life_cycle/run_lifecycle_pipeline.py --months 202406 202407 202408 --run-name <new_tag>`, with the matching root and Himawari paths above. For slope screening, pass each month's event, tracking and quality CSVs, clean HDF5, Himawari-9 directory and `rc_pixels/` directory to `05_life_cycle/classify_life_cycle.py`. Its threshold remains 1 K h⁻¹. Run `calculate_table_s1c.py` with an authorized copy of the final reviewed `selected_cases.csv` and the matching run tags. The public package omits this list while sharing permission is unverified. Place your authorized copy in the reference directory or pass `--selected-cases`. Its Word formatter reads the resulting statistics from the same period output directory.
4. **ERA5 and radar.** Start with archived inputs or inspect the request plan with `06_environment/download_era5.py --months ...`. Downloading requires explicit `--execute`. Use the same months and work base for `07_vertical_structure/collect_radar_statistics.py`, `validate_strong_echo.py`, then `calculate_echo_top.py`. Next run `06_environment/calculate_environment.py` for S5 and `07_vertical_structure/export_iqr_tables.py` for S6–S7. `07_vertical_structure/audit_sample_counts.py` runs after the echo and environment steps, using the regenerated per-pixel environment cache locally.
5. **Figures.** Run the relevant entry points in `08_figures/` with the established paths. `plot_fig02.py` and `plot_fig_s01.py` read the chosen clean files. `plot_fig03.py` and `plot_fig_s06_s07.py` read completed statistics. Use `plot_fig_s05.py --plot-only` after producing the environment statistics or to use the full-season reference. Fig. 4 is an author-drawn Adobe schematic outside this code release.

For example, the following PowerShell commands select July and save its first radar statistics to `work/202407/`. The prerequisites are July clean PMR–MERSI and ERA5 CAPE data.

```powershell
$env:STUDY_DATA_ROOT = "path/to/study_inputs"
python 07_vertical_structure/collect_radar_statistics.py --months 202407
python 07_vertical_structure/validate_strong_echo.py --months 202407
python 07_vertical_structure/calculate_echo_top.py --months 202407
python 08_figures/plot_fig03.py --months 202407
```

## Derived data

The nine files below are retained locally in [`derived_data/`](derived_data/) for local reproduction. The [source map](source_map.csv) records the upstream artifacts and checksums. The file schemas and source artifacts were checked. Eight files contain study-generated group statistics. The ninth is the final event selection, limited to month, stage and track identifier. These files contain no source imagery, radar or ERA5 fields, or per-pixel records.

**Data release status.** See the separate [release review](derived_data_release.csv) for each file's source providers, status and outstanding permission check. The public GitHub snapshot includes only the README inside this directory. All nine files are excluded while redistribution permission is unverified. Only allowlist files confirmed for redistribution.

| File | Source and variables | Manuscript item | Upstream providers |
| --- | --- | --- | --- |
| `table1_regression_results.json` | Archived JJA clean-match regression, generated by `02_statistics/calculate_tb_sd_regression.py`. Each row gives TBavg limits in K, coefficient and slope for the rain-rate fit, 95% slope bounds, two-sided p-value, Pearson r and sample count n. The model is log10(R) = log10(coefficient) + slope × predictor. | Table S1(a), TBsd fit and reference check | NSMC/CMA FY-3G PMR and MERSI-RM |
| `tbmin_matched_reference.json` | Archived fits from the early matched-sample analysis. Each TBavg interval in K has `tb_sd` and `tb_min` fit records with coefficient, slope, confidence bounds, p-value, Pearson r, R² and n. The final script uses the records to verify the sample and fit calculation before fitting ΔTBcold = TBavg − TBmin. | Table S1(a), regression verification | NSMC/CMA FY-3G PMR and MERSI-RM |
| `selected_cases.csv` | Final author-reviewed lifecycle selection, with workstation path columns omitted. `month` is YYYYMM, `life_stage` is developing, mature or dissipating, and `track_id` joins the event and tracking tables. The file contains 272 final event selections. | Table S1(c) and the example events in Figs. S2–S4 | NSMC/CMA FY-3G and JMA Himawari-9 |
| `tb_sd_joint_stats.npz` | Baseline group summary generated by `07_vertical_structure/collect_radar_statistics.py`. `selected_n`, `cape_n`, `top_n`, `radar_n` and `height_n` count selected pixels, finite interpolated CAPE, historical >20 dBZ echo tops, qualifying profiles and valid values at each height. `cape_med` is in J kg⁻¹, `top_med` is in km, and `med`, `q25`, `q75` are reflectivity summaries in dBZ. | Fig. 3 intermediate reference and Figs. S6–S7 checks | NSMC/CMA FY-3G and C3S/ECMWF ERA5 |
| `strong_echo_statistics.npz` | Independent native-gate check from `07_vertical_structure/validate_strong_echo.py`. `matched_n`, `radar_n`, and `strong_n` count selected pixels, valid radar pixels and pixels reaching ≥40 dBZ. `top_quantiles_km` holds conditional echo-top quartiles. `figure3_profile_n` and `figure3_profile_strong_n` record the corresponding profile-subset sensitivity counts. | Fig. 3(c–d) validation | NSMC/CMA FY-3G PMR and MERSI-RM |
| `figure3_combined_stats.npz` | Final group summary from `07_vertical_structure/calculate_echo_top.py`. It retains the baseline CAPE and reflectivity profile fields. `thresholds_dbz` gives 20 and 40 dBZ, `native_valid_n` is the valid native-radar count, `echo_n` counts pixels reaching each threshold, and `echo_top_quantiles_km` gives conditional top quartiles. `top_n`, `top_med`, `top_p25` and `top_p75` use ≥20 dBZ. `old_gt20_top_n` and `old_gt20_top_med` preserve the historical comparison. | Fig. 3 and Figs. S5–S7 consistency checks | NSMC/CMA FY-3G and C3S/ECMWF ERA5 |
| `environmental_statistics.npz` | `06_environment/calculate_environment.py` interpolates ERA5 to matched PMR pixels. The `variables` axis lists CAPE in J kg⁻¹, 850–500 hPa vector wind shear in m s⁻¹, T850 − T500 in K and 850 hPa specific humidity in g kg⁻¹. Arrays hold `selected_n`, finite `valid_n`, `quantiles` (P25, P50, P75), `mean` and the two brightness-temperature bin edges in K. | Fig. S5 and CAPE quartile cross-check for Fig. S6 | NSMC/CMA FY-3G and C3S/ECMWF ERA5 |
| `group_iqr.csv` | Archived output reproduced by `07_vertical_structure/export_iqr_tables.py`. For each TBavg–TBsd group and variable, stores the units, matched and valid counts, P25, P50, P75 and IQR = P75 − P25. Variables are CAPE in J kg⁻¹ and the 20 dBZ echo-top statistic in km. | Fig. S6 | NSMC/CMA FY-3G and C3S/ECMWF ERA5 |
| `profile_iqr.csv` | Archived output reproduced by `07_vertical_structure/export_iqr_tables.py`. For each TBavg–TBsd group and 0.25 km height bin, stores height in km, valid count and the 25th, 50th and 75th percentiles and IQR of reflectivity in dBZ. | Fig. S7 | NSMC/CMA FY-3G PMR and MERSI-RM |

The group array axes use TBavg intervals 233–243, 243–253, 253–263 and 263–273 K and TBsd intervals 0–2, 2–6 and 6–10 K. Profile arrays add 41 heights from 0 to 10 km at 0.25 km spacing. The threshold arrays use 20 then 40 dBZ. Quartile axes use P25, P50 and P75 in that order. For Figure 3(c), the frequency denominator is `native_valid_n`. The archived Table S1(b) analysis can be regenerated using `04_land_ocean/` and the required source and sidecar files.

## Code license and data terms

- **Research code**. This revision uses the [MIT License](LICENSE) as selected by the author. The [initial GitHub snapshot](https://github.com/Kelly2384/Uneven-Cloud-Tops-Are-Associated-with-Heavier-Rainfall/tree/971c6aedf314dc852df2271221b35364fb097822) and the [GitHub snapshot checked for this update](https://github.com/Kelly2384/Uneven-Cloud-Tops-Are-Associated-with-Heavier-Rainfall/tree/056a84119a1e915d65df4347e7ec69faf78059db) contain no LICENSE file. The original copyright line could not be verified. The bracketed copyright line in the local `LICENSE` must be replaced with the original notice before public release. The manuscript identifies the initial software as MIT-licensed, while the [Zenodo v1.0.0 record](https://zenodo.org/records/19740750) displays CC BY 4.0 and its ZIP contains no license file. Reconcile that record separately with the original GitHub notice. This revision does not change the historical deposit.
- **FY-3G PMR and MERSI-RM observations**. Obtain the products through the [NSMC FY-3G catalogue](https://satellite.nsmc.org.cn/DataPortal/en/code/FY3G.html) under the applicable [CMA/NSMC data terms](https://data.nsmc.org.cn/DataPortal/cn/support/regulation.html?id=1).
- **Himawari-9 observations**. Himawari-9 observations originate from the Japan Meteorological Agency (JMA). The historical distributor for the gridded product remains to be confirmed. Follow the terms for the actual distribution service and product. For data obtained through JAXA P-Tree, consult its [terms of use and attribution requirements](https://www.eorc.jaxa.jp/ptree/terms.html).
- **ERA5 reanalysis**. Cite the Copernicus Climate Change Service (C3S) at ECMWF and follow the licence and attribution requirements on the exact CDS products. The included environmental summaries use modified Copernicus Climate Change Service Information for 2024. [ERA5 single levels](https://doi.org/10.24381/cds.adbb2d47) · [ERA5 pressure levels](https://doi.org/10.24381/cds.bd0915c6)

The code's MIT licence does not grant rights in upstream observations, reanalysis or third-party software, and it does not license the files in `derived_data/`. No separate public data licence has been assigned to these files in this draft. The archive contains no raw observations or reanalysis, large intermediate datasets, or human-review process records.
