# Archive notes

## Source map and changes

See [second-round standardization](standardization_notes.md) for the current configuration changes and verification scope.

[source_map.csv](source_map.csv) lists the original file and SHA-256 for each copied file or extracted dependency. Paths start at the manuscript workspace unless they use one of these prefixes.

| Prefix | Origin |
| --- | --- |
| `server-copy/` | The two server copies supplied from the user's OneDrive Desktop folder. Both match the corresponding local copies byte for byte. |
| `202408/lifecycle_spatial_20261025/code_snapshot/` | The recorded August run snapshot under the August PMR-MERSI matched data directory. Its core tracking files match the other two months and the recorded run hashes. |

The archive adapts filenames, module imports, local path defaults, output destinations and documented entry points. The matched-data month, date window, output file and optional exclusion list are now arguments. Older standalone plot entry points were removed from dependency copies. Figure S1 retains the 600 dpi PNG setting used by its submission export wrapper. The Figure 1 case template remains a separate file because the final renderer applies exact source substitutions. Figure S5's existing calculation and plotting functions are housed in their corresponding modules. The reviewed case list keeps month, stage and event ID only. Existing scientific routines retain the source formulas, thresholds and grouping choices.

## Manuscript items

| Item | Main code | Inputs and notes |
| --- | --- | --- |
| Fig. 1 | `08_figures/plot_fig01.py`, `03_case_study/` | June 16, 19:13 PMR case and colocated MERSI 0500M and GEOHK. |
| Fig. 2 | `08_figures/plot_fig02.py`, `08_figures/figure2_binning.py` | JJA clean matches and the final brightness-temperature contrast. |
| Fig. 3 | `08_figures/plot_fig03.py`, `07_vertical_structure/`, `06_environment/match_era5.py` | Final eight-panel statistics, inclusive 20/40-dBZ thresholds and radar profiles. The intermediate baseline retains its historical >20-dBZ diagnostic. The final echo-top step supplies the inclusive threshold. |
| Fig. 4 | Author-drawn concept diagram | Created separately in Adobe and outside this code release. |
| Fig. S1 | `08_figures/plot_fig_s01.py`, `08_figures/figure2_binning.py` | Shared TBavg and TBsd bins and mean cold-end contrast. |
| Figs. S2 and S3 | `08_figures/plot_fig_s02_s03.py`, `05_life_cycle/plot_track_sequence.py` | Developing case `20240616_1044_1124` and mature case `20240821_1449_1143`. Output filenames follow the current supplement. |
| Fig. S4 | `08_figures/plot_fig_s04.py`, `05_life_cycle/plot_track_sequence.py` | Dissipating case `20240601_0231_1217`, with the verified narrower view. |
| Fig. S5 | `08_figures/plot_fig_s05.py`, `06_environment/calculate_environment.py` | 850–500 hPa wind shear and temperature contrast, and 850 hPa specific humidity. |
| Figs. S6–S7 | `08_figures/plot_fig_s06_s07.py`, `07_vertical_structure/export_iqr_tables.py` | The verified group and profile CSVs are included. The CSV exporter retains the historical computation used for those tables. |
| Table S1(a) | `02_statistics/calculate_table_s1a.py` | Separate fits for TBsd and the cold-end contrast in four temperature intervals. |
| Table S1(b) | `04_land_ocean/calculate_table_s1b.py`, `classify_land_ocean.py` | Source v3 files, clean data and aligned land/ocean sidecars. |
| Table S1(c) | `05_life_cycle/calculate_table_s1c.py`, `derived_data/selected_cases.csv` | Reviewed labels, owned precipitating pixels, system-clustered inference. The three historical run tags are June `lifecycle_spatial_20261025`, July `lifecycle_spatial_20261019`, and August `lifecycle_spatial_20261025`. |

## Release scope

- Use one authoritative `collocate_pmr_mersi.py` for June–August. Set the month, inputs and output for each run. The server copy preserves the June configuration.
- Manual review materials and the optional blinded-review entry point are outside this release. The final event-ID list in `derived_data/selected_cases.csv` is a separate input to Table S1(c). It is retained locally until applicable data-sharing conditions are confirmed.
- Figure 4 was drawn separately in Adobe by the author and is outside this code release.

## Confirm before release

1. **Derived data terms.** Nine local reproducibility files are kept in `derived_data/` and excluded from Git staging while redistribution permission is unverified. The root README documents each upstream product and the file-to-result mapping. The [release review](derived_data_release.csv) lists the unresolved permission for each file.
2. **Original copyright line.** The author selected MIT for this revised code. Replace the bracketed line in `LICENSE` with the verified original notice. The initial Zenodo record displays CC BY 4.0 and its software ZIP has no license text. Confirm the historical GitHub notice before publishing.
3. **Verification scope.** The archive passed compilation, import checks, Figure 1 template compilation and the bundled IQR reference checks. Full processing and figure rendering were not run. ReportLab and pdfplumber were unavailable in the local test environment for the optional Table S1(c) PDF export.

## GitHub upload list

See [file_tree.txt](file_tree.txt) for the Git-filtered upload list. The LICENSE entry becomes ready after the verified copyright notice is added.
