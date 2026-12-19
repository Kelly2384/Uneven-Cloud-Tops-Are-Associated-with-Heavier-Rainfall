# Second-round standardization

## Configuration and execution changes

| Files | Changes |
| --- | --- |
| `study_config.py` | Centralized month selection and local paths. Solved the requested period in chronological order and kept one work and output directory per period. Kept default historical tracking tags and June ERA5 filename aliases as configurable inputs. |
| `02_statistics/` and `04_land_ocean/` | Parameterized monthly input selection, HDF5 and sidecar directories, and outputs. Land–ocean extraction creates jobs for the selected months. Table S1(a) uses the archived regression checks only with full-season data. New summaries go to the period work or output directory. |
| `05_life_cycle/` | The pipeline accepts separate input and tracked-result roots and a run name. Table S1(c) accepts a selected case file or the reference directory and filters the case list by requested months. Its PDF and Word outputs use the same results location. |
| `06_environment/` and `07_vertical_structure/` | Parameterized ERA5 input resolution and month selection. Radar statistics, strong-echo diagnostics, combined echo tops, environmental statistics, IQR tables and audit read the same working period. The radar and environment method reports now have distinct names. |
| `03_case_study/` and `08_figures/` | Routed generated files to the selected output directory, with configurable inputs for the fixed cases. The final published figure styles and case IDs are retained. |
| `README.md`, `.gitignore`, `file_tree.txt` | Documented options, precedence, dependencies and execution order. Added the new local work directory to the Git ignore list and retained the local-only status of the derived reference files. |

## Scientific calculation changes

None. Matching and cleaning rules, calibration expressions, regression formulas and intervals, land–ocean masks and thresholds, cloud detection and tracking rules, ERA5 interpolation, radar gate and echo-top criteria, and statistical and plotting conventions are retained. Selecting a subset changes the input sample by request. Full-season references are kept separate from regenerated subset products and their scientific methods are unchanged.

## Verification scope

Static checks cover compilation, global names, import targets, paths between producers and consumers, and apparent embedded credentials or workstation paths. Path-resolution probes use synthetic paths and local reference summaries only. They do not run the full meteorological workflow or send requests to data providers.
