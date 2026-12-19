"""Shared month selection and local paths for the study workflow."""

from __future__ import annotations

import calendar
import argparse
from dataclasses import dataclass
import os
from pathlib import Path
import re

REPOSITORY = Path(__file__).resolve().parent
STUDY_MONTHS = ("202406", "202407", "202408")
HISTORICAL_RUN_TAGS = {
    "202406": "lifecycle_spatial_20261025",
    "202407": "lifecycle_spatial_20261019",
    "202408": "lifecycle_spatial_20261025",
}
RUN_TAG_PATTERN = re.compile(r"[A-Za-z0-9_-]+")


def _path(value, env_name, default):
    return Path(value or os.environ.get(env_name) or default).expanduser().resolve()


def add_study_args(parser, *, select_months=True, lifecycle=False, run_tags=True):
    if select_months:
        parser.add_argument("--months", nargs="+", choices=STUDY_MONTHS,
                            help="Selected months (default: all three study months).")
    for flag, help_text in (
        ("data-root", "Base directory for local observations."),
        ("matched-root", "Parent of the monthly matched HDF5 directories."),
        ("surface-root", "Parent of monthly land/ocean sidecar directories."),
        ("era5-root", "Directory for standard monthly ERA5 NetCDF files."),
        ("june-era5-root", "Directory for the historical June ERA5 files."),
        ("work-dir", "Base directory for regenerated intermediate files."),
        ("output-dir", "Base directory for generated figures, tables and reports."),
        ("reference-dir", "Directory for read-only reference summaries and case list."),
    ):
        parser.add_argument(f"--{flag}", type=Path, help=help_text)
    if lifecycle:
        parser.add_argument("--himawari-root", type=Path,
                            help="Parent of monthly Himawari-9 directories.")
        parser.add_argument("--lifecycle-root", type=Path,
                            help="Parent of month/run-tag lifecycle results.")
        if run_tags:
            parser.add_argument("--run-tag", action="append", default=[], metavar="YYYYMM=TAG",
                                help="Override the historical lifecycle tag for one month.")


@dataclass(frozen=True)
class StudyConfig:
    months: tuple[str, ...]
    data_root: Path
    matched_root: Path
    surface_root: Path
    era5_root: Path
    june_era5_root: Path
    work_dir: Path
    output_dir: Path
    reference_dir: Path
    himawari_root: Path
    lifecycle_root: Path
    run_tags: dict[str, str]

    @property
    def full_season(self):
        return self.months == STUDY_MONTHS

    @property
    def period(self):
        return "JJA 2024" if self.full_season else "+".join(self.months)

    def matched_file(self, month, version="clean"):
        return self.matched_root / month / f"merge_data_{month}_{version}.h5"

    def surface_file(self, month):
        return self.surface_root / month / f"mersi_landsea_{month}.h5"

    def era5_file(self, month, kind):
        standard = self.era5_root / f"{kind}_{month}.nc"
        if month == "202406":
            alias = {"cape": "single_level.nc", "environment": "pressure_levels.nc"}[kind]
            historical = self.june_era5_root / alias
            if historical.is_file():
                return historical
        return standard

    def lifecycle_dir(self, month):
        return self.lifecycle_root / month / self.run_tags[month]

    def lifecycle_csv(self, month, kind):
        end_day = calendar.monthrange(int(month[:4]), int(month[4:]))[1]
        return self.lifecycle_dir(month) / f"mcs_{kind}_results_{month}01_{month}{end_day:02}.csv"

    def products(self, *names, allow_reference=False):
        """Use one coherent set of products for the selected period."""
        working = tuple(self.work_dir / name for name in names)
        if allow_reference and self.full_season and not any(p.exists() for p in working):
            if all((self.reference_dir / name).is_file() for name in names):
                return tuple(self.reference_dir / name for name in names)
        missing = [str(p) for p in working if not p.is_file()]
        if missing:
            raise FileNotFoundError("Generate the required products for this period: "
                                    + ", ".join(missing))
        return working


def config_from_args(parser, args):
    supplied = getattr(args, "months", None)
    selected = supplied or STUDY_MONTHS
    if len(set(selected)) != len(selected):
        parser.error("--months must not repeat a month.")
    months = tuple(month for month in STUDY_MONTHS if month in selected)
    data_root = _path(args.data_root, "STUDY_DATA_ROOT", REPOSITORY / "data")
    matched_root = _path(args.matched_root, "PMR_MERSI_DATA_ROOT", data_root / "PMR_MERSI_merge")
    scope = "_".join(months)
    tags = dict(HISTORICAL_RUN_TAGS)
    specified = set()
    for entry in getattr(args, "run_tag", ()):
        month, _, tag = entry.partition("=")
        if month not in STUDY_MONTHS or not RUN_TAG_PATTERN.fullmatch(tag) or month in specified:
            parser.error("--run-tag requires one YYYYMM=TAG per month.")
        tags[month] = tag
        specified.add(month)
    return StudyConfig(
        months=months,
        data_root=data_root,
        matched_root=matched_root,
        surface_root=_path(args.surface_root, "STUDY_SURFACE_ROOT", matched_root),
        era5_root=_path(args.era5_root, "STUDY_ERA5_ROOT", data_root / "era5_2024_east_asia"),
        june_era5_root=_path(args.june_era5_root, "STUDY_JUNE_ERA5_ROOT", data_root / "era5_202406"),
        work_dir=_path(args.work_dir, "STUDY_WORK_DIR", REPOSITORY / "work") / scope,
        output_dir=_path(args.output_dir, "STUDY_OUTPUT_DIR", REPOSITORY / "output") / scope,
        reference_dir=_path(args.reference_dir, "STUDY_REFERENCE_DIR", REPOSITORY / "derived_data"),
        himawari_root=_path(getattr(args, "himawari_root", None), "STUDY_HIMAWARI_ROOT",
                            data_root / "himawari_9"),
        lifecycle_root=_path(getattr(args, "lifecycle_root", None), "STUDY_LIFECYCLE_ROOT",
                            matched_root),
        run_tags=tags,
    )


def parse_study_args(*, lifecycle=False, select_months=True):
    parser = argparse.ArgumentParser()
    add_study_args(parser, select_months=select_months, lifecycle=lifecycle)
    return config_from_args(parser, parser.parse_args())
