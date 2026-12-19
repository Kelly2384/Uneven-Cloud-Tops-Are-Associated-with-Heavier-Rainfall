"""Download regional ERA5 fields needed for the June–August FY-3G revision.

Default: print the request plan without connecting to CDS.
Run with --execute after accepting the two dataset licences on the CDS site.
CDS credentials are read by cdsapi from the user's existing .cdsapirc file.
Existing files are reused and never modified; missing monthly files can be
selected individually with --only.
"""

import argparse
import calendar
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from study_config import add_study_args, config_from_args

AREA = [50.5, 89.5, 9.5, 150.5]  # North, West, South, East
HOURS = [f"{hour:02d}:00" for hour in range(24)]
SINGLE = "reanalysis-era5-single-levels"
PRESSURE = "reanalysis-era5-pressure-levels"


def request(dataset, variables, year, month, days, hours, levels=None):
    result = {
        "product_type": ["reanalysis"],
        "variable": variables,
        "year": [str(year)],
        "month": [f"{month:02d}"],
        "day": [f"{day:02d}" for day in days],
        "time": hours,
        "area": AREA,
        "data_format": "netcdf",
        "download_format": "unarchived",
    }
    if levels:
        result["pressure_level"] = [str(level) for level in levels]
    return {"dataset": dataset, "request": result}


def jobs(months):
    for label in months:
        year, month = int(label[:4]), int(label[4:])
        days = range(1, calendar.monthrange(year, month)[1] + 1)
        yield (f"cape_{label}.nc", request(SINGLE, ["convective_available_potential_energy"], year, month, days, HOURS))
        yield (f"environment_{label}.nc", request(PRESSURE, ["u_component_of_wind", "v_component_of_wind", "temperature", "specific_humidity"], year, month, days, HOURS, [850, 500]))
    for label in months:
        year, month = int(label[:4]), int(label[4:])
        days = range(1, calendar.monthrange(year, month)[1] + 1)
        yield (f"omega_{label}.nc", request(PRESSURE, ["vertical_velocity"], year, month, days, HOURS, [850, 700, 600, 500, 400, 300]))
    if "202406" in months:
        yield ("land_sea_mask_20240601.nc", request(SINGLE, ["land_sea_mask"], 2024, 6, [1], ["00:00"]))
    # Bracketing observation times on 31 August requires the next hour.
    if "202408" in months:
        yield ("boundary_single_20240901_00.nc", request(SINGLE, ["convective_available_potential_energy"], 2024, 9, [1], ["00:00"]))
        yield ("boundary_pressure_20240901_00.nc", request(PRESSURE, ["u_component_of_wind", "v_component_of_wind", "temperature", "specific_humidity", "vertical_velocity"], 2024, 9, [1], ["00:00"], [850, 700, 600, 500, 400, 300]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true", help="Submit requests and download files")
    add_study_args(parser)
    parser.add_argument("--out", type=Path, help="Override the ERA5 download destination.")
    parser.add_argument("--only", help="Run one named output file; omit for all jobs")
    args = parser.parse_args()
    config = config_from_args(parser, args)
    out = args.out or config.era5_root
    plan = list(jobs(config.months))
    if args.only:
        plan = [(name, item) for name, item in plan if name == args.only]
        if not plan:
            parser.error("--only must match one filename in the printed plan")
    if not args.execute:
        for name, item in plan:
            print(name, json.dumps(item, ensure_ascii=False))
        print(f"{len(plan)} requests; dry run only. Add --execute to download to {out}")
        return

    import cdsapi  # Imported only for real downloads; no credentials enter this script.

    out.mkdir(parents=True, exist_ok=True)
    client = cdsapi.Client()
    for name, item in plan:
        target = out / name
        temporary = out / (name + ".part")
        if target.exists():
            print("SKIP existing", target)
            continue
        if temporary.exists():
            # Only remove this job's temporary output. CDS requests are restarted
            # after interruption; cdsapi does not resume a partial local file.
            print("RESTART incomplete request", name, flush=True)
            temporary.unlink()
        print("DOWNLOAD", name, flush=True)
        client.retrieve(item["dataset"], item["request"], str(temporary))
        if temporary.stat().st_size < 1024:
            raise RuntimeError(f"Downloaded file unexpectedly small: {temporary}")
        temporary.replace(target)
        print("SAVED", target, target.stat().st_size, "bytes", flush=True)


if __name__ == "__main__":
    main()
