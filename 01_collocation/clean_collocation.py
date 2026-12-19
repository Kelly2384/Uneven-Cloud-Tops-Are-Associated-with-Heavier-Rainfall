"""Parameterised version of the recovered clean script; source is read-only."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import h5py
import numpy as np


RULE = "drop records where np.isclose(tb_min, 96.86, atol=0.01)"


def signature(path):
    stat = Path(path).stat()
    return {"bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def clean_file(source, output):
    source, output = Path(source).resolve(), Path(output).resolve()
    if source == output:
        raise ValueError("Source and output must differ.")
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    before = signature(source)
    start = time.monotonic()
    plan, total, dropped = {}, 0, 0
    with h5py.File(source, "r") as f:
        for key in sorted(f):
            values = f[key]["tb_min"][:]
            keep = ~np.isclose(values, 96.86, atol=0.01)
            total += len(values)
            n_drop = int((~keep).sum())
            dropped += n_drop
            plan[key] = keep if n_drop else None
    print(f"CLEAN scan: groups={len(plan)}, records={total}, remove={dropped}", flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_name(output.name + ".partial")
    with h5py.File(source, "r") as src, h5py.File(partial, "x") as dst:
        for name, value in src.attrs.items():
            dst.attrs[name] = value
        dst.attrs.update(source=source.name, source_path=str(source), clean_rule=RULE,
                         records_total=total, records_kept=total-dropped,
                         dropped_total=dropped, source_bytes=before["bytes"],
                         source_mtime_ns=before["mtime_ns"])
        for index, (key, keep) in enumerate(plan.items(), 1):
            if keep is None:
                dst.copy(src[key], key)
            else:
                original = src[key]
                target = dst.create_group(key)
                for name, value in original.attrs.items():
                    target.attrs[name] = value
                target.attrs["dropped"] = int((~keep).sum())
                for name, dataset in original.items():
                    values = dataset[()]
                    if not values.ndim or values.shape[-1] != len(keep):
                        raise ValueError(f"Unsupported record axis: {key}/{name}")
                    values = values[..., keep]
                    created = target.create_dataset(
                        name, data=values, compression=dataset.compression,
                        compression_opts=dataset.compression_opts,
                        shuffle=dataset.shuffle, fletcher32=dataset.fletcher32)
                    for attr, value in dataset.attrs.items():
                        created.attrs[attr] = value
            if index % 50 == 0 or index == len(plan):
                print(f"CLEAN written {index}/{len(plan)} groups", flush=True)
    count = 0
    with h5py.File(partial, "r") as f, h5py.File(source, "r") as src:
        if set(f) != set(src):
            raise ValueError("Clean group set changed.")
        for key in f:
            values = f[key]["tb_min"][:]
            if np.isclose(values, 96.86, atol=0.01).any():
                raise ValueError(f"Residual sentinel in {key}")
            count += len(values)
            if set(f[key]) != set(src[key]):
                raise ValueError(f"Dataset set changed in {key}")
            for name, dataset in f[key].items():
                if dataset.dtype != src[key][name].dtype or dataset.shape[-1] != len(values):
                    raise ValueError(f"Record axis or dtype mismatch: {key}/{name}")
    if count != total - dropped or signature(source) != before:
        raise ValueError("Count mismatch or source changed during clean.")
    report = {
        "source": str(source), "output": str(output), "source_signature": before,
        "rule": RULE, "groups": len(plan), "records_before": total,
        "dropped": dropped, "records_after": count,
        "changed_groups": [key for key, value in plan.items() if value is not None],
        "source_unchanged": True, "validation_passed": True,
        "elapsed_seconds": round(time.monotonic()-start, 2),
        "finished_utc": datetime.now(timezone.utc).isoformat(),
    }
    partial.rename(output)
    output.with_suffix(".clean_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False), flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    clean_file(args.input, args.output)
