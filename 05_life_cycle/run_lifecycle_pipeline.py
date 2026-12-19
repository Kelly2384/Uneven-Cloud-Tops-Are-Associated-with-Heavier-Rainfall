"""Run only clean/main/tracking and organise outputs beside monthly matched H5."""

import argparse
import calendar
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "01_collocation"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from study_config import add_study_args, config_from_args, RUN_TAG_PATTERN

from clean_collocation import RULE, signature
from himawari_time import file_index, expected_path
from cloud_domain import RC_CENTER_BOUNDS, CLOUD_BOUNDS

CODE = Path(__file__).resolve().parent


def save_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def inventory(month, h9, output):
    start = pd.Timestamp(month + "01")
    end = start + pd.offsets.MonthBegin(1)
    slots = pd.date_range(start, end, freq="30min", inclusive="left")
    index = file_index(str(h9))
    rows = []
    for slot in slots:
        when = slot.to_pydatetime()
        path = Path(index.get(when, expected_path(h9, when)))
        rows.append({"datetime": when.strftime("%Y%m%d_%H%M"), "path": str(path),
                     "exists": path.is_file(),
                     "bytes": path.stat().st_size if path.is_file() else 0})
    frame = pd.DataFrame(rows)
    frame.to_csv(output / "h9_inventory.csv", index=False, encoding="utf-8-sig")
    return {"expected_slots": len(frame), "available_slots": int(frame.exists.sum()),
            "missing_slots": int((~frame.exists).sum())}


def run_stage(script, args, log):
    command = [sys.executable, "-u", str(script if isinstance(script, Path) else CODE / script), *map(str, args)]
    print(f"RUN {script}; log={log}", flush=True)
    import os
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
    with log.open("a", encoding="utf-8") as stream:
        stream.write("\nCOMMAND " + json.dumps(command, ensure_ascii=False) + "\n")
        stream.flush()
        result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, env=env,
                                cwd=CODE.parents[1])
    if result.returncode:
        raise RuntimeError(f"{script} exited {result.returncode}; inspect {log}")


def summarise(month, out, tag, clean_report, h9_inventory):
    inputs = pd.read_csv(out / f"input_time_audit_{tag}.csv")
    centers = pd.read_csv(out / f"rc_center_selection_{tag}.csv")
    event_path = out / f"mcs_lifecycle_results_{tag}.csv"
    events = pd.read_csv(event_path) if event_path.exists() else pd.DataFrame()
    track_path = out / f"mcs_tracking_results_{tag}.csv"
    tracks = pd.read_csv(track_path) if track_path.exists() else pd.DataFrame()
    rows = []
    for _, event in events.iterrows():
        group = tracks[tracks.track_id.eq(event.track_id)] if len(tracks) else pd.DataFrame()
        center = group[group.status.eq("center")] if len(group) else pd.DataFrame()
        valid = group[group.status.isin(["center", "matched"]) & group.tb_mean.notna()] if len(group) else group
        steps = set(valid.step.astype(int)) if len(valid) else set()
        missing = [step not in steps for step in range(-4, 5)]
        longest = current = 0
        for flag in missing:
            current = current + 1 if flag else 0
            longest = max(longest, current)
        n_pre, n_post = sum(step < 0 for step in steps), sum(step > 0 for step in steps)
        rows.append({"track_id": event.track_id, "center_ok": bool(len(center)),
                     "n_valid": len(valid), "n_pre": n_pre, "n_post": n_post,
                     "max_gap_frames": longest,
                     "window_quality_pass": bool(len(center) and n_pre >= 2 and n_post >= 2 and longest <= 2),
                     "mcs_n_pixels": int(event.mcs_n_pixels), "event_type": event.event_type})
    quality = pd.DataFrame(rows)
    quality.to_csv(out / f"tracking_quality_{tag}.csv", index=False, encoding="utf-8-sig")
    if len(quality):
        quality[quality.center_ok & ~quality.window_quality_pass].to_csv(
            out / f"center_matched_incomplete_{tag}.csv", index=False, encoding="utf-8-sig")
    result = {
        "month": month, "clean": clean_report, "h9": h9_inventory,
        "input_groups": len(inputs), "input_time_status": inputs.status.value_counts().to_dict(),
        "size_qualified_initial_rcs": len(centers),
        "centers_in_domain": int(centers.center_in_domain.sum()),
        "initial_rc_match_status": centers.loc[centers.center_in_domain, "match_status"].value_counts().to_dict(),
        "final_events": len(events), "tracking_records": len(tracks),
        "tracking_frame_status": tracks.status.value_counts().to_dict() if len(tracks) else {},
        "center_ok": int(quality.center_ok.sum()) if len(quality) else 0,
        "center_only": int(quality.n_valid.eq(1).sum()) if len(quality) else 0,
        "window_quality_pass": int(quality.window_quality_pass.sum()) if len(quality) else 0,
        "stage_classification_executed": False,
    }
    save_json(out / "run_summary.json", result)
    text = f"""# {month} clean、main、tracking运行结果

- 匹配源文件只读；clean按原规则仅删除接近96.86 K的tb_min记录。
- 原始记录：{clean_report['records_before']:,}；删除：{clean_report['dropped']:,}；clean记录：{clean_report['records_after']:,}。
- 降水初始中心域：90–150°E、10–50°N；冷云域：80–170°E、0–60°N。
- 保留原配置：雨团至少100像元；冷云下限见run_config.json；双侧重叠>50%；速度订正关闭；30分钟、前后各4步。
- H9月内应有{h9_inventory['expected_slots']}帧，当前有{h9_inventory['available_slots']}帧，缺{h9_inventory['missing_slots']}帧。缺口不以远时次替代。月界窗口可读取相邻月份现有H9文件。
- 初始雨团中心在研究域内：{result['centers_in_domain']}；最终雨云配对事件：{len(events)}。
- 中心帧追踪成功：{result['center_ok']}；只有中心帧有效：{result['center_only']}。
- 满足中心有效、前后各至少2帧且最长缺口不超过2帧的轨迹：{result['window_quality_pass']}。这只是数据质量诊断，**不是生命阶段分类结果**。
- 本次未运行lifecycle、人工补标签或最终回归。

主要文件：

- input_time_audit_{tag}.csv：所有输入时次的处理状态、无近时次H9或读取错误。
- rc_center_selection_{tag}.csv：所有达到原雨团大小门槛的初始系统、中心准入及雨云匹配情况。
- mcs_lifecycle_results_{tag}.csv：main生成的雨云配对事件；文件名前缀沿用旧代码，尚未判阶段。
- mcs_tracking_results_{tag}.csv：逐帧追踪、亮温及匹配诊断。
- tracking_event_audit_{tag}.csv：每个事件的中心成功/失败及记录数。
- tracking_quality_{tag}.csv：逐事件数据完整性诊断。
- center_matched_incomplete_{tag}.csv：有中心、序列不足的事件，供后续分层抽查。
- rc_pixels/：降水像元归属，供后续复核图使用。
- logs/、code_snapshot/、run_config.json、run_state.json：日志、运行代码快照、配置和状态。

8月等缺失H9较多时，本次只能形成现有影像支持的结果；完整性不足不能解释为全部是云追踪算法失败。补齐影像后应另开结果目录重跑main和tracking。
"""
    (out / "结果说明.md").write_text(text, encoding="utf-8")
    return result


def run_month(month, args, config):
    source = config.matched_file(month, "v3")
    clean = config.matched_file(month)
    h9 = config.himawari_root / month
    out = config.lifecycle_root / month / args.run_name
    if out.exists() and not args.resume:
        raise FileExistsError(f"Run folder exists: {out}; use --resume or a new --run-name.")
    out.mkdir(parents=True, exist_ok=True)
    logs = out / "logs"; logs.mkdir(exist_ok=True)
    snapshot = out / "code_snapshot"; snapshot.mkdir(exist_ok=True)
    state_path = out / "run_state.json"
    state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {}
    source_sig = signature(source)
    if state and state.get("source_signature") != source_sig:
        raise ValueError("Source signature changed since the previous run.")
    state.update(month=month, source_signature=source_sig)
    state.setdefault("completed", [])
    stage = "preflight"
    try:
        hashes = {}
        for path in (*CODE.glob("*.py"), CODE.parent / "01_collocation" / "clean_collocation.py",
                     CODE.parent / "study_config.py"):
            if "backup" in path.name:
                continue
            hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
            previous = snapshot / path.name
            if previous.exists() and previous.read_bytes() != path.read_bytes():
                raise ValueError("Code changed since run snapshot; use a new run folder.")
            shutil.copy2(path, previous)
        h9_inventory = inventory(month, h9, out)
        config = {"source": str(source), "clean": str(clean), "output": str(out),
                  "h9_directory": str(h9), "code_directory": str(CODE),
                  "source_signature": source_sig, "code_sha256": hashes,
                  "clean_rule": RULE, "rc_center_bounds": RC_CENTER_BOUNDS,
                  "cloud_bounds": CLOUD_BOUNDS, "min_rc_pixels": 100,
                  "min_mcs_pixels": args.min_mcs_pixels,
                  "overlap_threshold_ref": 0.5, "overlap_threshold_cand": 0.5,
                  "speed_correction": False, "step_minutes": 30, "window_steps": 4,
                  "center_max_time_delta_minutes": 30, "h9_inventory": h9_inventory}
        save_json(out / "run_config.json", config)
        end_day = calendar.monthrange(int(month[:4]), int(month[4:]))[1]
        tag = f"{month}01_{month}{end_day:02}"
        for stage in ("clean", "main", "tracking"):
            if stage in state["completed"]:
                continue
            state.update(status="running", current_stage=stage,
                         updated_utc=datetime.now(timezone.utc).isoformat())
            save_json(state_path, state)
            print(f"MONTH {month} STAGE {stage}", flush=True)
            if stage == "clean":
                report_path = clean.with_suffix(".clean_report.json")
                if clean.exists():
                    report = json.loads(report_path.read_text(encoding="utf-8"))
                    if report["source_signature"] != source_sig or not report["validation_passed"]:
                        raise ValueError("Existing clean does not match this source.")
                else:
                    run_stage(CODE.parent / "01_collocation" / "clean_collocation.py", ["--input", source, "--output", clean], logs / "clean.log")
            elif stage == "main":
                run_stage("match_cold_cloud_systems.py", ["--h5-path", clean, "--h9-dir", h9,
                          "--start-day", month+"01", "--end-day", f"{month}{end_day:02}",
                          "--out-dir", out, "--min-mcs-pixels", args.min_mcs_pixels], logs / "main.log")
            else:
                event_path = out / f"mcs_lifecycle_results_{tag}.csv"
                if event_path.exists():
                    run_stage("track_cold_cloud_systems.py", ["--csv-path", event_path, "--data-dir", h9,
                              "--out-dir", out, "--min-mcs-pixels", args.min_mcs_pixels], logs / "tracking.log")
            state["completed"].append(stage)
            save_json(state_path, state)
        report = json.loads(clean.with_suffix(".clean_report.json").read_text(encoding="utf-8"))
        result = summarise(month, out, tag, report, h9_inventory)
        if signature(source) != source_sig:
            raise ValueError("Source was modified while the pipeline ran.")
        state.update(status="complete", current_stage="finished", summary=result,
                     updated_utc=datetime.now(timezone.utc).isoformat())
        save_json(state_path, state)
        print(f"FINISHED {month}: {json.dumps(result, ensure_ascii=False)}", flush=True)
        return result
    except Exception as exc:
        state.update(status="failed", current_stage=stage, error=str(exc))
        save_json(state_path, state)
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_study_args(parser, lifecycle=True, run_tags=False)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--min-mcs-pixels", type=int, default=10)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if not RUN_TAG_PATTERN.fullmatch(args.run_name):
        parser.error("--run-name must be a simple folder name")
    config = config_from_args(parser, args)
    failures = []
    for month in config.months:
        try:
            run_month(month, args, config)
        except Exception as exc:
            print(f"FAILED {month}: {exc}", flush=True)
            failures.append(month)
    if failures:
        raise SystemExit(1)
