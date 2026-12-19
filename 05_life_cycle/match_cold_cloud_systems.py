# -*- coding: utf-8 -*-
import os
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import h5py
from scipy.spatial import cKDTree
from cloud_domain import RC_CENTER_BOUNDS, CLOUD_BOUNDS, read_cloud_objects, spatial_metadata
from himawari_time import nearest_frame
# 从专门的合并模块导入 Consolidation 核心函数
from consolidate_rain_clusters import consolidate_rcs
from segment_rain_clusters import segment_rcs
from map_rain_clusters import remap_to_grid
from datetime import datetime, timedelta


def load_merged_data(h5_path, target_time):
   """加载指定时刻的降水场数据（经纬度、降水率、系统编号）"""
   """??HDF5 文件中加载指定时刻的经纬度、降水率和系统标号数??"""
   with h5py.File(h5_path, "r") as f:
       grp = f[target_time]
       lon = grp["lon"][:]
       lat = grp["lat"][:]
       precip = grp["precip_near_surface"][:]
       system_id = grp["system_id"][:]
   return lon, lat, precip, system_id


def find_large_systems(system_id, min_pixels=100):
   """只保留像素数达标的大降水系统，按大小降序排列"""
   """
   筛选像素数 >= min_pixels 的大降水系统，按像素数降序排列??
   排除 system_id=0（背景）??
   """
   unique, counts = np.unique(system_id[system_id > 0], return_counts=True)
   mask = counts >= min_pixels
   if not mask.any():
       return []
   sorted_idx = np.argsort(counts[mask])[::-1]
   return unique[mask][sorted_idx].tolist()


def select_systems_by_center(lon, lat, system_id, min_pixels=100,
                             bounds=RC_CENTER_BOUNDS):
   """Select complete observed RCs by their ORIGINAL centroid, not pixel clipping.

   Return eligible IDs plus an audit row for every size-qualified input RC.
   Pixel arrays remain untouched for subsequent segmentation/consolidation.
   """
   lon_min, lon_max, lat_min, lat_max = bounds
   selected, audit = [], []
   for sys_id in find_large_systems(system_id, min_pixels):
       mask = system_id == sys_id
       center_lon = float(np.mean(lon[mask]))
       center_lat = float(np.mean(lat[mask]))
       inside = bool(np.isfinite(center_lon) and np.isfinite(center_lat)
                     and lon_min <= center_lon <= lon_max
                     and lat_min <= center_lat <= lat_max)
       audit.append({
           "original_system_id": int(sys_id), "n_pixels": int(mask.sum()),
           "initial_centroid_lon": center_lon, "initial_centroid_lat": center_lat,
           "center_in_domain": inside,
       })
       if inside:
           selected.append(sys_id)
   return selected, audit


def extract_system(lon, lat, precip, system_id, target_id):
   """从全场数据中提取指定 system_id 对应的子集"""
   """从全场数据中提取指定 system_id 对应的经纬度和降水率子集"""
   mask = system_id == target_id
   return lon[mask], lat[mask], precip[mask]


def detect_mcs(nc_path, tb_threshold=235, min_mcs_pixels=0):
   """在共享的 80–170°E、0–60°N 追踪域内识别冷云。"""
   lon_h, lat_h, _, labels_mcs = read_cloud_objects(
       nc_path, tb_threshold, min_mcs_pixels)
   n_keep = int((np.unique(labels_mcs) > 0).sum())
   print(f"  MCS objects in tracking domain: {n_keep} (min pixels={min_mcs_pixels})")
   lon2d, lat2d = np.meshgrid(lon_h, lat_h)
   return lon2d, lat2d, labels_mcs


def haversine_km(lon1, lat1, lon2, lat2):
   """Haversine 公式计算两点间的大圆距离（km）"""
   """Haversine 公式计算两点之间的大圆距离（单位：km??"""
   R = 6371.0
   dlon = np.radians(lon2 - lon1)
   dlat = np.radians(lat2 - lat1)
   a = np.sin(dlat / 2) ** 2 + np.cos(np.radians(lat1)) * np.cos(np.radians(lat2)) * np.sin(dlon / 2) ** 2
   return R * 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))


def matching_stage(lon_rc, lat_rc, lon2d, lat2d, labels_mcs, max_dist_km=100):
   """（第 1 步）将 RC 与 MCS 匹配"""
   """Stage 1: Matching - returns complete overlap info as dict."""
   row_idx, col_idx, valid_mask = remap_to_grid(lon_rc, lat_rc, lon2d, lat2d)

   if not valid_mask.any():
       return {"status": "filtered", "method": "outside_h9",
               "overlap_counts": {}, "overlap_total": 0,
               "nearest_mcs_id": None, "nearest_dist_km": None}

   mcs_ids_hit = labels_mcs[row_idx, col_idx]
   overlap_mask = valid_mask & (mcs_ids_hit > 0)
   overlapping_ids = mcs_ids_hit[overlap_mask]

   if len(overlapping_ids) > 0:
       unique, counts = np.unique(overlapping_ids, return_counts=True)
       overlap_counts = {int(k): int(v) for k, v in zip(unique, counts)}
       return {"status": "matched", "method": "overlap", "overlap_counts": overlap_counts,
               "overlap_total": int(overlap_mask.sum()), "nearest_mcs_id": None, "nearest_dist_km": None}

   mcs_mask_2d = labels_mcs > 0
   if not mcs_mask_2d.any():
       return {"status": "filtered", "method": "no_mcs_in_domain",
               "overlap_counts": {}, "overlap_total": 0, "nearest_mcs_id": None, "nearest_dist_km": None}

   mcs_lons = lon2d[mcs_mask_2d]
   mcs_lats = lat2d[mcs_mask_2d]
   mcs_tree = cKDTree(np.column_stack([mcs_lons, mcs_lats]))
   rc_center = np.array([[float(np.mean(lon_rc[valid_mask])),
                          float(np.mean(lat_rc[valid_mask]))]])
   dist_deg, min_idx = mcs_tree.query(rc_center)
   dist_km = haversine_km(rc_center[0, 0], rc_center[0, 1],
                           mcs_lons[min_idx[0]], mcs_lats[min_idx[0]])

   if dist_km <= max_dist_km:
       mcs_flat_idx = np.where(mcs_mask_2d.ravel())[0][min_idx[0]]
       nearest_mcs_id = int(labels_mcs.ravel()[mcs_flat_idx])
       return {"status": "matched", "method": f"nearest_{dist_km:.1f}km",
               "overlap_counts": {}, "overlap_total": 0,
               "nearest_mcs_id": nearest_mcs_id, "nearest_dist_km": float(dist_km)}

   return {"status": "filtered", "method": f"filtered_{dist_km:.1f}km",
           "overlap_counts": {}, "overlap_total": 0,
           "nearest_mcs_id": None, "nearest_dist_km": float(dist_km)}


def build_pipeline_results(large_systems, lon, lat, precip, system_id,
                          lon2d, lat2d, labels_mcs, max_dist_km=100):
   """匹配 + 过滤流水线"""
   """Matching -> Filtration pipeline results with full overlap info."""
   results = []
   for sys_id in large_systems:
       lon_sys, lat_sys, _ = extract_system(lon, lat, precip, system_id, sys_id)
       n_pixels = len(lon_sys)
       match_info = matching_stage(lon_sys, lat_sys, lon2d, lat2d, labels_mcs, max_dist_km)

       if match_info["status"] == "filtered":
           results.append({"system_id": int(sys_id), "n_pixels": n_pixels,
                           "mcs_id": "X", "method": match_info["method"],
                           "status": "filtered", "overlap_ids": [],
                           "overlap_pixel_counts": {}, "overlap_total": 0})
           continue

       result = {"system_id": int(sys_id), "n_pixels": n_pixels,
                 "method": match_info["method"], "status": "matched",
                 "overlap_ids": list(match_info["overlap_counts"].keys()),
                 "overlap_pixel_counts": match_info["overlap_counts"].copy(),
                 "overlap_total": match_info["overlap_total"]}

       if match_info["overlap_counts"]:
           best = max(match_info["overlap_counts"], key=match_info["overlap_counts"].get)
           result["mcs_id"] = str(int(best))
       else:
           result["mcs_id"] = str(int(match_info["nearest_mcs_id"]))
           result["overlap_ids"] = [int(match_info["nearest_mcs_id"])]

       results.append(result)
   return results


def filtration_stage(pipeline_results):
   """（第 2 步）去掉无 MCS 匹配的 RC"""
   """Stage 2: Filtration, removes RCs with no MCS match."""
   return [r for r in pipeline_results if r["status"] == "matched"]



def parse_hdf5_time(time_key):
    """把 HDF5 时间戳字符串转为 datetime"""
    """Parse '20240610_1808' to datetime."""
    return datetime.strptime(time_key, "%Y%m%d_%H%M")


def parse_h9_time(filename):
    """从 H9 文件名中提取时间"""
    """Extract datetime from 'NC_H09_20240610_1800_R21_FLDK.02401_02401.nc'."""
    parts = filename.split("_")
    date_str = parts[2]
    time_str = parts[3]
    return datetime.strptime(f"{date_str}_{time_str}", "%Y%m%d_%H%M")


def find_h9_file(hdf5_time_key, h9_dir, day):
    """Nearest image within 30 minutes, including month-boundary neighbours."""
    return nearest_frame(parse_hdf5_time(hdf5_time_key), h9_dir, max_delta_minutes=30)


def assign_mcs(pipeline_results, seg_results):
    """（第 4 步）为每个 RC 分配 MCS 编号"""
    """Assign unique mcs_id to each (sub)RC.

    For unsegmented RCs with single overlap: use that MCS
    For unsegmented RCs (nearest match): use nearest MCS
    For segmented sub-RCs: each already has its MCS from segmentation
    """
    assigned = []
    for r in seg_results:
        entry = dict(r)
        if entry["status"] != "matched":
            assigned.append(entry)
            continue

        if entry.get("method") == "segmented_2d":
            # Already has mcs_id from the segmentation process
            pass
        else:
            sys_id = int(entry["system_id"])
            match_row = next(
                (p for p in pipeline_results if int(p["system_id"]) == sys_id),
                None
            )
            if match_row:
                ov = match_row.get("overlap_ids", [])
                if len(ov) >= 1:
                    entry["mcs_id"] = str(ov[0])
                else:
                    entry["mcs_id"] = match_row.get("mcs_id", "0")

        assigned.append(entry)
    return assigned


def alpha_suffix(idx):
    """Return an alphabetic suffix for a zero-based index: 0->a, 25->z, 26->aa."""
    s = ""
    idx += 1
    while idx:
        idx, rem = divmod(idx - 1, 26)
        s = chr(ord("a") + rem) + s
    return s


def main():
    # ---- Configuration ----
    min_rc_pixels = 100
    min_mcs_pixels = 10
    max_dist_km = 100
    tb_threshold = 235
    # 降水像元归属 sidecar 的输出目录（2026-10-13 新增：
    # 记录「每个降水像元属于本时次哪个 track」，供绘图脚本精确筛出属于该事件的降水，
    # 修复 segmented 事件把整个未分割雨团画出来的问题）
    parser = argparse.ArgumentParser()
    parser.add_argument("--h5-path", required=True, help="未做区域裁剪的 clean HDF5 文件")
    parser.add_argument("--h9-dir", required=True)
    parser.add_argument("--start-day", required=True, help="YYYYMMDD")
    parser.add_argument("--end-day", required=True, help="YYYYMMDD")
    parser.add_argument("--out-dir", default=None,
                        help="默认写入本工作区 output/<起止日期>")
    parser.add_argument("--min-mcs-pixels", type=int, default=min_mcs_pixels)
    parser.add_argument("--only-keys", default=None,
                        help="只处理清单文件里的 time_key（每行一个），用于补跑；默认处理全月")
    parser.add_argument("--rc-pixels-dir", default=None,
                        help="降水像元归属 sidecar 的输出目录；传空字符串则不写")
    parser.add_argument("--no-csv", action="store_true",
                        help="只写 sidecar，不覆盖 mcs_lifecycle_results CSV")
    args = parser.parse_args()
    h5_path, h9_dir = args.h5_path, args.h9_dir
    start_day, end_day = args.start_day, args.end_day
    min_mcs_pixels = args.min_mcs_pixels
    day = f"{start_day}_{end_day}"
    out_dir = args.out_dir or str(Path(__file__).resolve().parents[1] / "output" / day)
    rc_pixels_dir = (str(Path(out_dir) / "rc_pixels")
                     if args.rc_pixels_dir is None else args.rc_pixels_dir or None)

    d0 = datetime.strptime(start_day, "%Y%m%d")
    d1 = datetime.strptime(end_day, "%Y%m%d")
    if d1 < d0:
        parser.error("--end-day must not precede --start-day")
    days = [(d0 + timedelta(days=i)).strftime("%Y%m%d")
            for i in range((d1 - d0).days + 1)]

    print("=" * 60)
    print(f"Day: {day}, Min RC pixels: {min_rc_pixels}, "
          f"Min MCS pixels: {min_mcs_pixels}, MCS radius: {max_dist_km} km")
    print(f"Initial RC centroid domain: {RC_CENTER_BOUNDS}; cloud domain: {CLOUD_BOUNDS}")
    print("=" * 60)

    with h5py.File(h5_path, "r") as f:
        if "region" in f.attrs or "region_expr" in f.attrs:
            raise ValueError("请读取未做区域裁剪的 clean 文件，不能使用已有 EA 硬裁剪文件。")
        if "clean_rule" not in f.attrs:
            raise ValueError("输入文件缺少 clean_rule 属性，请先按既有规则生成 clean 文件。")
        all_keys = sorted(
            k for k in f.keys() if any(k.startswith(d) for d in days))

    if args.only_keys:
        with open(args.only_keys, encoding="utf-8-sig") as fh:
            wanted = {line.strip() for line in fh if line.strip()}
        before = len(all_keys)
        all_keys = [k for k in all_keys if k in wanted]
        missing = wanted - set(all_keys)
        print(f"\nonly-keys: 选中 {len(all_keys)}/{before} 个时次"
              + (f"（{len(missing)} 个清单项在 h5 中不存在）" if missing else ""))

    print(f"\nTotal time steps for {day}: {len(all_keys)}")
    os.makedirs(out_dir, exist_ok=True)
    all_rows = []
    center_audit = []
    time_audit = []
    cloud_metadata = spatial_metadata(tb_threshold, min_mcs_pixels)

    for time_idx, time_key in enumerate(all_keys):
        print(f"\n{'=' * 60}")
        print(f"[{time_idx + 1}/{len(all_keys)}] Processing: {time_key}")
        print(f"{'=' * 60}")

        lon, lat, precip, system_id = load_merged_data(h5_path, time_key)

        lon = np.mod(lon, 360.0)
        large_ids, audit_rows = select_systems_by_center(
            lon, lat, system_id, min_pixels=min_rc_pixels)
        for r in audit_rows:
            r.update(time_key=time_key, match_status="outside_center_domain",
                     match_method="", H9_file="", h9_delta_minutes=np.nan)
        center_audit.extend(audit_rows)
        time_row = {"time_key": time_key, "n_size_qualified": len(audit_rows),
                    "n_centers_in_domain": len(large_ids), "n_matched_rcs": 0,
                    "n_filtered_rcs": 0, "n_final_events": 0,
                    "status": "no_rc_centers", "H9_file": "",
                    "h9_delta_minutes": np.nan, "error": ""}
        time_audit.append(time_row)
        if not large_ids:
            print(f"  No size-qualified RC centers in study domain for {time_key}, skip.")
            continue

        h9_path, delta_min = find_h9_file(time_key, h9_dir, time_key[:8])
        time_row["h9_delta_minutes"] = delta_min
        if h9_path is None:
            time_row["status"] = "no_h9_within_30min"
            for r in audit_rows:
                if r["center_in_domain"]:
                    r.update(match_status=time_row["status"], h9_delta_minutes=delta_min)
            print(f"  SKIP: No H9 file within 30 min for {time_key}")
            continue
        print(f"  H9: {os.path.basename(h9_path)}  dt={delta_min:+.1f}min")
        h9_basename = os.path.basename(h9_path)
        time_row["H9_file"] = h9_basename
        try:
            lon2d, lat2d, labels_mcs = detect_mcs(
                h9_path, tb_threshold=tb_threshold, min_mcs_pixels=min_mcs_pixels)
        except (OSError, ValueError, RuntimeError) as exc:
            time_row.update(status="h9_read_error", error=str(exc))
            for r in audit_rows:
                if r["center_in_domain"]:
                    r.update(match_status="h9_read_error", match_method=str(exc),
                             H9_file=h9_basename, h9_delta_minutes=delta_min)
            print(f"  SKIP: H9 read error: {exc}")
            continue
        print(f"  Large RCs: {len(large_ids)}")

        # Pipeline: Matching => Filtration => Segmentation => Assign => Consolidation
        pipeline_results = build_pipeline_results(
            large_ids, lon, lat, precip, system_id,
            lon2d, lat2d, labels_mcs, max_dist_km=max_dist_km,
        )
        n_matched = sum(1 for r in pipeline_results if r["status"] == "matched")
        n_filtered = sum(1 for r in pipeline_results if r["status"] == "filtered")
        time_row.update(status="processed", n_matched_rcs=n_matched, n_filtered_rcs=n_filtered)
        by_system = {int(r["system_id"]): r for r in pipeline_results}
        for r in audit_rows:
            result = by_system.get(r["original_system_id"])
            if result:
                r.update(match_status=result["status"], match_method=result["method"],
                         H9_file=h9_basename, h9_delta_minutes=delta_min)
        print(f"  Matching+Filtration: {n_matched} matched, {n_filtered} filtered")

        seg_results, seg_system_id = segment_rcs(
            pipeline_results, lon, lat, precip, system_id,
            lon2d, lat2d, labels_mcs,
        )

        assigned_results = assign_mcs(pipeline_results, seg_results)
        total_assigned = sum(1 for r in assigned_results if r["status"] == "matched")
        print(f"  Assign: {total_assigned} (sub)RCs")

        groups, cid, cinfo = consolidate_rcs(
            assigned_results, lon, lat, precip, seg_system_id,
        )
        n_consol = sum(1 for info in cinfo if info["n_systems"] > 1)
        time_row["n_final_events"] = len(cinfo)
        print(f"  Consolidation: {len(cinfo)} groups ({n_consol} consolidated)")

        # 构建 system_id ??method 查找表，用于判断 event_type
        sys_method = {
            int(r["system_id"]): r.get("method", "unknown")
            for r in assigned_results if r["status"] == "matched"
        }

        final_to_origin = {}
        seg_pieces = {}
        for r in assigned_results:
            if r["status"] != "matched":
                continue
            fid = int(r["system_id"])
            origin = int(r.get("original_system_id", fid))
            final_to_origin[fid] = origin
            if r.get("method") == "segmented_2d":
                seg_pieces.setdefault(origin, []).append((int(r["mcs_id"]), fid))

        final_label = {}
        for origin, pieces in seg_pieces.items():
            for idx, (_, fid) in enumerate(sorted(pieces)):
                final_label[fid] = f"{origin}_{alpha_suffix(idx)}"

        for info in cinfo:
            mask = cid == info["consolidated_id"]
            clon = float(np.mean(lon[mask])) if mask.any() else 0.0
            clat = float(np.mean(lat[mask])) if mask.any() else 0.0

            mcs_id = int(info["mcs_id"])
            mcs_mask = labels_mcs == mcs_id
            if not mcs_mask.any():
                print(f"  Warning: MCS #{mcs_id} not found in H9 file, skip")
                continue
            clon_mcs = float(np.mean(lon2d[mcs_mask]))
            clat_mcs = float(np.mean(lat2d[mcs_mask]))
            mcs_npix = int(mcs_mask.sum())

            # 判断 event_type
            n_sys = info["n_systems"]
            first_sys = int(info["system_ids"][0]) if info["system_ids"] else None
            first_method = sys_method.get(first_sys, "unknown") if first_sys is not None else "unknown"

            if n_sys > 1:
                event_type = "consolidated"
            elif first_method == "segmented_2d":
                event_type = "segmented"
            else:
                event_type = "1to1"

            orig_ids = []
            final_labels = []
            for sid in info["system_ids"]:
                oid = final_to_origin[int(sid)]
                if oid not in orig_ids:
                    orig_ids.append(oid)
                final_labels.append(final_label.get(int(sid), str(sid)))
            final_system_id = "+".join(final_labels)

            all_rows.append({
                "time_key": time_key,

                "MCS_ID": int(info["mcs_id"]),
                "track_id": f"{time_key}_{int(info['mcs_id'])}",
                "H9_file": h9_basename,
                "event_type": event_type,
                "n_pixels": int(info["n_pixels"]),
                "centroid_lon": round(clon, 4),
                "centroid_lat": round(clat, 4),
                "mcs_centroid_lon": round(clon_mcs, 4),
                "mcs_centroid_lat": round(clat_mcs, 4),
                "mcs_n_pixels": mcs_npix,
                "original_system_ids": str(orig_ids),
                "final_system_id": final_system_id,
                "rc_center_lon_min": RC_CENTER_BOUNDS[0],
                "rc_center_lon_max": RC_CENTER_BOUNDS[1],
                "rc_center_lat_min": RC_CENTER_BOUNDS[2],
                "rc_center_lat_max": RC_CENTER_BOUNDS[3],
                **cloud_metadata,
            })

        # 2026-10-13 新增：保存「降水像元 → 本时次 track（MCS_ID）」的归属。
        # 绘图脚本据此精确筛出「属于该事件的那部分降水」，
        # 修复 segmented 事件把整个未分割雨团画出来的问题。
        if rc_pixels_dir:
            owner = np.full(lon.size, -1, dtype=np.int32)
            for info in cinfo:
                owner[cid == info["consolidated_id"]] = int(info["mcs_id"])
            os.makedirs(rc_pixels_dir, exist_ok=True)
            np.savez_compressed(
                os.path.join(rc_pixels_dir, f"{time_key}.npz"),
                lon=lon, lat=lat, precip=precip, owner=owner,
            )

    if not args.no_csv:
        audit_path = os.path.join(out_dir, f"rc_center_selection_{day}.csv")
        pd.DataFrame(center_audit, columns=[
            "time_key", "original_system_id", "n_pixels", "initial_centroid_lon",
            "initial_centroid_lat", "center_in_domain", "match_status", "match_method",
            "H9_file", "h9_delta_minutes",
        ]).to_csv(audit_path, index=False, encoding="utf-8-sig")
        print(f"Saved center-selection audit: {audit_path}")
        pd.DataFrame(time_audit).to_csv(
            os.path.join(out_dir, f"input_time_audit_{day}.csv"),
            index=False, encoding="utf-8-sig")
    if all_rows:
        df = pd.DataFrame(all_rows)
        if args.no_csv:
            print(f"\n[--no-csv] 跳过写 CSV，共 {len(df)} 条记录（本次只补 sidecar）")
        else:
            csv_path = os.path.join(out_dir, f"mcs_lifecycle_results_{day}.csv")
            df.to_csv(csv_path, index=False, encoding="utf-8-sig")
            print(f"\nSaved: {csv_path} ({len(df)} records)")
    else:
        print("\nNo records generated.")
    if rc_pixels_dir:
        print(f"Sidecar 输出目录: {rc_pixels_dir}")
    print("\nDone.")


if __name__ == "__main__":
    main()
