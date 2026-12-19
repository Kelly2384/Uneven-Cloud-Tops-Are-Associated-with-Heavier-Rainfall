# -*- coding: utf-8 -*-
"""
MCS 追踪脚本 —— 方案 B（递推匹配法）

读取生命周期 CSV 中待追踪的 MCS，以中心时次的 MCS 为起点，
在时间维度上分别向前、向后各追踪 n_steps 步（默认 4 步，一般为 30 分钟间隔），
共得到 1 + 2 * n_steps 个时次的追踪记录。

追踪策略（方案 B）：
  1. 空间过滤：候选 MCS 的质心到上一时次已匹配 MCS 质心的距离 ≤ max_dist_km；
  2. 重叠度匹配：候选与上一时次参考掩膜的重叠像素比例需同时满足
     overlap_threshold_ref（相对参考掩膜）与 overlap_threshold_cand（相对候选掩膜）。
"""

import os
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from cloud_domain import CLOUD_BOUNDS, read_cloud_objects, validate_cloud_metadata
from himawari_time import expected_frames
from datetime import datetime
from functools import lru_cache
import time


SPEED_STATS_COLUMNS = [
    "lat_bin_min", "lat_bin_max",
    "u_mean_deg_h", "u_std_deg_h",
    "v_mean_deg_h", "v_std_deg_h",
    "n_samples",
]


def parse_h9_time(filename):
    """从 H9 文件名中提取时间
    'NC_H09_20240610_0100_R21_FLDK.02401_02401.nc' → datetime(2024,6,10,1,0)
    """
    parts = filename.split("_")
    date_str = parts[2]
    time_str = parts[3]
    return datetime.strptime(f"{date_str}_{time_str}", "%Y%m%d_%H%M")


@lru_cache(maxsize=16)
def _cached_detect_mcs(nc_path, tb_threshold=235, min_mcs_pixels=0):
    """带缓存的 MCS 检测，同一文件只读取一次。"""
    return detect_mcs(nc_path, tb_threshold, min_mcs_pixels)


def detect_mcs(nc_path, tb_threshold=235, min_mcs_pixels=0):
    """Use the same cropped cloud field and object IDs as main.py."""
    lon_h, lat_h, tb13, labels_mcs = read_cloud_objects(
        nc_path, tb_threshold, min_mcs_pixels)
    lon2d, lat2d = np.meshgrid(lon_h, lat_h)
    return lon2d, lat2d, labels_mcs, tb13


def haversine_km(lon1, lat1, lon2, lat2):
    """Haversine 大圆距离（km）"""
    R = 6371.0
    dlon = np.radians(lon2 - lon1)
    dlat = np.radians(lat2 - lat1)
    a = np.sin(dlat / 2) ** 2 + np.cos(np.radians(lat1)) * np.cos(np.radians(lat2)) * np.sin(dlon / 2) ** 2
    return R * 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))


def mask_iou(mask1, mask2):
    """计算两个二值掩膜的交并比。"""
    intersection = np.logical_and(mask1, mask2).sum()
    union = np.logical_or(mask1, mask2).sum()
    if union == 0:
        return 0.0
    return intersection / union


def h9_pixel_area_km2(lat2d):
    """估算 H9 0.05° 网格上每个像元的面积（km²），随纬度升高而减小。"""
    d_km = 111.32 * 0.05
    area = d_km * d_km * np.cos(np.radians(lat2d))
    return np.ma.filled(area, 0.0) if np.ma.isMaskedArray(area) else area


def get_mcs_properties(labels_mcs, mcs_id, lon2d, lat2d):
    """获取指定 MCS 连通域的掩膜、质心经纬度和像素数。"""
    mask = labels_mcs == mcs_id
    n_pixels = int(mask.sum())
    if n_pixels == 0:
        return None, None, None, 0
    clon = float(np.mean(lon2d[mask]))
    clat = float(np.mean(lat2d[mask]))
    return mask, clon, clat, n_pixels

def get_mcs_tb_stats(labels_mcs, mcs_id, tb13):
    """统计单个 MCS 掩膜内的亮度温度特征，包括均值、最小值及 220K/210K 以下冷云像素数。"""
    mask = labels_mcs == mcs_id
    if not mask.any():
        return None
    vals = tb13[mask]
    return {
        "tb_mean": float(vals.mean()),
        "tb_min": float(vals.min()),
        "cold220_pixels": int((vals < 220).sum()),
        "cold210_pixels": int((vals < 210).sum()),
    }

def get_all_mcs_centroids(labels_mcs, lon2d, lat2d):
    """向量化批量计算所有 MCS 连通域的质心和像素数。"""
    flat_labels = labels_mcs.ravel().astype(np.int64)
    flat_lon = lon2d.ravel()
    flat_lat = lat2d.ravel()

    pixel_counts = np.bincount(flat_labels)
    non_zero = np.where(pixel_counts > 0)[0]
    if len(non_zero) == 1:  # 只有背景（label 0）时没有 MCS
        return [], [], [], []

    # 排除背景
    unique_ids = non_zero[1:] if non_zero[0] == 0 else non_zero

    lon_sum = np.bincount(flat_labels, weights=flat_lon)
    lat_sum = np.bincount(flat_labels, weights=flat_lat)

    return (unique_ids.tolist(),
            (lon_sum[unique_ids] / pixel_counts[unique_ids]).tolist(),
            (lat_sum[unique_ids] / pixel_counts[unique_ids]).tolist(),
            pixel_counts[unique_ids].tolist())


def shift_mask_pixels(mask, drow, dcol):
    """Shift a boolean mask without wrapping values across domain edges."""
    shifted = np.zeros_like(mask, dtype=bool)
    nrows, ncols = mask.shape
    drow = int(drow)
    dcol = int(dcol)
    if abs(drow) >= nrows or abs(dcol) >= ncols:
        return shifted

    src_r0 = max(0, -drow)
    src_r1 = min(nrows, nrows - drow)
    src_c0 = max(0, -dcol)
    src_c1 = min(ncols, ncols - dcol)
    dst_r0 = max(0, drow)
    dst_r1 = dst_r0 + (src_r1 - src_r0)
    dst_c0 = max(0, dcol)
    dst_c1 = dst_c0 + (src_c1 - src_c0)
    shifted[dst_r0:dst_r1, dst_c0:dst_c1] = (
        mask[src_r0:src_r1, src_c0:src_c1])
    return shifted


def grid_spacing(lon2d, lat2d):
    """Return signed longitude and latitude grid spacing in degrees."""
    dlon = float(np.nanmedian(np.diff(lon2d[0, :])))
    dlat = float(np.nanmedian(np.diff(lat2d[:, 0])))
    if dlon == 0.0 or dlat == 0.0:
        raise ValueError("H9 longitude/latitude grid spacing cannot be zero.")
    return dlon, dlat


def predict_mask(current_mask, current_lon, current_lat, u_deg_h,
                 v_deg_h, dt_h, lon2d, lat2d):
    """Predict the next centroid and shifted mask using degree/hour velocity."""
    pred_lon = float(current_lon + u_deg_h * dt_h)
    pred_lat = float(current_lat + v_deg_h * dt_h)
    dlon_grid, dlat_grid = grid_spacing(lon2d, lat2d)
    dcol = int(round((pred_lon - current_lon) / dlon_grid))
    drow = int(round((pred_lat - current_lat) / dlat_grid))
    pred_mask = shift_mask_pixels(current_mask, drow, dcol)
    return pred_mask, pred_lon, pred_lat, drow, dcol


def instantaneous_velocity(lon1, lat1, lon2, lat2, dt_h):
    """Return signed zonal and meridional velocity in degrees per hour."""
    if dt_h == 0:
        raise ValueError("Cannot calculate velocity with zero time interval.")
    return (float((lon2 - lon1) / dt_h),
            float((lat2 - lat1) / dt_h))


def build_speed_samples(df):
    """Build adjacent matched-pair velocity samples from tracking output."""
    required = ["track_id", "datetime", "status",
                "centroid_lon", "centroid_lat"]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(
            "Tracking output missing speed columns: " + ", ".join(missing))

    work = df.copy()
    work["_dt"] = pd.to_datetime(
        work["datetime"], format="%Y%m%d_%H%M", errors="coerce")
    rows = []
    valid_status = {"center", "matched"}

    for track_id, group in work.groupby("track_id"):
        group = group.sort_values("_dt")
        previous = None
        for _, row in group.iterrows():
            valid = (
                row["status"] in valid_status
                and pd.notna(row["_dt"])
                and pd.notna(row["centroid_lon"])
                and pd.notna(row["centroid_lat"])
            )
            if not valid:
                previous = None
                continue

            current = {
                "datetime": row["_dt"],
                "lon": float(row["centroid_lon"]),
                "lat": float(row["centroid_lat"]),
            }
            if previous is not None:
                dt_h = (
                    current["datetime"] - previous["datetime"]
                ).total_seconds() / 3600.0
                if dt_h != 0:
                    u, v = instantaneous_velocity(
                        previous["lon"], previous["lat"],
                        current["lon"], current["lat"], dt_h)
                    rows.append({
                        "track_id": track_id,
                        "time_prev": previous["datetime"].strftime("%Y%m%d_%H%M"),
                        "time_current": current["datetime"].strftime("%Y%m%d_%H%M"),
                        "lat_mid": 0.5 * (previous["lat"] + current["lat"]),
                        "dt_h": dt_h,
                        "u_deg_h": u,
                        "v_deg_h": v,
                    })
            previous = current

    return pd.DataFrame(rows)


def build_speed_stats(samples, bin_width=10.0):
    """Summarize velocity samples by latitude bin."""
    columns = SPEED_STATS_COLUMNS
    if samples.empty:
        return pd.DataFrame(columns=columns)

    work = samples.copy()
    work["lat_bin_min"] = (
        np.floor(work["lat_mid"] / bin_width) * bin_width)
    work["lat_bin_max"] = work["lat_bin_min"] + bin_width
    stats = (
        work.groupby(["lat_bin_min", "lat_bin_max"], as_index=False)
        .agg(
            u_mean_deg_h=("u_deg_h", "mean"),
            u_std_deg_h=("u_deg_h", "std"),
            v_mean_deg_h=("v_deg_h", "mean"),
            v_std_deg_h=("v_deg_h", "std"),
            n_samples=("u_deg_h", "count"),
        )
    )
    return stats[columns]


def load_speed_stats(path):
    """Load and validate a latitude-binned velocity statistics table."""
    stats = pd.read_csv(path, encoding="utf-8-sig")
    missing = [col for col in SPEED_STATS_COLUMNS if col not in stats.columns]
    if missing:
        raise ValueError(
            "Speed statistics CSV missing columns: " + ", ".join(missing))
    return stats[SPEED_STATS_COLUMNS].copy()


def lookup_speed_stats(speed_stats, lat):
    """Return mean/std velocity for the latitude bin containing lat."""
    if speed_stats is None or speed_stats.empty:
        return None

    hit = speed_stats[
        (speed_stats["lat_bin_min"] <= lat)
        & (lat < speed_stats["lat_bin_max"])
    ]
    if hit.empty:
        centers = (
            speed_stats["lat_bin_min"] + speed_stats["lat_bin_max"]) / 2.0
        row = speed_stats.loc[(centers - lat).abs().idxmin()]
    else:
        row = hit.iloc[0]
    values = {
        "u_mean": float(row["u_mean_deg_h"]),
        "v_mean": float(row["v_mean_deg_h"]),
        "u_std": float(row["u_std_deg_h"])
        if pd.notna(row["u_std_deg_h"]) else np.inf,
        "v_std": float(row["v_std_deg_h"])
        if pd.notna(row["v_std_deg_h"]) else np.inf,
    }
    return values


def find_adjacent_files(center_dt, data_dir, n_steps=4):
    """Return exact 30-minute slots; gaps are not replaced by later files."""
    return expected_frames(center_dt, data_dir, n_steps=n_steps, step_minutes=30)


def cloud_radius_km(ref_mask, lat2d):
    """由掩膜的像素面积估算云团等效半径（km），用于尺度感知的滑行上限。"""
    if ref_mask is None or not ref_mask.any():
        return 0.0
    area_km2 = float(h9_pixel_area_km2(lat2d)[ref_mask].sum())
    if not np.isfinite(area_km2) or area_km2 <= 0.0:
        return 0.0
    return float(np.sqrt(area_km2 / np.pi))


def allowed_coast_frames(ref_mask, lat2d, clon, clat, u, v, dt_step_h,
                         coast_radius_factor, hard_cap):
    """允许连续丢失几帧仍继续外推。

    物理依据：外推位移不能超过云团自身半径，否则预测位置与真实位置的重叠面积
    会降到阈值以下（小云尤其明显）。因此可滑行帧数 = 云半径 / 每帧位移。
    """
    if coast_radius_factor is None or coast_radius_factor <= 0:
        return hard_cap
    radius_km = cloud_radius_km(ref_mask, lat2d)
    if radius_km <= 0:
        return 0
    step_km = haversine_km(clon, clat, clon + u * dt_step_h, clat + v * dt_step_h)
    if not np.isfinite(step_km) or step_km <= 1e-6:
        return hard_cap
    n = int(np.floor(coast_radius_factor * radius_km / step_km))
    return int(max(0, min(n, hard_cap)))


def track_direction(candidate_files, ref_mask, ref_lon, ref_lat, ref_dt,
                    lon2d_ref, lat2d_ref, max_dist_km=200,
                    overlap_threshold_ref=0.5,
                    overlap_threshold_cand=0.5,
                    min_mcs_pixels=0,
                    speed_correction=False,
                    speed_stats=None,
                    max_miss=2,
                    coast_radius_factor=1.0,
                    size_jump_factor=3.0,
                    vel_window=3):
    """
    沿一个方向（前向或后向）递推追踪 MCS。

    每一步：
      1. 读取 H9 文件并检测该时次的所有 MCS 连通域；
      2. 空间过滤：仅保留质心到预测 MCS 质心距离 ≤ max_dist_km 的候选；
      3. 重叠度计算：对每个候选掩膜与预测掩膜计算重叠像素数，
         并换算 overlap_ratio_ref（相对预测掩膜）与 overlap_ratio_cand（相对候选掩膜）；
      4. 选择 overlap_ratio_ref 最大且同时超过两个阈值的候选，
         更新参考掩膜和质心，用于下一步递推。

    参数
    ----------
    candidate_files : list[(datetime, path)]  从近到远的候选时次
    ref_mask        : np.ndarray              当前参考掩膜（开始时为中心时次 MCS 掩膜），随递推更新
    ref_lon, ref_lat : float                  当前参考质心（开始时为中心时次 MCS 质心），随递推更新
    ref_dt          : datetime                当前参考时次
    lon2d_ref, lat2d_ref : np.ndarray         参考经纬度网格
    max_dist_km     : float                   空间过滤半径
    overlap_threshold_ref : float             候选与参考掩膜的重叠比例下限
    overlap_threshold_cand : float            候选与自身掩膜的重叠比例下限
    min_mcs_pixels  : int                     小于该像素数的 MCS 连通域将被剔除
    speed_correction : bool                   是否启用速度预测和速度回退
    speed_stats     : pd.DataFrame            纬度分箱速度平均值和标准差

    返回
    -------
    list[dict]  每步的追踪结果
    """
    results = []
    current_ref_mask = ref_mask.copy()
    current_ref_lon = ref_lon
    current_ref_lat = ref_lat
    current_ref_dt = ref_dt

    if speed_correction and speed_stats is None:
        raise ValueError(
            "speed_stats is required when speed_correction is enabled.")
    initial_stats = lookup_speed_stats(speed_stats, current_ref_lat)
    if speed_correction and initial_stats is None:
        raise ValueError("No usable speed statistics were found.")
    current_u = initial_stats["u_mean"] if initial_stats else 0.0
    current_v = initial_stats["v_mean"] if initial_stats else 0.0

    # ---- 滑行（coasting）状态 ----
    vel_hist = []           # 轨迹自身最近若干步的瞬时速度
    miss_streak = 0         # 本步之前已连续丢失的帧数
    step_h_guess = (
        abs((candidate_files[0][0] - ref_dt).total_seconds()) / 3600.0
        if candidate_files else 0.5)
    if step_h_guess <= 0:
        step_h_guess = 0.5
    allowed_miss = allowed_coast_frames(
        current_ref_mask, lat2d_ref, current_ref_lon, current_ref_lat,
        current_u, current_v, step_h_guess, coast_radius_factor, max_miss)

    for step_dt, step_path in candidate_files:
        fname = os.path.basename(step_path)
        ref_pixels = int(current_ref_mask.sum())
        dt_h = (step_dt - current_ref_dt).total_seconds() / 3600.0
        if speed_correction:
            (predicted_mask, predicted_lon, predicted_lat,
             predicted_drow, predicted_dcol) = predict_mask(
                 current_ref_mask, current_ref_lon, current_ref_lat,
                 current_u, current_v, dt_h, lon2d_ref, lat2d_ref)
        else:
            predicted_mask = current_ref_mask.copy()
            predicted_lon = current_ref_lon
            predicted_lat = current_ref_lat
            predicted_drow = 0
            predicted_dcol = 0
        predicted_pixels = int(predicted_mask.sum())
        if predicted_pixels == 0:
            # 平移后掩膜为空（云贴着网格边缘）：保留预测质心，掩膜退回原位。
            # 这样重叠率必然接近 0，本步会诚实地判为 unmatched，而不是造出假匹配。
            predicted_mask = current_ref_mask.copy()
            predicted_pixels = ref_pixels

        coast_km = haversine_km(
            current_ref_lon, current_ref_lat, predicted_lon, predicted_lat)
        gap_frames = miss_streak

        common_fields = {
            "dt_h": round(dt_h, 4),
            "predicted_lon": round(predicted_lon, 4),
            "predicted_lat": round(predicted_lat, 4),
            "predicted_drow": predicted_drow,
            "predicted_dcol": predicted_dcol,
            "pred_n_pixels": predicted_pixels,
            "u_prev_deg_h": round(current_u, 6) if speed_correction else None,
            "v_prev_deg_h": round(current_v, 6) if speed_correction else None,
            "u_inst_deg_h": None,
            "v_inst_deg_h": None,
            "u_used_deg_h": round(current_u, 6) if speed_correction else None,
            "v_used_deg_h": round(current_v, 6) if speed_correction else None,
            "velocity_corrected": False,
            "velocity_fallback_reason": None,
            "gap_frames": gap_frames,
            "coast_km": round(coast_km, 2),
            "allowed_miss": int(allowed_miss),
            "post_gap": False,
        }
        try:
            lon2d, lat2d, labels_mcs, tb13 = _cached_detect_mcs(
                step_path, tb_threshold=235, min_mcs_pixels=min_mcs_pixels)
        except Exception as e:
            print(f"      Error reading {fname}: {e}")
            record = {
                "datetime": step_dt.strftime("%Y%m%d_%H%M"), "file": fname,
                "mcs_id": None, "centroid_lon": None, "centroid_lat": None,
                "n_pixels": 0, "iou_score": None,
                "status": "missing_file" if isinstance(e, FileNotFoundError) else "error",
                "best_distance_km": None,
                "overlap_pixels": None, "overlap_area_km2": None,
                "overlap_ratio_ref": None, "overlap_ratio_cand": None,
                "ref_n_pixels": ref_pixels,
                "best_overlap_mcs_id": None, "best_overlap_distance_km": None,
                "tb_mean": None, "tb_min": None,
                "cold220_pixels": None, "cold210_pixels": None,
                "predicted_distance_km": None,
                "overlap_ratio_pred": None,
            }
            record.update(common_fields)
            results.append(record)
            continue

        # 批量获取该时次所有 MCS 的质心和像素数
        all_ids, all_clons, all_clats, all_npixels = get_all_mcs_centroids(
            labels_mcs, lon2d, lat2d)
        if not all_ids:
            record = {
                "datetime": step_dt.strftime("%Y%m%d_%H%M"), "file": fname,
                "mcs_id": None, "centroid_lon": None, "centroid_lat": None,
                "n_pixels": 0, "iou_score": None, "status": "unmatched",
                "best_distance_km": None,
                "overlap_pixels": None, "overlap_area_km2": None,
                "overlap_ratio_ref": None, "overlap_ratio_cand": None,
                "ref_n_pixels": ref_pixels,
                "best_overlap_mcs_id": None, "best_overlap_distance_km": None,
                "tb_mean": None, "tb_min": None,
                "cold220_pixels": None, "cold210_pixels": None,
                "predicted_distance_km": None,
                "overlap_ratio_pred": None,
            }
            record.update(common_fields)
            results.append(record)
            break

        area_grid = h9_pixel_area_km2(lat2d)

        best_distance_km = None
        best_overlap = -1.0
        best_overlap_pixels = 0
        best_overlap_area_km2 = 0.0
        best_ratio_cand = None
        best_overlap_mcs_id = None
        best_overlap_distance_km = None
        best_mcs_id = None
        best_mask = None
        best_clon = None
        best_clat = None
        best_npixels = 0
        matched_overlap = 0.0
        matched_iou = 0.0
        matched_predicted_distance_km = None

        # 第 1 轮：空间过滤，以上一时次匹配到的 MCS 质心为锚点
        candidates = []
        candidate_dists = []
        for mcs_id, clon, clat, n_pixels in zip(all_ids, all_clons, all_clats, all_npixels):
            if n_pixels == 0:
                continue
            dist = haversine_km(
                predicted_lon, predicted_lat, clon, clat)
            if best_distance_km is None or dist < best_distance_km:
                best_distance_km = dist
            if dist <= max_dist_km:
                candidates.append((mcs_id, clon, clat, n_pixels))
                candidate_dists.append(dist)

        # 第 2 轮：在空间过滤后的候选中，选择与当前参考掩膜重叠比例最高的 MCS
        for (mcs_id, clon, clat, n_pixels), dist in zip(candidates, candidate_dists):
            mask = labels_mcs == mcs_id
            overlap_mask = np.logical_and(mask, predicted_mask)
            overlap_pixels = int(overlap_mask.sum())
            overlap_area_km2 = float(area_grid[overlap_mask].sum())
            ratio_ref = (
                overlap_pixels / predicted_pixels
                if predicted_pixels else 0.0)
            ratio_cand = overlap_pixels / n_pixels if n_pixels else 0.0
            iou = mask_iou(mask, predicted_mask)
            if ratio_ref > best_overlap:
                best_overlap = ratio_ref
                best_overlap_pixels = overlap_pixels
                best_overlap_area_km2 = overlap_area_km2
                best_ratio_cand = ratio_cand
                best_overlap_mcs_id = int(mcs_id)
                best_overlap_distance_km = dist
            if (ratio_ref > matched_overlap
                and ratio_ref > overlap_threshold_ref
                and ratio_cand > overlap_threshold_cand):
                matched_overlap = ratio_ref
                matched_iou = iou
                best_mcs_id = int(mcs_id)
                best_mask = mask
                best_clon = clon
                best_clat = clat
                best_npixels = n_pixels
                matched_predicted_distance_km = dist

        # ---- 后缺口匹配的尺寸连续性检查：跨过缺口的候选若面积突变，判为认错云 ----
        size_jump_ratio = None
        size_jump_rejected = False
        if (best_mcs_id is not None and miss_streak > 0
                and size_jump_factor and size_jump_factor > 0
                and ref_pixels > 0 and best_npixels > 0):
            size_jump_ratio = best_npixels / float(ref_pixels)
            if (size_jump_ratio > size_jump_factor
                    or size_jump_ratio < 1.0 / size_jump_factor):
                size_jump_rejected = True
                best_mcs_id = None
                best_mask = None

        if best_mcs_id is not None:
            u_inst, v_inst = instantaneous_velocity(
                current_ref_lon, current_ref_lat,
                best_clon, best_clat, dt_h)
            velocity_corrected = False
            velocity_fallback_reason = None
            next_u = current_u
            next_v = current_v

            if speed_correction:
                local_stats = lookup_speed_stats(speed_stats, best_clat)
                if local_stats is None:
                    raise ValueError(
                        "No speed statistics for matched MCS latitude.")
                # 参考速度改用「轨迹自身最近 vel_window 步的瞬时速度均值」。
                # 原来回退到纬度带气候均值，会把真实的经向运动抹掉
                # （实测 v_inst 中位 0.495 deg/h 被拉回 0.066）。
                if vel_hist:
                    u_ref = float(np.mean([h[0] for h in vel_hist]))
                    v_ref = float(np.mean([h[1] for h in vel_hist]))
                else:
                    u_ref = local_stats["u_mean"]
                    v_ref = local_stats["v_mean"]
                exceeds_u = abs(u_inst - u_ref) > local_stats["u_std"]
                exceeds_v = abs(v_inst - v_ref) > local_stats["v_std"]
                if exceeds_u or exceeds_v:
                    next_u = u_ref
                    next_v = v_ref
                    velocity_corrected = True
                    reasons = []
                    if exceeds_u:
                        reasons.append("u_outside_track_mean_pm_std")
                    if exceeds_v:
                        reasons.append("v_outside_track_mean_pm_std")
                    velocity_fallback_reason = ",".join(reasons)
                else:
                    next_u = u_inst
                    next_v = v_inst
                vel_hist.append((u_inst, v_inst))
                if vel_window and len(vel_hist) > vel_window:
                    del vel_hist[:-vel_window]

            current_ref_mask = best_mask.copy()   # 更新参考掩膜，用于下一步递推
            current_ref_lon = best_clon
            current_ref_lat = best_clat
            current_ref_dt = step_dt
            current_u = next_u
            current_v = next_v
            # 云团尺寸随新观测更新 -> 重算尺度感知的滑行上限
            allowed_miss = allowed_coast_frames(
                current_ref_mask, lat2d_ref, current_ref_lon, current_ref_lat,
                current_u, current_v, step_h_guess, coast_radius_factor, max_miss)
            status = "matched"
            tb_stats = get_mcs_tb_stats(labels_mcs, best_mcs_id, tb13)
        else:
            status = "unmatched"
            tb_stats = None
            u_inst = None
            v_inst = None
            velocity_corrected = False
            velocity_fallback_reason = None

        record = {
            "datetime": step_dt.strftime("%Y%m%d_%H%M"),
            "file": fname,
            "mcs_id": best_mcs_id,
            "centroid_lon": round(best_clon, 4) if best_clon is not None else None,
            "centroid_lat": round(best_clat, 4) if best_clat is not None else None,
            "n_pixels": best_npixels,
            "iou_score": round(matched_iou, 4) if best_mcs_id is not None else None,
            "best_distance_km": round(best_distance_km, 2) if best_distance_km is not None else None,
            "overlap_pixels": best_overlap_pixels if best_overlap_mcs_id is not None else None,
            "overlap_area_km2": round(best_overlap_area_km2, 1) if best_overlap_mcs_id is not None else None,
            "overlap_ratio_ref": round(best_overlap, 4) if best_overlap_mcs_id is not None else None,
            "overlap_ratio_cand": round(best_ratio_cand, 4) if best_ratio_cand is not None else None,
            "ref_n_pixels": ref_pixels,
            "best_overlap_mcs_id": best_overlap_mcs_id,
            "best_overlap_distance_km": round(best_overlap_distance_km, 2) if best_overlap_distance_km is not None else None,
            "status": status,
            "tb_mean": tb_stats["tb_mean"] if tb_stats else None,
            "tb_min": tb_stats["tb_min"] if tb_stats else None,
            "cold220_pixels": tb_stats["cold220_pixels"] if tb_stats else None,
            "cold210_pixels": tb_stats["cold210_pixels"] if tb_stats else None,
            "predicted_distance_km": (
                round(matched_predicted_distance_km, 2)
                if matched_predicted_distance_km is not None else None),
            "overlap_ratio_pred": (
                round(best_overlap, 4)
                if best_overlap_mcs_id is not None else None),
        }
        record.update(common_fields)
        record["u_inst_deg_h"] = (
            round(u_inst, 6) if u_inst is not None else None)
        record["v_inst_deg_h"] = (
            round(v_inst, 6) if v_inst is not None else None)
        record["u_used_deg_h"] = (
            round(current_u, 6) if speed_correction else None)
        record["v_used_deg_h"] = (
            round(current_v, 6) if speed_correction else None)
        record["velocity_corrected"] = velocity_corrected
        record["velocity_fallback_reason"] = velocity_fallback_reason
        record["post_gap"] = bool(status == "matched" and gap_frames > 0)
        record["size_jump_ratio"] = (
            round(size_jump_ratio, 3) if size_jump_ratio is not None else None)
        record["size_jump_rejected"] = size_jump_rejected
        results.append(record)
        # 滑行：单帧丢失不再终止整条链，只有连续丢失超过 allowed_miss
        #（由云团半径和每帧位移算出）才放弃。
        if status == "unmatched":
            miss_streak += 1
            if miss_streak > allowed_miss:
                break
        else:
            miss_streak = 0

    return results


def track_one_mcs(row, data_dir, n_steps=4, max_dist_km=200,
                  overlap_threshold_ref=0.5,
                  overlap_threshold_cand=0.5,
                  min_mcs_pixels=0,
                  speed_correction=False,
                  speed_stats=None,
                  max_miss=2,
                  coast_radius_factor=1.0,
                  size_jump_factor=3.0,
                  vel_window=3):
    """
    追踪单个 MCS 从中心时次向前、向后各 n_steps 步的完整演化链。

    参数
    ----------
    row : dict-like  一条 MCS 记录，通常包含 MCS_ID、H9_file、centroid_lon、
                      centroid_lat、mcs_centroid_lon、mcs_centroid_lat、track_id 等字段
    data_dir : str   存放 H9 原始数据的目录
    n_steps : int    前后各追踪的时次数
    max_dist_km : float  空间过滤半径
    overlap_threshold_ref : float  候选与参考掩膜的重叠比例下限
    overlap_threshold_cand : float  候选与自身掩膜的重叠比例下限
    min_mcs_pixels : int   小于该像素数的 MCS 连通域将被剔除
    speed_correction : bool  是否启用速度预测和速度回退
    speed_stats : pd.DataFrame  纬度分箱速度平均值和标准差

    返回
    -------
    list[dict]  中心时次 + 前向 + 后向的所有时次记录，按观测时次升序排列
    """
    h9_file = row["H9_file"]
    mcs_id_csv = int(row["MCS_ID"])
    mcs_lon = row.get("mcs_centroid_lon")
    mcs_lat = row.get("mcs_centroid_lat")
    if pd.notna(mcs_lon) and pd.notna(mcs_lat):
        center_lon = float(mcs_lon)
        center_lat = float(mcs_lat)
    else:
        center_lon = float(row["centroid_lon"])
        center_lat = float(row["centroid_lat"])
    center_dt = parse_h9_time(h9_file)
    center_path = os.path.join(data_dir, h9_file)
    raw_track_id = row.get("track_id")
    track_id = (str(raw_track_id) if pd.notna(raw_track_id)
                else f"{center_dt.strftime('%Y%m%d_%H%M')}_{mcs_id_csv}")

    print(f"\n  >>> Tracking MCS #{mcs_id_csv} @ {center_dt.strftime('%Y%m%d_%H%M')} (centroid={center_lon:.3f}, {center_lat:.3f})")

    # ======== 中心时次：定位待追踪 MCS ========
    try:
        t0 = time.time()
        lon2d, lat2d, labels_mcs_center, tb13_center = _cached_detect_mcs(
            center_path, tb_threshold=235, min_mcs_pixels=min_mcs_pixels)
        print(f"      Center detect: {time.time()-t0:.2f}s")
    except Exception as e:
        print(f"      Error reading center file: {e}")
        return []

    # ID 不能跨时次使用，但这里是 main.py 使用的同一张中心影像。
    # 共享检测器和配置后，必须按同一 ID 定位，不能静默换成另一朵最近的云。
    best_center_id = mcs_id_csv
    center_mask, best_center_clon, best_center_clat, best_center_npixels = (
        get_mcs_properties(labels_mcs_center, best_center_id, lon2d, lat2d))
    if center_mask is None:
        raise ValueError(f"{track_id}: center MCS_ID does not exist; regenerate main results.")
    best_dist = haversine_km(center_lon, center_lat, best_center_clon, best_center_clat)
    if best_dist > 0.02:
        raise ValueError(
            f"{track_id}: center ID/centroid mismatch ({best_dist:.3f} km); "
            "check cloud domain, input image and main/tracking configuration.")
    if pd.notna(row.get("mcs_n_pixels")) and best_center_npixels != int(row["mcs_n_pixels"]):
        raise ValueError(f"{track_id}: center cloud pixel count differs from main results.")
    center_area_km2 = float(h9_pixel_area_km2(lat2d)[center_mask].sum())
    center_tb_stats = get_mcs_tb_stats(labels_mcs_center, best_center_id, tb13_center)
    center_speed = (
        lookup_speed_stats(speed_stats, best_center_clat)
        if speed_correction else None)
    print(f"      Found center MCS id={best_center_id}, "
          f"centroid=({best_center_clon:.4f}, {best_center_clat:.4f}), "
          f"pixels={best_center_npixels}, dist={best_dist:.1f}km, "
          f"TBB_mean={center_tb_stats['tb_mean']:.2f}K, "
          f"TBB_min={center_tb_stats['tb_min']:.2f}K")

    center_record = {
        "step": 0,
        "direction": "center",
        "datetime": center_dt.strftime("%Y%m%d_%H%M"),
        "file": h9_file,
        "mcs_id": best_center_id,
        "csv_mcs_id": mcs_id_csv,
        "track_id": track_id,
        "centroid_lon": round(best_center_clon, 4),
        "centroid_lat": round(best_center_clat, 4),
        "n_pixels": best_center_npixels,
        "iou_score": 1.0,
        "best_distance_km": 0.0,
        "overlap_pixels": best_center_npixels,
        "overlap_area_km2": round(center_area_km2, 1),
        "overlap_ratio_ref": 1.0,
        "overlap_ratio_cand": 1.0,
        "ref_n_pixels": best_center_npixels,
        "best_overlap_mcs_id": best_center_id,
        "best_overlap_distance_km": 0.0,
        "status": "center",
        "tb_mean": center_tb_stats["tb_mean"],
        "tb_min": center_tb_stats["tb_min"],
        "cold220_pixels": center_tb_stats["cold220_pixels"],
        "cold210_pixels": center_tb_stats["cold210_pixels"],
        "dt_h": 0.0,
        "predicted_lon": round(best_center_clon, 4),
        "predicted_lat": round(best_center_clat, 4),
        "predicted_drow": 0,
        "predicted_dcol": 0,
        "pred_n_pixels": best_center_npixels,
        "u_prev_deg_h": None,
        "v_prev_deg_h": None,
        "u_inst_deg_h": None,
        "v_inst_deg_h": None,
        "u_used_deg_h": (
            round(center_speed["u_mean"], 6)
            if center_speed is not None else None),
        "v_used_deg_h": (
            round(center_speed["v_mean"], 6)
            if center_speed is not None else None),
        "velocity_corrected": False,
        "velocity_fallback_reason": None,
        "predicted_distance_km": 0.0,
        "overlap_ratio_pred": 1.0,
        "gap_frames": 0,
        "coast_km": 0.0,
        "allowed_miss": int(max_miss),
        "post_gap": False,
        "size_jump_ratio": None,
        "size_jump_rejected": False,
    }
    all_records = [center_record]

    # ======== 查找中心时次前后的 H9 文件 ========
    t1 = time.time()
    forward_files, backward_files = find_adjacent_files(
        center_dt, data_dir, n_steps)
    print(f"      Found {len(forward_files)} forward, {len(backward_files)} backward files ({time.time()-t1:.2f}s)")

    # ======== 前向追踪（方案 B） ========
    if forward_files:
        fwd_results = track_direction(
            forward_files, center_mask, best_center_clon, best_center_clat,
            center_dt, lon2d, lat2d, max_dist_km,
            overlap_threshold_ref,
            overlap_threshold_cand,
            min_mcs_pixels=min_mcs_pixels,
            speed_correction=speed_correction,
            speed_stats=speed_stats,
            max_miss=max_miss,
            coast_radius_factor=coast_radius_factor,
            size_jump_factor=size_jump_factor,
            vel_window=vel_window)
        for i, r in enumerate(fwd_results):
            r["step"] = i + 1
            r["direction"] = "forward"
        all_records.extend(fwd_results)
        for r in fwd_results:
            r["csv_mcs_id"] = mcs_id_csv
            r["track_id"] = track_id
        n_ok = sum(1 for r in fwd_results if r["status"] == "matched")
        print(f"      Forward: {n_ok}/{len(fwd_results)} matched")

    # ======== 后向追踪（方案 B） ========
    if backward_files:
        bwd_results = track_direction(
            backward_files, center_mask, best_center_clon, best_center_clat,
            center_dt, lon2d, lat2d, max_dist_km,
            overlap_threshold_ref,
            overlap_threshold_cand,
            min_mcs_pixels=min_mcs_pixels,
            speed_correction=speed_correction,
            speed_stats=speed_stats,
            max_miss=max_miss,
            coast_radius_factor=coast_radius_factor,
            size_jump_factor=size_jump_factor,
            vel_window=vel_window)
        for i, r in enumerate(bwd_results):
            r["step"] = -(i + 1)
            r["direction"] = "backward"
        all_records.extend(bwd_results)
        for r in bwd_results:
            r["csv_mcs_id"] = mcs_id_csv
            r["track_id"] = track_id
        n_ok = sum(1 for r in bwd_results if r["status"] == "matched")
        print(f"      Backward: {n_ok}/{len(bwd_results)} matched")

    # 按观测时次升序排列
    all_records.sort(key=lambda x: x["datetime"])
    print(f"      Total time for this MCS: {time.time()-t0:.2f}s")
    return all_records


def main():
    # ---- 配置参数 ----
    n_steps       = 4       # 前后各追踪几步
    max_dist_km   = 200     # 空间过滤半径，以上一时次匹配到的 MCS 质心为锚点
    overlap_threshold_ref = 0.5
    overlap_threshold_cand = 0.5
    min_mcs_pixels = 10
    speed_correction = False
    speed_stats_csv = None
    speed_bin_width = 10.0
    max_miss      = 2            # 硬上限：最多连续丢失几帧仍继续外推
    coast_radius_factor = 1.0    # 滑行位移 <= 该系数 x 云团等效半径；<=0 = 不启用尺度约束
    size_jump_factor = 3.0       # 跨缺口匹配的面积突变阈值（倍）；<=0 = 不检查
    vel_window    = 3            # 轨迹自估速度取最近几步的均值

    parser = argparse.ArgumentParser()
    parser.add_argument("--csv-path", required=True, help="match_cold_cloud_systems.py 生成的事件表")
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--out-dir", default=None, help="默认与输入事件表位于同一目录")
    parser.add_argument("--n-steps", type=int, default=n_steps)
    parser.add_argument("--max-dist-km", type=float, default=max_dist_km)
    parser.add_argument("--overlap-threshold-ref", type=float, default=overlap_threshold_ref)
    parser.add_argument("--overlap-threshold-cand", type=float, default=overlap_threshold_cand)
    parser.add_argument("--min-mcs-pixels", type=int, default=min_mcs_pixels)
    parser.add_argument(
        "--speed-correction", action="store_true",
        help="Use predicted masks and latitude-binned velocity fallback.")
    parser.add_argument(
        "--speed-stats-csv", default=speed_stats_csv,
        help="Velocity statistics CSV generated by an uncorrected run.")
    parser.add_argument(
        "--speed-bin-width", type=float, default=speed_bin_width,
        help="Latitude-bin width in degrees for generated speed statistics.")
    parser.add_argument(
        "--max-miss", type=int, default=max_miss,
        help="Hard cap on consecutive missed frames before a chain stops.")
    parser.add_argument(
        "--coast-radius-factor", type=float, default=coast_radius_factor,
        help="Allow coasting only while the extrapolated displacement stays "
             "within this multiple of the cloud's equivalent radius. "
             "Set <= 0 to disable the size-aware gate.")
    parser.add_argument(
        "--size-jump-factor", type=float, default=size_jump_factor,
        help="Reject a post-gap match whose pixel count differs from the last "
             "observation by more than this factor. Set <= 0 to disable.")
    parser.add_argument(
        "--vel-window", type=int, default=vel_window,
        help="Number of recent instantaneous velocities averaged into the "
             "track's own reference velocity.")
    args = parser.parse_args()
    csv_path, data_dir = args.csv_path, args.data_dir
    out_dir = args.out_dir or str(Path(csv_path).resolve().parent)
    n_steps = args.n_steps
    max_dist_km = args.max_dist_km
    overlap_threshold_ref = args.overlap_threshold_ref
    overlap_threshold_cand = args.overlap_threshold_cand
    min_mcs_pixels = args.min_mcs_pixels
    speed_correction = args.speed_correction
    speed_stats_csv = args.speed_stats_csv
    speed_bin_width = args.speed_bin_width
    max_miss = args.max_miss
    coast_radius_factor = args.coast_radius_factor
    size_jump_factor = args.size_jump_factor
    vel_window = args.vel_window

    # 注意：必须放在 parse_args 之后，否则命令行传入的新目录不会被创建，
    # 会在最后写 CSV 时抛 "Cannot save file into a non-existent directory"。
    os.makedirs(out_dir, exist_ok=True)

    speed_stats = None
    if speed_correction:
        if not speed_stats_csv:
            raise ValueError(
                "--speed-stats-csv is required with --speed-correction.")
        speed_stats = load_speed_stats(speed_stats_csv)

    # ---- 读取待追踪的 MCS 列表 ----
    df = pd.read_csv(csv_path, encoding="utf-8-sig")
    validate_cloud_metadata(df, tb_threshold=235, min_mcs_pixels=min_mcs_pixels)
    run_tag = Path(csv_path).stem.removeprefix("mcs_lifecycle_results_")
    print(f"Loaded {len(df)} MCS records from CSV")
    print(f"Cloud domain: {CLOUD_BOUNDS}; min cloud pixels: {min_mcs_pixels}")

    all_tracking_records = []
    event_audit = []

    # ---- 逐个 MCS 进行追踪 ----
    for idx, row in df.iterrows():
        print(f"\n{'=' * 60}")
        print(f"[{idx + 1}/{len(df)}] MCS_ID={row['MCS_ID']}, "
              f"file={row['H9_file']}")
        print(f"{'=' * 60}")

        records = track_one_mcs(
            row, data_dir, n_steps, max_dist_km,
            overlap_threshold_ref,overlap_threshold_cand,
            min_mcs_pixels=min_mcs_pixels,
            speed_correction=speed_correction,
            speed_stats=speed_stats,
            max_miss=max_miss,
            coast_radius_factor=coast_radius_factor,
            size_jump_factor=size_jump_factor,
            vel_window=vel_window)
        all_tracking_records.extend(records)

        n_center = sum(1 for r in records if r["status"] == "center")
        n_matched = sum(1 for r in records if r["status"] == "matched")
        n_unmatched = sum(1 for r in records if r["status"] == "unmatched")
        n_errors = sum(1 for r in records if r["status"] == "error")
        print(f"  -> {n_center} center + {n_matched} matched "
              f"+ {n_unmatched} unmatched + {n_errors} errors")
        event_audit.append({
            "track_id": row["track_id"], "n_center": n_center,
            "n_matched": n_matched, "n_unmatched": n_unmatched,
            "n_missing_file": sum(r["status"] == "missing_file" for r in records),
            "n_error": n_errors, "n_records": len(records),
            "status": "center_ok" if n_center else "center_failed",
        })

    # ---- 汇总并输出追踪结果 CSV ----
    pd.DataFrame(event_audit).to_csv(
        os.path.join(out_dir, f"tracking_event_audit_{run_tag}.csv"),
        index=False, encoding="utf-8-sig")
    if all_tracking_records:
        df_out = pd.DataFrame(all_tracking_records)
        out_columns = [
            "step", "direction", "datetime", "file",
            "csv_mcs_id", "track_id", "mcs_id",
            "centroid_lon", "centroid_lat",
            "n_pixels", "iou_score",
            "best_distance_km",
            "overlap_pixels", "overlap_area_km2",
            "overlap_ratio_ref", "overlap_ratio_cand",
            "ref_n_pixels",
            "best_overlap_mcs_id", "best_overlap_distance_km",
            "status",
            "tb_mean", "tb_min", "cold220_pixels", "cold210_pixels",
            "dt_h", "predicted_lon", "predicted_lat",
            "predicted_drow", "predicted_dcol", "pred_n_pixels",
            "u_prev_deg_h", "v_prev_deg_h",
            "u_inst_deg_h", "v_inst_deg_h",
            "u_used_deg_h", "v_used_deg_h",
            "velocity_corrected", "velocity_fallback_reason",
            "predicted_distance_km", "overlap_ratio_pred",
            "gap_frames", "coast_km", "allowed_miss", "post_gap",
            "size_jump_ratio", "size_jump_rejected",
        ]
        df_out = df_out[out_columns]

        out_path = os.path.join(out_dir, f"mcs_tracking_results_{run_tag}.csv")
        df_out.to_csv(out_path, index=False, encoding="utf-8-sig")
        speed_samples = build_speed_samples(df_out)
        speed_samples_path = os.path.join(
            out_dir, f"mcs_speed_samples_{run_tag}.csv")
        speed_stats_path = os.path.join(
            out_dir, f"mcs_speed_stats_{run_tag}.csv")
        speed_samples.to_csv(
            speed_samples_path, index=False, encoding="utf-8-sig")
        build_speed_stats(
            speed_samples, bin_width=speed_bin_width
        ).to_csv(speed_stats_path, index=False, encoding="utf-8-sig")
        print(f"\n{'=' * 60}")
        print(f"Saved: {out_path} ({len(df_out)} records)")
        print(f"Saved: {speed_samples_path} ({len(speed_samples)} samples)")
        print(f"Saved: {speed_stats_path}")
        print(f"{'=' * 60}")
    else:
        print("\nNo tracking records generated.")


if __name__ == "__main__":
    main()
