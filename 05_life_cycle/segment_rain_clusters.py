import numpy as np
from map_rain_clusters import remap_to_grid


def segment_rcs(results, lon, lat, precip, system_id, lon2d, lat2d, labels_mcs):
    """
    利用 row_idx, col_idx 建立二维 RC mask；
    RC ∩ MCS 得到 Seed；
    在 RC mask 内进行最近 Seed 的二维区域分配（不使用梯度、不使用经验参数）；
    得到多个子 RC；
    映射回一维 system_id。

    参数
    ----------
    results : list[dict]
    lon, lat, precip, system_id : np.array
    lon2d, lat2d : np.array
    labels_mcs : np.array

    返回
    -------
    seg_results : list[dict]
    seg_system_id : np.array
    """
    # 保留未匹配的记录
    seg_results = [dict(r) for r in results if r['status'] != 'matched']

    # 收集所有匹配到的 system_id
    matched_ids = sorted(set(int(r['system_id']) for r in results
                             if r['status'] == 'matched'))
    if not matched_ids:
        return seg_results, system_id.copy()

    seg_system_id = system_id.copy().astype(np.int32)
    next_id = int(seg_system_id.max()) + 1

    for sys_id in matched_ids:
        mask_1d = system_id == sys_id
        if not mask_1d.any():
            continue

        # ---- 1. RC 像素映射到网格坐标（共享映射，越界像素标记无效）----
        idx_all = np.where(mask_1d)[0]
        row_idx, col_idx, valid_mask = remap_to_grid(
            lon[idx_all], lat[idx_all], lon2d, lat2d)
        idx_1d = idx_all[valid_mask]
        if len(idx_1d) == 0:
            continue
        row_idx = row_idx[valid_mask]
        col_idx = col_idx[valid_mask]
        lon_rc = lon[idx_1d]
        lat_rc = lat[idx_1d]
        n_total = int(len(idx_1d))

        # ---- 2. 获取每个 RC 像素对应的 MCS ID ----
        # ---- 2. 从 matching 结果中获取 overlap_ids ----
        match_row = next((r for r in results if int(r["system_id"]) == int(sys_id)), None)
        overlapping = set(match_row.get("overlap_ids", [])) if match_row else set()

        # Still compute mcs_at_pixel for seed positions in 2D split
        mcs_at_pixel = labels_mcs[row_idx, col_idx]

        # 无重叠 (nearest match) -> 保留为单 RC
        if len(overlapping) == 0:
            mcs_str = match_row["mcs_id"] if match_row and match_row.get("mcs_id") else str(sys_id)
            seg_results.append({"system_id": int(sys_id), "n_pixels": n_total,
                                "mcs_id": mcs_str, "method": "nearest", "status": "matched"})
            continue

        # 只重叠一个 MCS -> 保留为单 RC
        if len(overlapping) == 1:
            mcs = list(overlapping)[0]
            seg_results.append({"system_id": int(sys_id), "n_pixels": n_total,
                                "mcs_id": str(mcs), "method": "single_mcs", "status": "matched"})
            continue
        # 只重叠一个 MCS
        if len(overlapping) == 1:
            mcs = list(overlapping)[0]
            seg_results.append({'system_id': int(sys_id), 'n_pixels': n_total,
                                'mcs_id': str(mcs), 'method': 'single_mcs', 'status': 'matched'})
            continue

        # ---- 情况 3：重叠多个 MCS -> 二维 Seed 分配分割 ----
        # 步骤 1：在 bounding box 内建立二维 RC mask
        r_min, r_max = row_idx.min(), row_idx.max()
        c_min, c_max = col_idx.min(), col_idx.max()
        height = r_max - r_min + 1
        width  = c_max - c_min + 1

        local_r = row_idx - r_min
        local_c = col_idx - c_min

        rc_grid = np.zeros((height, width), dtype=bool)
        rc_grid[local_r, local_c] = True

        # 步骤 2：标记 Seed (RC ∩ MCS)
        mcs_to_seed = {m: i + 1 for i, m in enumerate(overlapping)}
        seed_grid = np.zeros((height, width), dtype=np.int32)
        for mcs_id in overlapping:
            seed_pixels = (mcs_at_pixel == mcs_id)
            seed_grid[local_r[seed_pixels], local_c[seed_pixels]] = mcs_to_seed[mcs_id]

        # 步骤 3：在 RC mask 内最近 Seed 分配
        assign_grid = np.zeros((height, width), dtype=np.int32)

        seed_coords = {}
        for sid in range(1, len(overlapping) + 1):
            coords = np.argwhere(seed_grid == sid)
            if len(coords) > 0:
                seed_coords[sid] = coords

        if seed_coords:
            already_seed = seed_grid > 0
            need_assign = rc_grid & ~already_seed
            need_rows, need_cols = np.where(need_assign)

            for ri, ci in zip(need_rows, need_cols):
                best_sid = None
                best_d2 = np.inf
                for sid, scoords in seed_coords.items():
                    d2 = ((ri - scoords[:, 0]) ** 2 + (ci - scoords[:, 1]) ** 2).min()
                    if d2 < best_d2:
                        best_d2 = d2
                        best_sid = sid
                assign_grid[ri, ci] = best_sid

            assign_grid[already_seed] = seed_grid[already_seed]

        # 步骤 4：2D 子区域 -> 1D system_id
        pixel_assignment = assign_grid[local_r, local_c]

        for sid in range(1, len(overlapping) + 1):
            sub_mask = (pixel_assignment == sid)
            sub_n = int(sub_mask.sum())
            if sub_n == 0:
                continue

            new_id = next_id
            next_id += 1
            seg_system_id[idx_1d[sub_mask]] = new_id

            mcs_id = list(overlapping)[sid - 1]
            seg_results.append({
                'system_id': new_id,
                'original_system_id': int(sys_id),
                'n_pixels': sub_n,
                'mcs_id': str(int(mcs_id)),
                'method': 'segmented_2d',
                'status': 'matched'
            })

    return seg_results, seg_system_id
