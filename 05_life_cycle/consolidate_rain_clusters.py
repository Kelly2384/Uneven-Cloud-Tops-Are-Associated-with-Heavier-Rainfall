import numpy as np


def consolidate_rcs(results, lon, lat, precip, system_id):
    """
    Zhang et al. (2022) 3.2 节 — 降水系统合并（Consolidation）。

    功能：将 Filtration 步骤中匹配到同一个 MCS 的多个独立降水系统（RC）合并为一组。
         每个 MCS 对应的多个 RC 获得同一个 consolidated_id，
         从而解决"一个中尺度对流系统被过度分割成多个 RC"的问题。

    参数
    ----------
    results : list[dict] — Filtration 匹配结果，每项含 system_id, mcs_id, status
    lon, lat, precip, system_id : np.array — 原始降水场数据（经纬度、雨强、系统编号）

    返回
    -------
    groups  : dict — {mcs_id: [被合并的 system_id 列表]}
    cid     : np.array — 与 system_id 同形状，每个像素被赋予合并后的组编号（1-based）
    cinfo   : list[dict] — 每个合并组的元信息（组号、所属 MCS、原始系统列表等）
    """
    groups = {}
    mcs_order = {}
    # ---- 第一步：按 MCS 分组 ----
    # 遍历所有匹配记录，把映射到同一个 MCS 的 system_id 收集到一起
    for row in results:
        if row["status"] != "matched":
            continue
        mcs_id = int(row["mcs_id"])
        sys_id = int(row["system_id"])
        if mcs_id not in mcs_order:
            mcs_order[mcs_id] = len(groups)
            groups[mcs_id] = []
        groups[mcs_id].append(sys_id)
    # ---- 第二步：生成合并后的像素级编号（consolidated ID） ----
    # cid 数组与原始数据形状一致，每个像素被重新标记为所属合并组的编号
    cid = np.zeros_like(system_id, dtype=np.int32)
    cinfo = []
    for mcs_id, sys_ids in groups.items():
        gidx = mcs_order[mcs_id]
        # 构建当前组所有像素的布尔掩码
        mask = np.zeros_like(system_id, dtype=bool)
        for sid in sys_ids:
            mask |= (system_id == sid)
        # 将这些像素标记为同一个合并组编号（1-based）
        cid[mask] = gidx + 1
        cinfo.append({
            "consolidated_id": gidx + 1,
            "mcs_id": mcs_id,
            "system_ids": sys_ids,
            "n_systems": len(sys_ids),      # 该组合并了几个原始 RC
            "n_pixels": int(mask.sum()),    # 合并后的总像素数
        })
    return groups, cid, cinfo
