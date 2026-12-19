#实现PMR与MERSI的时空匹配，并计算亮温统计特征，最终输出为HDF5格式。
import argparse
import numpy as np
import h5py as hp
from sklearn.neighbors import BallTree
import os
from datetime import datetime, timedelta
from pathlib import Path
import re
import gc
import sys
import time

from scipy.ndimage import label

#------------------------------ 运行监控（诊断用，不影响计算）------------------------
# 被服务器 SIGKILL（OOM 或墙钟超时）时，stdout 缓冲区里的内容会全部丢失，
# 所以先把 stdout 改成行缓冲，再在每个关键阶段打印当前 RSS（物理内存占用）。
try:
    sys.stdout.reconfigure(line_buffering=True)
except Exception:
    pass


def rss_mb():
    """当前进程物理内存占用（MB）。Linux 读 /proc，Windows 走 psapi；取不到返回 nan。"""
    try:
        with open("/proc/self/status") as fh:
            for line in fh:
                if line.startswith("VmRSS"):
                    return int(line.split()[1]) / 1024.0
    except OSError:
        pass
    try:
        import ctypes
        import ctypes.wintypes

        class _PMC(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.wintypes.DWORD),
                ("PageFaultCount", ctypes.wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        _pmc = _PMC()
        _pmc.cb = ctypes.sizeof(_pmc)
        _k32 = ctypes.windll.kernel32
        _k32.GetCurrentProcess.restype = ctypes.wintypes.HANDLE
        _fn = _k32.K32GetProcessMemoryInfo
        _fn.argtypes = [ctypes.wintypes.HANDLE, ctypes.POINTER(_PMC),
                        ctypes.wintypes.DWORD]
        _fn.restype = ctypes.wintypes.BOOL
        if _fn(_k32.GetCurrentProcess(), ctypes.byref(_pmc), _pmc.cb):
            return _pmc.WorkingSetSize / 1048576.0
    except Exception:
        pass
    return float("nan")


_T_START = time.time()


def log(stage):
    print(f"[{time.strftime('%H:%M:%S')} +{time.time() - _T_START:5.0f}s] "
          f"RSS={rss_mb():7.0f} MB | {stage}", flush=True)

#====================================计算亮温===================================
#把MERSI原来的辐亮度数据转为10.8 μm通道亮温
#Plank_inverse()：利用普朗克函数反算亮温（从辐亮度求辐射温度）
#Tbb_calculation()：对亮温进行线性订正，得到物理意义的黑体亮温（Tbb）

def Plank_inverse(RAD):   #普朗克逆变换
    wn = 929.837
    c1 = 1.191066e-5
    c2 = 1.438833
    RAD = np.where(RAD <= 0, np.nan, RAD)   # 把非物理的0或负值设为nan
    Te = (c2 * wn) / np.log(1 + c1 * (wn ** 3) / (RAD + 1e-12))  # 避免除零
    return Te

def Tbb_calculation(f):
    # 通道 7（10.8 μm）原始 DN。EV_Emissive 的 Slope=[0.0002, 0.01, 0.01]、
    # Intercept=[0,0,0]，所以通道 7 的辐亮度缩放系数就是 0.01。
    DN = f['Data/EV_Emissive'][1,:].astype(np.float32)
    # 65533=坏探元 / 65534=探元饱和 / 65535=数据缺失。
    # 不屏蔽的话它们会被算成 Te≈486.9 K、Tbb≈487.1 K，污染 tb_max 与 tb_range。
    DN[DN >= 65533] = np.nan
    RAD = 0.01 * DN                       #获取辐亮度
    Te=Plank_inverse(RAD)
    A=1.00143
    B=-0.425257
    Tbb=A*Te+B   #计算通道黑体亮温
    return Tbb
#=================================数据匹配======================================
#将MERSI数据对应到PMR像元内
#-----------------------------方法1：最近点匹配-----------------------------------
#为每个PMR像元找距离最近的MERSI像元（过滤掉距离 > 2.5 km 的点）
#【已不再调用】原代码用它统计"2.5 km 内有几个点"来判有效点数，为此多建了一整棵 BallTree。
#  但 query(k=1) 的最近邻距离 <= 2.5 km  ⟺  query_radius(2.5 km) 非空，数学等价，
#  而 data_weighted_average() 已经给出了同样的信息（~isnan(tb_mean)）。函数保留备用。

def data_nearest(lon_pmr_1,lat_pmr_1,tb_mersi_1,lon_mersi_1,lat_mersi_1):

    #将经纬度转化为弧度
    pmr_rad = np.radians(np.column_stack([lat_pmr_1, lon_pmr_1]))
    tb_rad = np.radians(np.column_stack([lat_mersi_1,lon_mersi_1]))
    #构建BallTree
    tree = BallTree(tb_rad, metric="haversine",leaf_size=100)
    # 4. 查询最近邻
    distances, indices = tree.query(pmr_rad, k=1)
    distances_km = 6371 * distances.flatten()
    # 5. 赋值并过滤
    tb_near = tb_mersi_1[indices.flatten()]
    # lon_tb_near = lon_tb_1[indices.flatten()]
    # lat_tb_near = lat_tb_1[indices.flatten()]
    max_distance_km = 2.5
    valid_mask = distances_km <= max_distance_km
    tb_near[~valid_mask] = np.nan
    return tb_near

#--------------------------方法2：计算像元内的加权平均值---------------------------
#在PMR像元周围一定半径（2.5 km）范围内查找MERSI像元；
#按距离权重，计算同一PMR像元内所有MERSI亮温的加权平均与标准差，并计算亮温极差

def data_weighted_average(lon_pmr_1,lat_pmr_1,
                          tb_mersi_1,lon_mersi_1,lat_mersi_1):

    # 转换为球面坐标
    tb_rad = np.radians(np.column_stack([lat_mersi_1,
                                         lon_mersi_1]))
    pmr_rad = np.radians(np.column_stack([lat_pmr_1,
                                          lon_pmr_1]))
    #计算搜索半径
    EARTH_RADIUS = 6371.0
    search_radius_km =2.5
    search_radius_rad = search_radius_km / EARTH_RADIUS
    # 构建BallTree
    tree = BallTree(tb_rad, leaf_size=100,metric="haversine")
    # 查询半径内的所有TB点 ，返回索引与距离
    i ,d = tree.query_radius(pmr_rad,
                            r=search_radius_rad,
                            count_only=False,
                            return_distance=True,
                            )
    #初始化结果
    tb_mean = np.full_like(lon_pmr_1, np.nan, dtype=float)
    tb_std = np.full_like(lon_pmr_1, np.nan, dtype=float)
    count = np.zeros_like(lon_pmr_1, dtype=int)

    tb_min = np.full_like(lon_pmr_1, np.nan, dtype=float)
    tb_max = np.full_like(lon_pmr_1, np.nan, dtype=float)

    #计算
    for i, (indices, distances_rad) in enumerate(zip(i, d)):
        if len(indices) > 0:
            tb_values = tb_mersi_1[indices]

            #(新增)
            tb_min[i] = np.nanmin(tb_values)
            tb_max[i] = np.nanmax(tb_values)

            distances_km = distances_rad * EARTH_RADIUS #转换为公里
            #权重计算
            weights = 1 / (distances_km + 1e-9)**2
            # 计算加权统计量
            if np.sum(weights) > 0:
                weighted_mean = np.average(tb_values, weights=weights)
                weighted_std = np.sqrt(np.average((tb_values - weighted_mean) ** 2, weights=weights))

                tb_mean[i] = weighted_mean
                tb_std[i] = weighted_std
                count[i] = len(indices)

    #计算极差：tb_max-tb_min
    #  原写法是遍历 tb_list，取 nanmax(arr)-nanmin(arr)；而 tb_list[i] 与
    #  tb_max[i]/tb_min[i] 取自同一个 tb_values，二者数学恒等 → 直接相减，逐位相同。
    #  好处：不再为每个 PMR 点额外保留一份完整亮温数组。
    tb_range = tb_max - tb_min

    return tb_mean,tb_std,tb_range,tb_min,tb_max

#=============================时间匹配工具函数====================================
#时间匹配：找出与PMR文件时间上交叠的【全部】MERSI文件与对应的地理定位文件GEOHK
#从文件名中解析时间戳；
#time_stamp_mersi()/time_stamp_pmr()：从文件名解析时间戳（未改动）；
#time_matching()：一个 PMR 轨道段文件 = 半个轨道 ≈ 46.4 min，对应 10 个 5 min 切片。
#  做法是"向下取整到 5 min 网格、再往后连数 10 格"得到目标时间戳集合，
#  再按集合筛出真实存在的 MERSI 文件 —— 是【一对多】，不是一对一的"时间最接近"；
#同时生成对应的MERSI地理文件路径（通过文件名替换："0500M"变为"GEOHK"）

def time_stamp_mersi(file_mersi):
    name_mersi = os.path.basename(file_mersi)

    # 提取日期时间部分（YYYYMMDD_HHmm）
    time_mersi=name_mersi.split('_')[4] + "_" + name_mersi.split('_')[5]
    time_mersi=datetime.strptime(time_mersi, "%Y%m%d_%H%M")
    return time_mersi

def time_stamp_pmr(file_pmr):
    name_pmr = os.path.basename(file_pmr)

    # 提取日期时间部分（YYYYMMDD_HHmm）
    time_pmr= name_pmr.split('_')[7] + "_" + name_pmr.split('_')[8]
    time_pmr=datetime.strptime(time_pmr, "%Y%m%d_%H%M")
    return time_pmr

#------------------------------------------------------------------------------
# 一个 PMR 轨道段文件 = 半个轨道 ≈ 46.4 min，对应 10 个 5 min 切片
N_SLICES    = 10    # MERSI 切片个数
GRANULE_MIN = 5     # MERSI 切片长度（min）

def time_matching(pmr_file, mersi_by_time,
                  n_slices=N_SLICES, granule_min=GRANULE_MIN):
    """PMR 轨道段文件 -> 与其时间窗相交的全部 MERSI 文件。

    把 PMR 文件名里的时间戳向下取整到 5 min 网格，再往后连数 n_slices 格，
    得到目标时间戳集合，然后在 MERSI 时间索引里取实际存在的文件。

    mersi_by_time: {datetime: [文件路径, ...]}，由主程序用 time_stamp_mersi() 建一次。
    返回 (mersi_files, mersi_geo_files)，两个列表一一对应、顺序一致。
    缺文件时该格自然为空，不会像"序号对齐"那样错位；跨日由 datetime 自动处理。
    """
    t0 = time_stamp_pmr(pmr_file)
    t0 -= timedelta(minutes=t0.minute % granule_min)      # 向下取整到 5 min 网格

    mersi_list, geo_list = [], []
    for k in range(n_slices):
        key = t0 + timedelta(minutes=granule_min * k)
        for f in mersi_by_time.get(key, []):              # 缺文件时自然跳过
            mersi_list.append(f)
            p = Path(f)
            geo_list.append(str(p.parent / p.name.replace("0500M", "GEOHK")))
    return mersi_list, geo_list

#==============================核心数据处理模块==================================
#==============================核心数据处理模块==================================
#完成一个PMR轨道段与【其对应的全部 MERSI 切片】的匹配（一对多）
#读取 PMR 文件一次；MERSI 侧逐个切片读取，逐块把结果累积到 PMR 全长数组上；
#不把 10 个切片拼成一个大数组（7000 万像元，内存会爆）；
#使用data_weighted_average()做空间匹配并计算亮温统计特征（平均、标准差、极差、极值）
#筛选有效点,将匹配后的物理量与亮温计算结果一起返回字典
#使用data_nearest()进行空间匹配（逻辑：确定达到设定的有效匹配点数量，则匹配成功）；
#调用data_weighted_average()计算亮温统计特征（平均、标准差、极差）
#筛选有效点,将匹配后的物理量与亮温计算结果一起返回字典

def process_file(pmr_file, mersi_files, mersi_geo_files, min_valid_points=10):
    log(f"开始 {os.path.basename(pmr_file)}")
    # Step 1: 读取数据
    # 读取 PMR 文件
    try:
        f1 = hp.File(pmr_file, "r")
    except Exception as e:
        print(f"[跳过] 无法读取 PMR 文件 {pmr_file}: {e}")
        return None

    #经纬度
    lat_pmr = f1['Geo_Fields/Latitude'][:, :, 1]
    lon_pmr = f1['Geo_Fields/Longitude'][:, :, 1]
    #近地表降水率
    precip_near_surface = f1['SLV/precipRateNearSurface'][:]
    precip_near_surface=np.where(precip_near_surface <= 0.1,np.nan,precip_near_surface)
    precip_near_surface=np.where(precip_near_surface == -9999.9,np.nan,precip_near_surface)
    log(f"读完 lat/lon + precipRateNearSurface（PMR 网格 {lat_pmr.shape}）")

    #--------------------------------------------------------------------------
    #(新增)8邻域连通域分析

    # 东亚区域
    east_asia_mask = (
        (lon_pmr >= 100) &
        (lon_pmr <= 140) &
        (lat_pmr >= 10) &
        (lat_pmr <= 50)
        )
    precip_for_label = precip_near_surface.copy()
    precip_for_label[~east_asia_mask] = np.nan

    rain_mask = ((~np.isnan(precip_near_surface)) & (precip_near_surface > 0.5))

    structure = np.ones((3,3))

    system_labels, n_system = label(rain_mask,structure=structure)

    #系统大小统计
    unique_labels, counts = np.unique(system_labels,return_counts=True)

    valid = unique_labels > 0
    unique_labels = unique_labels[valid]
    counts = counts[valid]

    size_dict = dict(zip(unique_labels, counts))
    log(f"8 邻域连通域完成，雨系统 {n_system} 个")

    #--------------------------------------------------------------------------

    # 【重要】3 个 3D 廓线场（precip_type / precip_rate / ze / height）故意不在这里读！
    #   实测（n_pmr=229333, nbin=400）：三个 float32 场 = 229333*400*4*3 ≈ 1.10 GB，
    #   而它们要到函数最后构造输出时才用得上。放在这里会让「读入 → 匹配循环」
    #   全程背着这 1.1 GB，再叠加 MERSI 侧（每片 7.02M 点：lat/lon/tb ≈ 110 MB
    #   ＋ BallTree 内部 float64 副本 ≈ 112 MB ＋ query_radius 对象数组），
    #   RSS 被顶过服务端上限 → SIGKILL。
    #   已改到下面 Step 5：一次读一个场、抽完有效列立刻释放。
    #--------------------------------------------------------------------------

    # ---------- Step 2: 逐个 MERSI 切片累积亮温统计 ----------
    # 【为什么不把 10 个切片先拼成一个大数组】
    #   10 个 granule = 7020 万像元；np.column_stack([lat,lon]) 一步就转成 float64 双份
    #   （约 2.1 GiB），再给 BallTree 一份，内存必然爆。逐个切片处理峰值只有 1/10。
    lon_pmr_1 = lon_pmr.flatten()
    lat_pmr_1 = lat_pmr.flatten()
    n_pmr = lon_pmr_1.size

    tb_mean  = np.full(n_pmr, np.nan)
    tb_std   = np.full(n_pmr, np.nan)
    tb_range = np.full(n_pmr, np.nan)
    tb_min   = np.full(n_pmr, np.nan)
    tb_max   = np.full(n_pmr, np.nan)
    claimed  = np.zeros(n_pmr, dtype=bool)     # 是否已被某个切片认领

    _t_sl = time.time()
    for i_sl, (mf, gf) in enumerate(zip(mersi_files, mersi_geo_files), 1):
        try:
            with hp.File(mf, "r") as f2, hp.File(gf, "r") as g2:
                lat_m = g2['Geolocation/Latitude'][:].flatten().astype(np.float32)
                lon_m = g2['Geolocation/Longitude'][:].flatten().astype(np.float32)
                tb_m  = Tbb_calculation(f2).flatten()
        except Exception as e:
            print(f"[跳过] 无法读取 {mf} 或 {gf}: {e}")
            continue

        # GEOHK 的无效定位用 -999.9 填充。不掩掉的话 lon_m.min() = -999.9，
        # 下面 in_box 的「下界」直接失效 —— 实测候选 PMR 点会从 3 万暴涨到 13 万，
        # 全是白跑（BallTree 查询照做，但距离远超 2.5 km，一个都匹配不上）。
        # 这些填充像元在 haversine 意义下离任何 PMR 点约 7400 km，永远进不了 2.5 km
        # 邻域，所以掩掉它们【不改变任何匹配结果】，只去掉无效候选。
        n_read = int(lat_m.size)
        valid_geo = (np.abs(lon_m) <= 360.0) & (np.abs(lat_m) <= 90.0)
        if not valid_geo.all():
            lon_m = lon_m[valid_geo]
            lat_m = lat_m[valid_geo]
            tb_m  = tb_m[valid_geo]
            n_read = int(lat_m.size)

        # 落在本切片经纬度框内、且尚未被认领的 PMR 点
        # （相邻切片的经纬度框会重叠，claimed 避免边界点被赋值两次）
        in_box = (~claimed
                  & (lon_pmr_1 >= lon_m.min()) & (lon_pmr_1 <= lon_m.max())
                  & (lat_pmr_1 >= lat_m.min()) & (lat_pmr_1 <= lat_m.max()))
        idx = np.where(in_box)[0]
        if idx.size == 0:
            log(f"  切片 {i_sl}/{len(mersi_files)} | 有效像元 {n_read} | 无候选 PMR 点")
            continue

        m_, s_, r_, mn_, mx_ = data_weighted_average(
            lon_pmr_1[idx], lat_pmr_1[idx], tb_m, lon_m, lat_m)
        n_hit = int((~np.isnan(m_)).sum())
        log(f"  切片 {i_sl}/{len(mersi_files)} | 有效像元 {n_read} | "
            f"候选 {idx.size} → 匹配 {n_hit} | {time.time() - _t_sl:.1f} s")

        tb_mean[idx]  = m_
        tb_std[idx]   = s_
        tb_range[idx] = r_
        tb_min[idx]   = mn_
        tb_max[idx]   = mx_
        claimed[idx] |= ~np.isnan(m_)          # 只认领真正匹配上的点

    # 释放最后一个切片的 MERSI 数组（lat/lon/tb ≈ 110 MB），让下面读 3D 场时基线最低
    lat_m = lon_m = tb_m = in_box = idx = None
    gc.collect()
    log(f"MERSI 匹配完成 | 认领 {int(claimed.sum())} 点 | 累计 {time.time() - _t_sl:.1f} s")
    if not claimed.any():
        print(f"[跳过] {os.path.basename(pmr_file)} 与 MERSI 无空间重合")
        return None

    lon_crop = lon_pmr_1
    lat_crop = lat_pmr_1

    # ---------- Step 3: 有效点数 ----------
    # 等价于原来的 data_nearest 统计：BallTree 的 query(k=1) 最近邻距离 <=2.5 km
    #   <=>  query_radius(2.5 km) 非空，所以下面这个计数与它完全一致，但省掉一整棵树。
    valid_count = int(np.sum(~np.isnan(tb_mean)))
    if valid_count < min_valid_points:
        print(f"空间匹配点数不足（有效点数 {valid_count} < {min_valid_points}），跳过")
        return None

    # ---------- Step 4: 先把 valid_mask 定下来（只用小数组，不碰 3D 场）----------
    # arr.reshape(-1, nbin) 与 np.transpose(arr,(2,0,1)).reshape(nbin,-1) 完全等价，
    # 但前者是零拷贝视图，后者要整份复制（三个数组约省 1.1 GiB）。
    precip_near_surface_1 = precip_near_surface.flatten()
    system_labels_1 = system_labels.flatten()
    system_id_1 = np.where(system_labels_1 == 0, -1, system_labels_1)

    # 有效数据筛选（tb_mean 等现在已经是全长数组，不需要再裁剪）
    valid_mask = ~(np.isnan(tb_mean) | np.isnan(tb_std) | np.isnan(tb_range)
                   | np.isnan(tb_min)
                   | np.isnan(precip_near_surface_1)
                   )

    # ==================================================================
    # 【可选】研究区域限制 —— 需要你决定
    #   原代码的 in_region_mask 只是"单个 MERSI 切片的经纬度外接框"（lon 67~97），
    #   与上面写的 east_asia_mask（lon 100~140）并不吻合；去掉裁剪之后，
    #   现在会把整条轨道（约 55°N ~ 55°S）的有效点全部输出。
    #   若只想保留东亚区域，取消下面三行的注释即可：
    # region_mask = ((lon_crop >= 100) & (lon_crop <= 140) &
    #                (lat_crop >= 10)  & (lat_crop <= 50))
    # valid_mask &= region_mask
    # ==================================================================
    log(f"有效点 {int(valid_mask.sum())} / {valid_mask.size}")

    tb_mean_valid = tb_mean[valid_mask]
    tb_std_valid = tb_std[valid_mask]
    tb_range_valid = tb_range[valid_mask]
    lon_valid = lon_crop[valid_mask]
    lat_valid = lat_crop[valid_mask]

    #(新增)
    tb_min_valid = tb_min[valid_mask]
    system_id_valid = system_id_1[valid_mask]
    system_size_valid = np.array([size_dict.get(i, 0) for i in system_id_valid])

    precip_near_surface_valid = precip_near_surface_1[valid_mask]

    # ---------- Step 5: 3-D 廓线场，一次只读一个，抽完有效列立刻释放 ----------
    #   三个场同时持有 ≈ 1.10 GB；改成「读一个 → 抽有效列 → del」后，峰值只留一个场
    #   ≈ 367 MB。数值与原写法完全一致（同一个数组的同一列，列顺序也一致）。
    #   顺带把 -9999.9 填充值改成原地标记，省掉 np.where 再分配一份等大的临时数组。
    nbin_ = f1['SLV/precipRate'].shape[2]

    precip_rate = f1['SLV/precipRate'][:]
    precip_rate[precip_rate == -9999.9] = np.nan
    precip_rate_valid = precip_rate.reshape(-1, nbin_).T[:, valid_mask]
    del precip_rate

    ze = f1['SLV/zFactorCorrected'][:]
    ze[ze == -9999.9] = np.nan
    ze_valid = ze.reshape(-1, nbin_).T[:, valid_mask]
    del ze

    height = f1['PRE/height'][:]
    height_valid = height.reshape(-1, nbin_).T[:, valid_mask]
    del height

    precip_type = f1['CSF/typePrecip'][:]
    precip_type_valid = precip_type.flatten()[valid_mask]
    del precip_type

    log(f"廓线 {precip_rate_valid.shape[0]} 层 × {precip_rate_valid.shape[1]} 点已就绪")
    return {
        "tb_mean": tb_mean_valid,
        "tb_std": tb_std_valid,
        "tb_range": tb_range_valid,
        "lon": lon_valid,
        "lat": lat_valid,
        "precip_near_surface": precip_near_surface_valid,
        "precip_type": precip_type_valid,
        "precip_rate": precip_rate_valid,
        "ze": ze_valid,
        "height": height_valid,
        "tb_min": tb_min_valid,
        "system_id": system_id_valid,
        "system_size": system_size_valid,
            }


#====================================数据储存===================================
#将每次匹配结果保存为HDF5文件中的一个group
#group名格式为 "YYYYMMDD_HHMM"（对应PMR文件时间）

def save_to_h5(filepath, group_name, data_dict):
    with hp.File(filepath,"a") as f :
        if group_name in f :
            print(f"[跳过]{group_name}已存在")
            return
        group = f.create_group(group_name)
        for k,v in data_dict.items():
            group.create_dataset(k,data=v,compression="gzip")
        print(f"[保存] {group_name}")

#==============================================================================
#主程序执行部分：
#获取PMR与MERSI 文件列表，并按时间给 MERSI 建一次索引；
#遍历每个PMR文件，用 time_matching() 找出它对应的【全部】MERSI 切片（通常 10 个），检查是否已处理；
#如果能找到，则执行process_file()完成该 PMR 轨道段与这批 MERSI 切片的空间匹配和计算，调用 save_to_h5()保存结果；
#【注意】输出文件必须换新名字：group名 = PMR时间戳，写进已存在的文件会因 [跳过] 而静默保留旧结果。

def main():
    parser = argparse.ArgumentParser(description="Match FY-3G PMR and MERSI-RM inputs.")
    parser.add_argument("--month", required=True, help="Target month in YYYYMM format.")
    parser.add_argument("--pmr-dir", required=True, type=Path)
    parser.add_argument("--mersi-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--start-date", type=datetime.fromisoformat)
    parser.add_argument("--end-date", type=datetime.fromisoformat, help="Inclusive calendar day.")
    parser.add_argument("--exclude-group", action="append", default=[])
    args = parser.parse_args()
    month_start = datetime.strptime(args.month, "%Y%m")
    next_month = (month_start.replace(day=28) + timedelta(days=4)).replace(day=1)
    START_DATE = args.start_date or month_start
    END_DATE = (args.end_date + timedelta(days=1) - timedelta(seconds=1)
                if args.end_date else next_month - timedelta(seconds=1))
    if not (month_start <= START_DATE <= END_DATE < next_month):
        parser.error("The date window must lie inside --month.")
    pmr_dir, mersi_dir, output_dir = args.pmr_dir, args.mersi_dir, args.output
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    EXCLUDE_GROUPS = set(args.exclude_group)

    pmr_files = sorted([
        os.path.normpath(os.path.join(pmr_dir, f))
        for f in os.listdir(pmr_dir) if f.endswith(".HDF")
                        ])
    mersi_files = sorted([
        os.path.normpath(os.path.join(mersi_dir, f))
        for f in os.listdir(mersi_dir) if f.endswith("0500M_V1.HDF")
                          ])
    # mersi_geo_files = sorted([os.path.join(mersi_geo_dir, f) for f in os.listdir(mersi_geo_dir) if f.endswith(".HDF")])

    #【新增】按时间给 MERSI 文件建一次索引：{时间戳: [文件路径, ...]}
    #  time_matching() 会按"PMR 时间戳向下取整到 5 min 网格 + 往后 10 格"去查这张表。
    #  不建索引的话，每个 PMR 文件都要对全月 8000+ 个文件名做一次 strptime。
    mersi_by_time = {}
    for _f in mersi_files:
        mersi_by_time.setdefault(time_stamp_mersi(_f), []).append(_f)
    print(f"索引完成：{len(mersi_files)} 个 MERSI 文件，{len(mersi_by_time)} 个不同时间戳")


    # ============================================================================
    # 处理日期范围
    # ----------------------------------------------------------------------------
    # 为了降低长时间连续运行导致的内存压力，建议分两次运行：
    # 第一次：2024-06-01 ~ 2024-06-15
    # 第二次：2024-06-16 ~ 2024-06-30
    #
    # 每次运行都是独立 Python 进程，因此第一段结束后内存会真正释放。
    # 只需要修改下面两个日期，不改变任何科学计算逻辑。
    # ============================================================================
    pmr_files = [
        f for f in pmr_files
        if START_DATE <= time_stamp_pmr(f) <= END_DATE
    ]

    print(
        f"本次处理 PMR 日期范围："
        f"{START_DATE:%Y-%m-%d} ~ {END_DATE:%Y-%m-%d}"
    )
    print(f"本次待处理 PMR 文件数：{len(pmr_files)}")

    pmr_files = [
        f for f in pmr_files
        if time_stamp_pmr(f).strftime("%Y%m%d_%H%M") not in EXCLUDE_GROUPS
    ]

    print(f"排除异常时刻：{EXCLUDE_GROUPS}")
    print(f"排除后，最终 PMR 文件数：{len(pmr_files)}")

    # 逐日处理文件
    _T_RUN = time.time()
    for _n_done, pmr_file in enumerate(pmr_files, 1):

        group_name = time_stamp_pmr(pmr_file).strftime("%Y%m%d_%H%M")

        with hp.File(output_dir, "a") as f:
                if group_name in f:
                    print(f"[跳过] {group_name} 已经处理过")
                    continue

        mersi_list, geo_list = time_matching(pmr_file, mersi_by_time)
        if not mersi_list:
            print(f"[跳过] {group_name} 找不到对应的 MERSI 文件")
            continue

        log(f"── {group_name} | MERSI 切片 {len(mersi_list)} 个 | "
            f"第 {_n_done}/{len(pmr_files)} 个")
        _t0 = time.time()
        result = process_file(pmr_file, mersi_list, geo_list, min_valid_points=10)
        if result is None :
            continue

        save_to_h5(output_dir, group_name, result)
        log(f"✔ {group_name} 完成 | {result['tb_mean'].size} 点 | "
            f"{time.time() - _t0:.1f} s | 全程累计 {(time.time() - _T_RUN) / 60:.1f} min")

        # 当前 PMR 的结果已经写入 HDF5，不再需要留在内存中
        del result
        gc.collect()


if __name__ == "__main__":
    main()
