"""为人工复核生成标准化事件序列图。

本脚本只读取原始数据和本工作区新版 main/tracking 生成的结果表，不修改已有数据、
追踪结果或生命阶段标签。当前默认从五种自动标签中各选一个示例事件。
"""

from __future__ import annotations

import argparse
import ast
import gc
from datetime import datetime
from pathlib import Path

import h5py
import cmaps
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.ticker import AutoMinorLocator, FuncFormatter, MaxNLocator
import numpy as np
import pandas as pd
from netCDF4 import Dataset
from scipy.ndimage import label as nd_label
from cloud_domain import read_cloud_objects, validate_cloud_metadata


# 全局绘图样式：与原稿 case_study.py 保持一致（Arial 字体、cm 公式字体、
# 15 pt 基准字号、1 pt 轴线）。
matplotlib.rcParams.update({
    "font.family": "Arial",
    "mathtext.fontset": "cm",
    "text.usetex": False,
    "font.size": 15,
    "axes.linewidth": 1,
})


TB_THRESHOLD = 235.0
# 左栏是否画原始 TBB 时间序列。最终方案仅显示 tb_mean 和 tb_min 的观测曲线，
# 不再显示双侧拟合、MCS 像元数、自动阶段、support 或前后斜率。
SHOW_SERIES_PANELS = True
# 时间间隔固定为 30 min；相邻两帧变化达到 1.5 K 等价于 3 K h^-1。
# 该阈值只作为人工判读“显著变化”的统一尺度，不在图中自动判定生命阶段。
FRAME_INTERVAL_H = 0.5
SIGNIFICANT_RATE_K_H = 3.0
# 九宫格是否叠加「被追踪冷云对象」的轮廓线（白色细线）。
# 2026-10-13 小皇帝提出：合并 / 拆分时，一条轮廓比一个质心点更能说明问题 ——
# 能直接看出这块云在九帧里的位置与形态演变，也能一眼认出哪一帧并进来了别的云。
SHOW_TRACK_OUTLINE = True
# 是否额外叠加**全部** 235 K 冷云边界（黑色细线）。默认关闭：
# 本项目分辨率细（2 km），235 K 边界很碎，全画上去容易糊成一片。
SHOW_ALL_COLD_OUTLINE = False
# 仅为重画 2026-10-19 空间方案统一前的历史复核图保留；新分析默认关闭。
LEGACY_FULL_DISK_LABELS = False
# 左图降水散点的基准尺寸（点²）。注意 s 是**物理尺寸，不随视场缩放**：
# 视场越宽，同一个点相对降水团就显得越大（实测 PMR 像元间距约 3.5–4 km，
# 窄视场 5.5° 时 s=2 刚好盖住 1 个像元，宽视场 41° 时会盖住 6 个、糊成一团）。
# 所以实际用 rain_marker_size() 按视场自适应，下面三个常量是它的基准与上下限。
RAIN_MARKER_SIZE = 2.0
RAIN_MARKER_MIN = 0.5
RAIN_MARKER_MAX = 2.0
# 基准场景：约 10° 视场、30°N（≈ 964 km），此时基准尺寸 2.0 观感正好。
RAIN_MARKER_REF_KM = 964.0


def rain_marker_size(lon_span_deg, centroid_lat):
    """按视场宽度自适应散点尺寸，让一个点代表的地理范围基本恒定。

    与「视场实际公里跨度」的平方成反比，再用上下限夹住 ——
    窄视场不至于虚成一片，宽视场也不至于糊成一团。
    """
    eff_km = abs(float(lon_span_deg)) * 111.32 * np.cos(np.radians(float(centroid_lat)))
    if not np.isfinite(eff_km) or eff_km <= 0:
        return RAIN_MARKER_SIZE
    size = RAIN_MARKER_SIZE * (RAIN_MARKER_REF_KM / eff_km) ** 2
    return float(np.clip(size, RAIN_MARKER_MIN, RAIN_MARKER_MAX))
TIME_LABELS = {-4: "-2 h", -3: "-1.5 h", -2: "-1 h", -1: "-0.5 h",
               0: "0 h", 1: "+0.5 h", 2: "+1 h", 3: "+1.5 h", 4: "+2 h"}
STAGE_ORDER = ["developing", "mature", "dissipating", "transition", "uncertain"]
RAIN_BOUNDS = np.array([0, 0.4, 0.8, 1.5, 3, 5, 10, 20, 100], dtype=float)
RAIN_TICKS = RAIN_BOUNDS[1:-1]
TB_BOUNDS = np.arange(190, 301, 5)
# 亮温色条只显示这些整刻度。前 7 个取值间隔 15 K、在色条上等距，
# 末位取 300（色条最右端），标签显示为 K。其中包含 235 K 冷云阈值，
# 颜色分级数量不变。
TB_TICKS = [190, 205, 220, 235, 250, 265, 280, 300]
# 降水配色改用原稿 case_study.py 使用的 cmaps.precip_11lev（共 12 色）。
# 当前降水分级为 8 个区间，故在该配色上均匀取 8 色，分级与归一化含义保持不变。
RAIN_CMAP = ListedColormap(
    cmaps.precip_11lev(np.linspace(0.0, 1.0, len(RAIN_BOUNDS) - 1)),
    name="precip_11lev_8",
)

# 以 235 K 为明确色彩分界：冷云使用白—蓝色系，较暖环境使用绿—黄—橙—红色系。
# 每个颜色对应一个 5 K 区间，235 K 两侧不做连续插值，以突出冷云边界。
TB_COLORS = [
    # 190–235 K：冷云
    "#f7f7ff", "#e4e7ff", "#cbd2fa", "#aab9f3", "#849deb",
    "#5d7fde", "#3d61cb", "#2749af", "#19378f",
    # 235–300 K：环境及较暖云区
    "#008b45", "#00a84f", "#2fbe43", "#68cf32", "#a2dc25",
    "#d4e31d", "#f3dc1c", "#ffc22a", "#ff9d24", "#ff761e",
    "#f24f1d", "#d92c1d", "#b51217",
]
TB_CMAP = ListedColormap(TB_COLORS, name="cold_cloud_235")
RAIN_NORM = BoundaryNorm(RAIN_BOUNDS, RAIN_CMAP.N, clip=True)
TB_NORM = BoundaryNorm(TB_BOUNDS, TB_CMAP.N, clip=True)


def format_lon(value, _position):
    return f"{value:g}°E" if value >= 0 else f"{abs(value):g}°W"


def format_lat(value, _position):
    return f"{value:g}°N" if value >= 0 else f"{abs(value):g}°S"


def format_coordinates(ax):
    """统一设置经纬度主刻度和随图幅变化的次刻度。

    刻度文字沿用全局 17 pt 基准字号；主刻度与次刻度线的外观在此统一设置，
    避免不同面板混用不同样式。
    """
    ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
    ax.xaxis.set_major_formatter(FuncFormatter(format_lon))
    ax.yaxis.set_major_formatter(FuncFormatter(format_lat))
    ax.xaxis.set_minor_locator(AutoMinorLocator(2))
    ax.yaxis.set_minor_locator(AutoMinorLocator(2))
    ax.tick_params(which="major", length=4, width=1, direction="out")
    ax.tick_params(which="minor", length=2, width=1, direction="out")


def parse_ids(value: str) -> list[int]:
    """安全解析 original_system_ids 字段，不执行其中的任意代码。"""
    try:
        parsed = ast.literal_eval(value)
    except (ValueError, SyntaxError):
        return []
    if isinstance(parsed, (list, tuple)):
        return [int(item) for item in parsed]
    return []


def read_h5_event(h5_path: Path, time_key: str, source_ids: list[int],
                  rc_dir: Path | None = None, mcs_id: int | None = None):
    """读某个时次的降水像元。

    优先用 `rc_pixels/<time_key>.npz`（由 `main.py --rc-pixels-dir` 生成）：
    它记录了每个降水像元归属本时次的哪个 track（MCS_ID），
    于是能精确取出「属于本事件的那一份降水」。

    没有 sidecar 时退回按**原始系统编号**筛选 —— 注意这对 `segmented` 事件
    会把**整个未分割的雨团**都画出来（2026-10-13 发现的老问题）。
    """
    if rc_dir is not None and mcs_id is not None:
        sidecar = Path(rc_dir) / f"{time_key}.npz"
        if sidecar.exists():
            with np.load(sidecar) as z:
                sel = z["owner"] == int(mcs_id)
                return z["lon"][sel], z["lat"][sel], z["precip"][sel]
    with h5py.File(h5_path, "r") as source:
        group = source[time_key]
        lon = np.asarray(group["lon"][:])
        lat = np.asarray(group["lat"][:])
        precip = np.asarray(group["precip_near_surface"][:])
        system_id = np.asarray(group["system_id"][:])
    selected = np.isin(system_id, source_ids)
    return lon[selected], lat[selected], precip[selected]


def read_h9_full(path: Path):
    """Read the shared tracking-domain objects, before any display-only crop.

    Keep all small labels here: filtering never renumbers surviving objects,
    so tracked IDs remain identical for either minimum-pixel setting.
    """
    if not LEGACY_FULL_DISK_LABELS:
        return read_cloud_objects(path, tb_threshold=TB_THRESHOLD, min_mcs_pixels=0)

    # 历史 0930 结果是在 H9 全圆盘上先标记冷云后取得的 mcs_id；必须用同一
    # 口径才能让旧 tracking 表中的编号继续对应。该分支只由显式命令行开关启用。
    with Dataset(path) as nc:
        lon = np.asarray(nc.variables["longitude"][:])
        lat = np.asarray(nc.variables["latitude"][:])
        tb = np.ma.filled(np.ma.asarray(nc.variables["tbb_13"][:], dtype=np.float32), np.nan)
    tb = np.squeeze(tb)
    labels, _ = nd_label(
        np.isfinite(tb) & (tb < TB_THRESHOLD),
        structure=np.ones((3, 3), dtype=np.int8),
    )
    return lon, lat, tb, labels


def crop_frame(lon1d, lat1d, tb, labels, extent):
    """按视场裁出窗口（外扩 2 个像元），再把一维经纬度展开成二维网格。

    逐帧从内存里的共享追踪域数组裁剪，避免重复读盘。
    """
    lon_min, lon_max, lat_min, lat_max = extent
    cols = np.flatnonzero((lon1d >= lon_min) & (lon1d <= lon_max))
    rows = np.flatnonzero((lat1d >= lat_min) & (lat1d <= lat_max))
    if rows.size and cols.size:
        r0, r1 = max(0, rows[0] - 2), min(tb.shape[0], rows[-1] + 3)
        c0, c1 = max(0, cols[0] - 2), min(tb.shape[1], cols[-1] + 3)
    else:
        r0, r1, c0, c1 = 0, tb.shape[0], 0, tb.shape[1]
    lon2d, lat2d = np.meshgrid(lon1d[c0:c1], lat1d[r0:r1])
    return lon2d, lat2d, tb[r0:r1, c0:c1], labels[r0:r1, c0:c1]


def h9_path(h9_dir: Path, file_name: str) -> Path:
    direct = h9_dir / file_name
    if direct.exists():
        return direct
    matches = list(h9_dir.rglob(file_name))
    if not matches:
        raise FileNotFoundError(f"H9 file not found: {file_name}")
    return matches[0]


def load_frames(track_group, h9_dir: Path) -> dict:
    """读入追踪表中已有时次的 H9 追踪域（含连通域标记），供后续复用。

    「按九帧云体并集确定视场」和「逐帧绘制」因此共用同一份内存数据，
    不会把每个约 123 MB 的文件读两遍。单帧读取失败时记下错误类型，
    由绘制环节留占位框。
    """
    frames = {}
    for _, track in track_group.iterrows():
        step = int(track.step)
        if step not in TIME_LABELS:
            continue
        try:
            lon1d, lat1d, tb, labels = read_h9_full(h9_path(h9_dir, track.file))
            frames[step] = {"lon1d": lon1d, "lat1d": lat1d, "tb": tb,
                            "labels": labels, "error": None}
        except (FileNotFoundError, OSError, ValueError) as exc:
            frames[step] = {"error": type(exc).__name__}
    return frames


def event_extent(row, track_group, h5_path: Path, frames: dict,
                 rc_dir: Path | None = None) -> tuple[float, float, float, float]:
    """确定所有面板共用的固定空间范围。

    取「九个时次被追踪云体的外包框 ∪ 中心时次降水像元」，再加 15% 边距。
    刻意不做逐帧跟随居中：那样九帧的云体看起来一样大，生长与消散就看不出来了。
    只按中心帧取也不行 —— 五个示例里有四个事件有 7/9～9/9 个时次的云体被裁出画面。
    """
    lon_span: list[float] = []
    lat_span: list[float] = []
    for _, track in track_group.iterrows():
        step = int(track.step)
        frame = frames.get(step)
        if frame is None or frame.get("error") is not None:
            continue
        if track.status not in {"matched", "center"} or not np.isfinite(float(track.mcs_id)):
            continue
        mask = frame["labels"] == int(float(track.mcs_id))
        if not mask.any():
            continue
        rows = np.flatnonzero(mask.any(axis=1))
        cols = np.flatnonzero(mask.any(axis=0))
        lon_span += [float(frame["lon1d"][cols[0]]), float(frame["lon1d"][cols[-1]])]
        lat_span += [float(frame["lat1d"][rows[0]]), float(frame["lat1d"][rows[-1]])]

    # 中心时次的降水像元也必须完整落在视场内。
    rain_lon, rain_lat, _ = read_h5_event(
        h5_path, row.time_key, parse_ids(row.original_system_ids),
        rc_dir=rc_dir, mcs_id=int(row.MCS_ID),
    )
    if rain_lon.size:
        lon_span += [float(rain_lon.min()), float(rain_lon.max())]
        lat_span += [float(rain_lat.min()), float(rain_lat.max())]

    lon_span = [v for v in lon_span if np.isfinite(v)]
    lat_span = [v for v in lat_span if np.isfinite(v)]
    if not lon_span or not lat_span:
        # 兜底：九个时次都没取到云体，退回以中心降水系统质心为中心的 4° 窗口。
        lon_span = [float(row.centroid_lon) - 2.0, float(row.centroid_lon) + 2.0]
        lat_span = [float(row.centroid_lat) - 2.0, float(row.centroid_lat) + 2.0]

    lon_min, lon_max = min(lon_span), max(lon_span)
    lat_min, lat_max = min(lat_span), max(lat_span)
    pad_lon = max(1.5, 0.15 * (lon_max - lon_min))
    pad_lat = max(1.5, 0.15 * (lat_max - lat_min))
    lon_lo, lon_hi = lon_min - pad_lon, lon_max + pad_lon
    lat_lo, lat_hi = lat_min - pad_lat, lat_max + pad_lat

    # 边距不得越过共享冷云追踪域（lon 80~170、lat 0~60）。
    # 云体贴近数据边界时，padding 会把视场推到边界外，那一侧就会留下一条
    # 没有数据的空白带（4/130 个事件踩到）。这里截到数据范围内 ——
    # 被截掉的本就是空白，云体不受影响。
    probe = next((f for f in frames.values()
                  if f.get("error") is None and "lon1d" in f), None)
    if probe is not None:
        lon_lo = max(lon_lo, float(probe["lon1d"].min()))
        lon_hi = min(lon_hi, float(probe["lon1d"].max()))
        lat_lo = max(lat_lo, float(probe["lat1d"].min()))
        lat_hi = min(lat_hi, float(probe["lat1d"].max()))
    return lon_lo, lon_hi, lat_lo, lat_hi


def draw_series_panels(tbb_ax, area_ax, row, track_group):
    """绘制原始 TBB 和 MCS 像元数时间序列，供人工判读生命阶段。

    横轴用「相对事件中心的小时数」，与右侧九帧标题（-2 h … +2 h）同一口径，
    这样曲线上的点能和九个面板一一对应。
    时间基准必须是**中心帧的 H9 时刻**（tracking 表里 status=="center" 那行的
    datetime），不能用 h5 的 time_key —— 后者是 PMR 过境时刻（如 0559），
    与 H9 的整点半点网格（如 0600）差一分钟，会让各点落在 -1.98 这类非整数上，
    拟合线也随之整体错位。
    固定采用 30 min 间隔；显著变化阈值为 3 K h^-1，即相邻两帧 1.5 K。
    本面板不做自动阶段分类，也不显示拟合、support 或斜率。
    """
    window = track_group[track_group["step"].isin(TIME_LABELS)].sort_values("step")
    if window.empty:
        return
    center_rows = window[window["status"] == "center"]
    center_key = center_rows.iloc[0]["datetime"] if not center_rows.empty else row.time_key
    center = datetime.strptime(center_key, "%Y%m%d_%H%M")
    hours = np.array([
        (datetime.strptime(value, "%Y%m%d_%H%M") - center).total_seconds() / 3600.0
        for value in window["datetime"]
    ], dtype=float)
    tb_mean = window["tb_mean"].to_numpy(dtype=float)
    tb_min = window["tb_min"].to_numpy(dtype=float)
    pixels = window["n_pixels"].to_numpy(dtype=float)
    # 未匹配帧的 n_pixels=0 表示没有匹配到对象，并不等于云体面积为零。
    pixels = np.where(np.isfinite(tb_mean), pixels, np.nan)
    order = np.argsort(hours)
    hours, tb_mean, tb_min, pixels = (
        arr[order] for arr in (hours, tb_mean, tb_min, pixels)
    )

    tbb_ax.plot(hours, tb_mean, "o-", color="#1f77b4", markersize=4.0,
                linewidth=1.1, label="TBB mean")
    tbb_ax.plot(hours, tb_min, "s-", color="#d62728", markersize=3.4,
                linewidth=1.0, label="TBB min")

    tbb_ax.axvline(0.0, color="#999999", linewidth=1.0, linestyle=":")

    tb_all = np.concatenate([tb_mean[np.isfinite(tb_mean)], tb_min[np.isfinite(tb_min)]])
    lo, hi = float(tb_all.min()), float(tb_all.max())
    span = max(hi - lo, 1.0)
    tbb_ax.set_ylim(lo - 0.10 * span, hi + 0.20 * span)
    tbb_ax.set_ylabel("TBB (K)", fontsize=13)
    # 不用图例，直接在曲线首端标名字，避免遮住曲线。
    if np.isfinite(tb_mean).any():
        i0 = int(np.argmax(np.isfinite(tb_mean)))
        tbb_ax.annotate("mean", xy=(hours[i0], tb_mean[i0]), xytext=(4, 5),
                        textcoords="offset points", color="#1f77b4",
                        fontsize=11, fontweight="bold")
    if np.isfinite(tb_min).any():
        j0 = int(np.argmax(np.isfinite(tb_min)))
        tbb_ax.annotate("min", xy=(hours[j0], tb_min[j0]), xytext=(4, -14),
                        textcoords="offset points", color="#d62728",
                        fontsize=11, fontweight="bold")
    tbb_ax.tick_params(labelbottom=False)

    area_ax.plot(hours, pixels, "o-", color="#2ca02c", markersize=4.0, linewidth=1.1)
    area_ax.set_ylabel("MCS pixels", fontsize=13)
    area_ax.set_xlabel("Hours relative to event center", fontsize=13)

    lo_h = float(np.nanmin(hours))
    hi_h = float(np.nanmax(hours))
    ticks = [t for t in np.arange(np.ceil(lo_h), np.floor(hi_h) + 0.01, 1.0)]
    if not any(abs(t) < 1e-9 for t in ticks):
        ticks.append(0.0)
        ticks.sort()
    for ax in (tbb_ax, area_ax):
        ax.set_xlim(lo_h - 0.15, hi_h + 0.15)
        ax.set_xticks(ticks)
        ax.xaxis.set_minor_locator(AutoMinorLocator(2))
        ax.tick_params(axis="both", labelsize=12)
        ax.grid(alpha=0.2, linewidth=0.6)
    area_ax.set_xticklabels([f"{t:g}" for t in ticks])


def draw_cold_outline(ax, lon2d, lat2d, mask, **kwargs):
    if np.any(mask):
        ax.contour(lon2d, lat2d, mask.astype(float), levels=[0.5], **kwargs)


def read_pmr_swath_edges(pmr_path: Path, extent: tuple[float, float, float, float]):
    """Read the two outer PMR scan rays without filtering on precipitation."""
    with h5py.File(pmr_path, "r") as source:
        latitude = source["Geo_Fields/Latitude"][:, :, 1]
        longitude = source["Geo_Fields/Longitude"][:, :, 1]
    if latitude.ndim != 2 or latitude.shape != longitude.shape or latitude.shape[1] < 2:
        raise ValueError(f"Unexpected PMR geolocation shape: {pmr_path}")
    lon_min, lon_max, lat_min, lat_max = extent
    edges = []
    for ray in (0, -1):
        lon = np.mod(longitude[:, ray].astype(float), 360.0)
        lat = latitude[:, ray].astype(float)
        # NaNs split the path at the view boundary and at invalid coordinates.
        valid = (np.isfinite(lon) & np.isfinite(lat)
                 & (lon_min - 2 <= lon) & (lon <= lon_max + 2)
                 & (lat_min - 2 <= lat) & (lat <= lat_max + 2))
        edges.append((np.where(valid, lon, np.nan), np.where(valid, lat, np.nan)))
    return edges


def draw_pmr_swath(ax, edges):
    for lon, lat in edges:
        ax.plot(lon, lat, color="black", linewidth=1.25, zorder=7)


def draw_event(row, stage_row, track_group, h5_path: Path, h9_dir: Path, out_path: Path,
               rc_dir: Path | None = None, pmr_path: Path | None = None,
               extent_override: tuple[float, float, float, float] | None = None,
               output_dpi: int = 300):
    track_group = track_group.sort_values("step")
    # 追踪域只读一次：既用于确定共用视场，也用于逐帧绘制。
    frames = load_frames(track_group, h9_dir)
    extent = event_extent(row, track_group, h5_path, frames, rc_dir=rc_dir)
    if extent_override is not None:
        extent = extent_override
    lon_min, lon_max, lat_min, lat_max = extent
    pmr_edges = read_pmr_swath_edges(pmr_path, extent) if pmr_path is not None else None

    fig = plt.figure(figsize=(14.5, 11.5))

    # 左栏：开了曲线面板时依次为降水图、原始 TBB 序列和 MCS 像元数；
    # 关掉时只在中间一行放降水图，与九宫格中间一行齐平。
    # 左栏与右侧行高一致，正方形面板会自动取到 2.89 in（与九宫格子图等大）。
    outer = fig.add_gridspec(
        1, 2, width_ratios=[1, 3], wspace=0.06,
        left=0.055, right=0.985, bottom=0.115, top=0.96,
    )
    left_grid = outer[0, 0].subgridspec(3, 1, hspace=0.18)
    sequence_grid = outer[0, 1].subgridspec(3, 3, wspace=0.025, hspace=0.18)
    if SHOW_SERIES_PANELS:
        rain_ax = fig.add_subplot(left_grid[0, 0])
        series_tbb_ax = fig.add_subplot(left_grid[1, 0])
        series_area_ax = fig.add_subplot(left_grid[2, 0])
        series_tbb_ax.set_box_aspect(1)
        series_area_ax.set_box_aspect(1)
        # 降水色标挂在降水图下方，连刻度一共要占约 0.82 in，而格间空隙只有 0.52 in。
        # 面板本身要保持等大不能缩小，所以把中间那条曲线整体下移约 0.4 in 让位。
        _pos = series_tbb_ax.get_position()
        series_tbb_ax.set_position([_pos.x0, _pos.y0 - 0.034, _pos.width, _pos.height])
        draw_series_panels(series_tbb_ax, series_area_ax, row, track_group)
    else:
        rain_ax = fig.add_subplot(left_grid[1, 0])
    tbb_axes = []
    rain_lon, rain_lat, rain_rate = read_h5_event(
        h5_path, row.time_key, parse_ids(row.original_system_ids),
        rc_dir=rc_dir, mcs_id=int(row.MCS_ID),
    )
    if rain_rate.size:
        rain = rain_ax.scatter(
            rain_lon, rain_lat, c=rain_rate,
            s=rain_marker_size(lon_max - lon_min, row.centroid_lat),
            cmap=RAIN_CMAP, norm=RAIN_NORM, linewidths=0,
        )
        # 将降水色标固定在面板下方，避免与经度标题重叠。
        # 色条比面板略短（0.88 宽）；厚度取 0.080 面板高 ≈ 0.23 in，
        # 与亮温色条厚度一致。左图面板本身就小，刻度用 12 pt 才不会互相挤。
        rain_cax = rain_ax.inset_axes([0.06, -0.215, 0.88, 0.080])
        rain_cbar = fig.colorbar(
            rain,
            cax=rain_cax,
            orientation="horizontal",
            boundaries=RAIN_BOUNDS,
            ticks=RAIN_TICKS,
            spacing="uniform",
        )
        rain_labels = [f"{tick:g}" for tick in RAIN_TICKS]
        rain_labels[-1] = r"mm h$^{-1}$"
        rain_cbar.ax.set_xticklabels(rain_labels)
        rain_cbar.ax.tick_params(labelsize=12)
        # 末位单位标签改为左对齐，让其从最末刻度向右排列，避免压住「10」。
        rain_cbar.ax.get_xticklabels()[-1].set_ha("left")
        rain_cbar.ax.minorticks_off()
    rain_ax.scatter([row.centroid_lon], [row.centroid_lat], marker="+", c="black", s=70, linewidths=1.3)
    rain_ax.scatter([row.mcs_centroid_lon], [row.mcs_centroid_lat], marker="x", c="white", s=55, linewidths=1.5)
    if pmr_edges is not None:
        draw_pmr_swath(rain_ax, pmr_edges)
    event_time = datetime.strptime(row.time_key, "%Y%m%d_%H%M")
    # 左图标题只显示降水事件发生时间，保留 UTC 标识，不加变量名和子图编号。
    rain_ax.set_title(event_time.strftime("%Y-%m-%d %H:%M UTC"), fontsize=15, loc="left")
    rain_ax.set_xlim(lon_min, lon_max)
    rain_ax.set_ylim(lat_min, lat_max)
    rain_ax.set_box_aspect(1)
    format_coordinates(rain_ax)
    rain_ax.grid(alpha=0.2)

    tbb_mappable = None
    for _, track in track_group.iterrows():
        step = int(track.step)
        if step not in TIME_LABELS:
            continue
        r, c = divmod(step + 4, 3)
        ax = fig.add_subplot(sequence_grid[r, c])
        tbb_axes.append(ax)
        frame = frames.get(step)
        if frame is None or frame.get("error") is not None:
            reason = frame["error"] if frame else "missing_frame"
            ax.text(0.5, 0.5, f"data unavailable\n{reason}", ha="center", va="center",
                    transform=ax.transAxes, fontsize=12)
            ax.set_facecolor("#eeeeee")
        else:
            lon2d, lat2d, tb, labels = crop_frame(
                frame["lon1d"], frame["lat1d"], frame["tb"], frame["labels"], extent
            )
            view = np.ma.masked_invalid(tb)
            tbb_mappable = ax.pcolormesh(
                lon2d, lat2d, view, shading="auto", cmap=TB_CMAP, norm=TB_NORM,
            )
            # 全部 235 K 冷云边界（默认关闭；本项目 2 km 分辨率下边界很碎）。
            if SHOW_ALL_COLD_OUTLINE:
                draw_cold_outline(ax, lon2d, lat2d, tb < TB_THRESHOLD,
                                  colors="black", linewidths=0.55, alpha=0.9)
            object_id = None
            if track.status in {"matched", "center"} and np.isfinite(float(track.mcs_id)):
                object_id = int(float(track.mcs_id))
            if object_id is not None and SHOW_TRACK_OUTLINE:
                # 被追踪对象的边界：同一块云在九帧里逐帧描出来，便于追踪与识别合并。
                draw_cold_outline(ax, lon2d, lat2d, labels == object_id,
                                  colors="white", linewidths=1.2)
            ax.scatter([row.centroid_lon], [row.centroid_lat], marker="+", c="white", s=28, linewidths=0.8)
        if step == 0 and pmr_edges is not None:
            draw_pmr_swath(ax, pmr_edges)
        ax.set_xlim(lon_min, lon_max)
        ax.set_ylim(lat_min, lat_max)
        ax.set_box_aspect(1)
        format_coordinates(ax)
        panel_letter = chr(ord("a") + step + 4)
        unmatched_mark = " *" if track.status == "unmatched" else ""
        ax.set_title(
            f"({panel_letter}) {TIME_LABELS[step]}{unmatched_mark}",
            fontsize=15,
            loc="left",
        )
        if r != 2:
            ax.tick_params(labelbottom=False)
        if c != 0:
            ax.tick_params(labelleft=False)

    if tbb_mappable is not None:
        # 亮温色条单独建一个坐标轴，精确放到九宫格正下方居中。
        # 不能再用 ax=tbb_axes 的自动布局：那样色条位置在创建时就被固定，
        # 之后九宫格一旦重新定位，色条不会跟随，就会出现不居中。
        # 不设独立的 colorbar 标签，单位 K 单独放在最末刻度处；
        # 刻度中保留 235 K 以突出冷云阈值。
        fig.canvas.draw()
        boxes = [ax.get_position() for ax in tbb_axes]
        x0 = min(box.x0 for box in boxes)
        x1 = max(box.x1 for box in boxes)
        cbar_w = 0.8 * (x1 - x0)
        tbb_cax = fig.add_axes([0.5 * (x0 + x1) - 0.5 * cbar_w, 0.045, cbar_w, 0.020])
        tbb_cbar = fig.colorbar(
            tbb_mappable, cax=tbb_cax, orientation="horizontal",
            boundaries=TB_BOUNDS, ticks=TB_TICKS, spacing="uniform",
        )
        tbb_labels = [str(tick) for tick in TB_TICKS]
        tbb_labels[-1] = "K"
        tbb_cbar.ax.set_xticklabels(tbb_labels)
        tbb_cbar.ax.tick_params(labelsize=15)
        tbb_cbar.ax.minorticks_off()
    fig.savefig(out_path, dpi=output_dpi, bbox_inches="tight")
    plt.close(fig)
    gc.collect()


def select_events(lifecycle: pd.DataFrame, stages: pd.DataFrame,
                  all_events: bool = False, track_ids: list | None = None,
                  limit: int | None = None) -> pd.DataFrame:
    """挑出要画的事件。三种模式，优先级从高到低：

    1. 给了 `track_ids` —— 只画清单里的事件，按清单顺序；
    2. `all_events=True` —— 全部有效事件（`life_stage != "insufficient_data"`），
       按阶段顺序、阶段内按 track_id 排列（2024-06 全月共 130 个）；
    3. 都不给（默认）—— 每个阶段只挑像素最多的一个，用于快速抽样查看。
    `limit` 只用于调试，取前 N 个。
    """
    merged = lifecycle.merge(
        stages[["track_id", "life_stage", "center_datetime"]], on="track_id", how="inner")

    if track_ids:
        indexed = merged.set_index("track_id")
        missing = [t for t in track_ids if t not in indexed.index]
        if missing:
            print(f"警告：{len(missing)} 个 track_id 不在结果表里，已跳过"
                  f"（前几个：{missing[:5]}）")
        keep = [t for t in track_ids if t in indexed.index]
        merged = indexed.loc[keep].reset_index()
    elif all_events:
        merged = merged[merged.life_stage != "insufficient_data"].copy()
        stage_order = {stage: i for i, stage in enumerate(STAGE_ORDER)}
        merged["_stage_order"] = merged.life_stage.map(stage_order).fillna(len(STAGE_ORDER))
        merged = (merged.sort_values(["_stage_order", "track_id"])
                        .drop(columns="_stage_order"))
    else:
        picked = []
        for stage in STAGE_ORDER:
            candidates = merged[merged.life_stage == stage].sort_values(
                ["n_pixels", "track_id"], ascending=[False, True])
            if candidates.empty:
                raise ValueError(f"No event available for stage: {stage}")
            picked.append(candidates.iloc[0])
        merged = pd.DataFrame(picked)

    merged = merged.reset_index(drop=True)
    if limit is not None:
        merged = merged.head(limit).reset_index(drop=True)
    return merged


def main():
    global LEGACY_FULL_DISK_LABELS
    parser = argparse.ArgumentParser()
    parser.add_argument("--lifecycle", type=Path, required=True)
    parser.add_argument("--stages", type=Path, required=True)
    parser.add_argument("--tracking", type=Path, required=True)
    parser.add_argument("--h5", type=Path, required=True)
    parser.add_argument("--h9-dir", type=Path, required=True)
    parser.add_argument("--pmr-dir", type=Path, default=None,
                        help="原始PMR半轨道HDF目录；提供后仅在降水图与0 h云图画扫描带边界")
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--all-events", action="store_true",
                        help="画出全部有效事件（life_stage != insufficient_data），"
                             "而不是每个阶段只挑一个")
    parser.add_argument("--track-ids", type=Path, default=None,
                        help="只画清单里的事件，文件每行一个 track_id")
    parser.add_argument("--limit", type=int, default=None,
                        help="只画前 N 个事件，调试用")
    parser.add_argument("--rc-pixels-dir", type=Path, default=None,
                        help="降水像元归属 sidecar 目录（main.py 生成）；"
                             "存在时降水图精确到本事件，传 none 可关闭")
    parser.add_argument(
        "--legacy-full-disk-labels", action="store_true",
        help="仅用于重画旧 0930 结果：按旧方法在 H9 全圆盘标记冷云，并跳过新版空间元数据检查",
    )
    args = parser.parse_args()
    LEGACY_FULL_DISK_LABELS = args.legacy_full_disk_labels
    if args.out_dir is None:
        args.out_dir = args.lifecycle.resolve().parent / "review"
    if args.rc_pixels_dir is None:
        args.rc_pixels_dir = args.lifecycle.resolve().parent / "rc_pixels"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if str(args.rc_pixels_dir).lower() in {"none", "null"}:
        args.rc_pixels_dir = None
    elif not args.rc_pixels_dir.exists():
        print(f"提示：sidecar 目录不存在（{args.rc_pixels_dir}），"
              f"降水图将退回按原始系统编号绘制（segmented 事件会偏大）")
    lifecycle = pd.read_csv(args.lifecycle, encoding="utf-8-sig")
    minimum = int(lifecycle["cloud_min_pixels"].iloc[0]) if "cloud_min_pixels" in lifecycle else 0
    if not args.legacy_full_disk_labels:
        validate_cloud_metadata(lifecycle, TB_THRESHOLD, minimum)
    stages = pd.read_csv(args.stages, encoding="utf-8-sig")
    tracking = pd.read_csv(args.tracking, encoding="utf-8-sig")

    track_ids = None
    if args.track_ids is not None:
        track_ids = [line.strip() for line in
                     args.track_ids.read_text(encoding="utf-8-sig").splitlines()
                     if line.strip()]
    selected = select_events(lifecycle, stages, all_events=args.all_events,
                             track_ids=track_ids, limit=args.limit)
    n_total = len(selected)
    print(f"将绘制 {n_total} 个事件 -> {args.out_dir}")
    index_rows = []
    for i, (_, row) in enumerate(selected.iterrows(), 1):
        stage_row = stages[stages.track_id == row.track_id].iloc[0]
        group = tracking[tracking.track_id == row.track_id]
        filename = f"{row.track_id}_{row.life_stage}.png"
        output = args.out_dir / filename
        print(f"  [{i}/{n_total}] {row.track_id}  {row.life_stage}", flush=True)
        pmr_path = None
        if args.pmr_dir is not None:
            matches = list(args.pmr_dir.glob(f"FY3G_PMR*_{row.time_key}_5000M_*.HDF"))
            if len(matches) != 1:
                raise FileNotFoundError(f"Expected one PMR file for {row.time_key}, found {len(matches)}")
            pmr_path = matches[0]
        draw_event(row, stage_row, group, args.h5, args.h9_dir, output,
                   rc_dir=args.rc_pixels_dir, pmr_path=pmr_path)
        index_rows.append({
            "track_id": row.track_id,
            "life_stage": row.life_stage,
            "event_type": row.event_type,
            "center_datetime": row.center_datetime,
            "n_pixels": row.n_pixels,
            "mcs_n_pixels": row.mcs_n_pixels,
            "output_png": str(output),
        })
    pd.DataFrame(index_rows).to_csv(args.out_dir / "sample_index.csv", index=False, encoding="utf-8-sig")
    print(f"Created {len(index_rows)} sample figures in {args.out_dir}")


if __name__ == "__main__":
    main()
