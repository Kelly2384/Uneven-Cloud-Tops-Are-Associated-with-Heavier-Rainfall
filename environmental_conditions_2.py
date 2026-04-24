import h5py
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import xarray as xr
from scipy.stats import binned_statistic_2d
import matplotlib as mpl
from sklearn.linear_model import LinearRegression
from matplotlib.pyplot import MultipleLocator
from matplotlib.colors import BoundaryNorm
import matplotlib.cm as cm
import matplotlib
from scipy.stats import pearsonr,t

mpl.rcParams["font.family"] = 'Arial'  #默认字体类型
mpl.rcParams["mathtext.fontset"] = 'cm' #数学文字字体
mpl.rcParams["font.size"] = 17   #字体大小
mpl.rcParams["axes.linewidth"] = 1   #轴线边框粗细

plt.rcParams["text.usetex"] = False

#===========================读取PMR-MERSI匹配数据================================
#2406数据（待更新）
h5_file = r"...\data\PMR_MERSI_merge\merge_data_202406_2.h5"
# 用来存放每一个 date_key 的像元级 DataFrame
pixel_df_list = []

with h5py.File(h5_file, "r") as f:
    for date_key in f.keys():  #读取每个观测时间的数据
        tb_mean = f[date_key]["tb_mean"][:]
        tb_range = f[date_key]["tb_range"][:]
        precip_near_surface = f[date_key]["precip_near_surface"][:]
        tb_std = f[date_key]["tb_std"][:]
        lon = f[date_key]["lon"][:]
        lat = f[date_key]["lat"][:]
        height = f[date_key]["height"][:]
        ze = f[date_key]["ze"][:]
        
        #计算回波顶高
        mask_ze = ze > 20
        echo_top = np.where(
           mask_ze.any(axis=0),
           np.nanmax(np.where(mask_ze, height, np.nan), axis=0),
           np.nan
           )
        #有效值筛选
        precip_near_surface = np.where(precip_near_surface <= 0.1,np.nan,precip_near_surface)
        valid_mask = (~np.isnan(tb_mean) &~np.isnan(tb_range) &~np.isnan(tb_std) &~np.isnan(precip_near_surface))
        tb_mean = tb_mean[valid_mask]
        tb_range = tb_range[valid_mask]
        tb_std = tb_std[valid_mask]
        precip_near_surface = precip_near_surface[valid_mask]
        lon = lon[valid_mask]
        lat = lat[valid_mask]
        echo_top = echo_top[valid_mask]
        
        #区分云相态
        mean_bins = [213, 233, 253, 273, 293]
        tb_groups = np.digitize(tb_mean, mean_bins)

        #混合相
        mix_mask = (tb_groups == 2) | (tb_groups == 3)
        if np.sum(mix_mask) == 0:
            continue  # 这个时刻没有混合相云，直接跳过
            
        df_time = pd.DataFrame({
            "time": pd.to_datetime(date_key, format="%Y%m%d_%H%M"),#保留时间并转换格式？
            "tb_mean": tb_mean[mix_mask],
            "tb_range": tb_range[mix_mask],
            "tb_std": tb_std[mix_mask],
            "precip": precip_near_surface[mix_mask],
            "lon": lon[mix_mask],
            "lat": lat[mix_mask],
            "echo_top": echo_top[mix_mask]
        })

        pixel_df_list.append(df_time) 
print(f"完成读取，共得到 {len(pixel_df_list)} 个时刻的像元级 DataFrame")    

#==============================读取ERA5数据并插值================================
#single level data
era5_file1 = r"...\data\era5_202406\single_level.nc"
ds_era5_1 = xr.open_dataset(era5_file1)

#pressure levels data
era5_file2 = r"...\data\era5_202406\pressure_levels.nc"
ds_era5_2 = xr.open_dataset(era5_file2)

def standardize_lon_lat(ds):
    if ds.longitude.max() > 180:
        ds = ds.assign_coords(
            lon=((ds.longitude + 180) % 360) - 180
        ).sortby("longitude")
    ds = ds.sortby("latitude")
    return ds
ds_era5_1 = standardize_lon_lat(ds_era5_1)
ds_era5_2 = standardize_lon_lat(ds_era5_2)

#时空插值
def interp_era5_to_pixels(ds, df_pixel, mode="single", var_names=None):
    """
    mode = "single"   : 单层变量（如 CAPE）
    mode = "plevel"   : 压力层变量（计算 shear, dT, q850）
    """

    t_pixel = df_pixel["time"].iloc[0]
    t0 = t_pixel.floor("h")
    t1 = t0 + pd.Timedelta(hours=1)

    era5_times = ds.valid_time.values
    if (t0 not in era5_times) or (t1 not in era5_times):
        return None

    w1 = (t_pixel - t0) / (t1 - t0)
    w0 = 1.0 - w1

    ds_t0 = ds.sel(valid_time=t0)
    ds_t1 = ds.sel(valid_time=t1)

    lats = xr.DataArray(df_pixel["lat"].values, dims="points")
    lons = xr.DataArray(df_pixel["lon"].values, dims="points")

    out = {}

    # ===== 单层变量 =====
    if mode == "single":
        for var in var_names:
            v0 = ds_t0[var].interp(latitude=lats, longitude=lons)
            v1 = ds_t1[var].interp(latitude=lats, longitude=lons)
            out[var] = (w0 * v0 + w1 * v1).values

    # ===== 压力层诊断变量 =====
    elif mode == "plevel":

        def interp_var(var, level):
            v0 = ds_t0[var].sel(pressure_level=level).interp(latitude=lats, longitude=lons)
            v1 = ds_t1[var].sel(pressure_level=level).interp(latitude=lats, longitude=lons)
            return w0 * v0 + w1 * v1

        # 水平风
        u850 = interp_var("u", 850)
        v850 = interp_var("v", 850)
        u500 = interp_var("u", 500)
        v500 = interp_var("v", 500)

        # 垂直风切变
        out["shear_850_500"] = np.sqrt(
            (u500 - u850)**2 + (v500 - v850)**2
        ).values

        # 温度差
        t850 = interp_var("t", 850)
        t500 = interp_var("t", 500)
        out["dT_850_500"] = (t850 - t500).values

        # 比湿
        q850 = interp_var("q", 850)
        out["q_850"] = q850.values

    return out

#定义ERA5的数据源配置
era5_sources = [
    {
        "ds": ds_era5_1,
        "mode": "single",
        "vars": ["cape"]
    },
    {
        "ds": ds_era5_2,
        "mode": "plevel",
        "vars": None
    }
]

#主循环
df_final_list = []

for df_time in pixel_df_list:

    df_time = df_time.copy()
    success = True

    for src in era5_sources:

        era5_interp = interp_era5_to_pixels(
            ds=src["ds"],
            df_pixel=df_time,
            mode=src["mode"],
            var_names=src["vars"]
        )

        if era5_interp is None:
            success = False
            break

        for var in era5_interp:
            df_time[var] = era5_interp[var]

    if success:
        df_final_list.append(df_time)

df_all_pixels = pd.concat(df_final_list, ignore_index=True)

print(df_all_pixels.head())

#============================环境变量可视化分析===================================
colors = {
    "cape": "#F3F1B6",      # 原始 CAPE 黄
    "shear": "#8FDEE3",     # 柔和暖黄橙
    "dT": "#F78779",        # 橙色
    "q": "#499BC0"          # 珊瑚红
}

def plot_binned_box(
    ax, df, value_col, value_plot_col,
    bin_labels, color,
    yscale=None, ylim=None,
    ylabel="", panel_label=""
):
    # 分组
    groups = [
        g[value_plot_col].values
        for _, g in df.groupby("tb_std_bin", observed=True)
    ]

    median_vals = [np.nanmedian(g) for g in groups]
    mean_vals   = [np.nanmean(g)   for g in groups]
    x = np.arange(len(groups))

    # 箱线图
    ax.boxplot(
        groups,
        positions=x,
        widths=0.6,
        showfliers=False,
        patch_artist=True,
        boxprops=dict(facecolor=color, edgecolor="black", linewidth=1.2),
        medianprops=dict(color="black", linewidth=2),
        whiskerprops=dict(color="black", linewidth=1.2),
        capprops=dict(color="black", linewidth=1.2)
    )

    # 中位数 & 均值
    ax.plot(x, median_vals, "-o", color="black", lw=1.5, ms=5, label="Median")
    ax.plot(x, mean_vals, "--o", color="gray",  lw=1.8, ms=4, alpha=1, label="Mean")

    # x 轴
    ax.set_xticks(x)
    ax.set_xticklabels(bin_labels, fontsize=14)
    # ax.set_xlabel(r"TB$_{SD}$ (K)", fontsize=14)

    # y 轴
    ax.set_ylabel(ylabel, fontsize=16)
    if yscale == "log":
        ax.set_yscale("log")
        from matplotlib.ticker import LogLocator, LogFormatterMathtext, NullLocator
        ax.yaxis.set_major_locator(LogLocator(base=10))
        ax.yaxis.set_major_formatter(LogFormatterMathtext())
        ax.yaxis.set_minor_locator(NullLocator())

    if ylim is not None:
        ax.set_ylim(*ylim)

    ax.set_title(panel_label,loc='left')
    # # panel 标注
    # ax.text(
    #     0.02, 0.98, panel_label,
    #     transform=ax.transAxes,
    #     ha="left", va="top",
    #     fontsize=15, fontweight="bold"
    # )
    
#数据分箱
df = df_all_pixels.copy()

bin_edges  = np.arange(0, 12, 2)
bin_labels = ['0–2', '2–4', '4–6', '6–8', '8–10']

df["tb_std_bin"] = pd.cut(
    df["tb_std"],
    bins=bin_edges,
    labels=bin_labels,
    include_lowest=True
)

df = df.dropna(subset=["tb_std_bin"])
vars_needed = ["cape", "shear_850_500", "dT_850_500", "q_850"]
df = df.dropna(subset=vars_needed)

eps = 1.0
df["cape_plot"]  = df["cape"] + eps
df["shear_plot"] = np.abs(df["shear_850_500"]) + 1e-2
df["dT_plot"]    = df["dT_850_500"]
df["q_plot"]     = df["q_850"] * 1e3

#----------------------------------绘图----------------------------------------
fig, axes = plt.subplots(2, 2, figsize=(9, 9), dpi=330,sharex=True)
axes[1, 0].set_xlabel(r"TB$_{SD}$ (K)", fontsize=14)
axes[1, 1].set_xlabel(r"TB$_{SD}$ (K)", fontsize=14)
# fig.text(0.5, 0.005, "TB_${SD}$ (K)", ha="center")
plot_binned_box(
    axes[0, 0], df,
    "cape", "cape_plot",
    bin_labels,
    colors["cape"],
    yscale="log", ylim=(1e-1, 1e3),
    ylabel=r"J kg$^{-1}$",
    panel_label="(a) CAPE"
)

plot_binned_box(
    axes[0, 1], df,
    "shear", "shear_plot",
    bin_labels,
    colors["shear"],
    yscale=None, ylim=(0, 40),
    ylabel=r"m s$^{-1}$",
    panel_label="(b) Wind Shear$_{850-500}$"
)

plot_binned_box(
    axes[1, 0], df,
    "dT", "dT_plot",
    bin_labels,
    colors["dT"],
    yscale=None, ylim=(10, 40),
    ylabel=r"K",
    panel_label="(c) $\Delta T_{850–500}$"
)

plot_binned_box(
    axes[1, 1], df,
    "q", "q_plot",
    bin_labels,
    colors["q"],
    yscale=None, ylim=(0, 20),
    ylabel=r"g kg$^{-1}$",
    panel_label="(d) $q_{850}$"
)

# 只保留一个图例
axes[0, 0].legend(
    loc="upper left",
    fontsize=13,
    frameon=False,
    handlelength=2.5
)

plt.tight_layout()
plt.savefig(
    "Figure4.svg",
    format="svg",
    bbox_inches="tight"
)
plt.show()






