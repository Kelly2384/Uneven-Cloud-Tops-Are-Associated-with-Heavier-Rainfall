import h5py
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from scipy.stats import binned_statistic_2d
import matplotlib as mpl
import cmaps
from matplotlib.colors import BoundaryNorm 

mpl.rcParams["font.family"] = 'Arial'  #默认字体类型
mpl.rcParams["mathtext.fontset"] = 'cm' #数学文字字体
mpl.rcParams["font.size"] = 18   #字体大小
mpl.rcParams["axes.linewidth"] = 1   #轴线边框粗细

h5_file = r'.../data/PMR_MERSI_merge/merge_data_202406_2.h5'
tb_means = []
tb_ranges = []
precip_near_surfaces=[]
tb_stds=[]
lons=[]
lats=[]

with h5py.File(h5_file, "r") as f:
    for date_key in f.keys():  # 遍历每个 group
        tb_mean = f[date_key]["tb_mean"][:]
        tb_range = f[date_key]["tb_range"][:]
        precip_near_surface=f[date_key]["precip_near_surface"][:]
        tb_std=f[date_key]["tb_std"][:]
        lon=f[date_key]["lon"][:]
        lat=f[date_key]["lat"][:]
        
        tb_means.append(tb_mean)
        tb_ranges.append(tb_range)
        precip_near_surfaces.append(precip_near_surface)
        tb_stds.append(tb_std)
        lons.append(lon)
        lats.append(lat)
        
# 拼接
tb_means = np.concatenate(tb_means)
tb_ranges = np.concatenate(tb_ranges)      
precip_near_surfaces=np.concatenate(precip_near_surfaces)
tb_stds=np.concatenate(tb_stds)
lons=np.concatenate(lons)
lats=np.concatenate(lats)

precip_near_surfaces=np.where(precip_near_surfaces<=0.1,np.nan,precip_near_surfaces)

mask = ~np.isnan(tb_means) & ~np.isnan(tb_ranges) & ~np.isnan(precip_near_surfaces) & ~np.isnan(tb_stds)
tb_means = tb_means[mask]
tb_ranges = tb_ranges[mask] 
precip_near_surfaces=precip_near_surfaces[mask]  
tb_stds=tb_stds[mask]
lons=lons[mask]
lats=lats[mask]

#==============================================================================
cmap2=cmaps.MPL_GnBu
# 定义分段区间
bounds = [0, 0.4,0.6,0.8, 1,1.3,1.5,1.7, 2, 4, 6,8,10]
norm = BoundaryNorm(bounds, ncolors=cmap2.N)

# 设置分箱
x_bins = np.linspace(200, tb_means.max(), 40)
y_bins = np.linspace(tb_stds.min(), 15, 40)

# 统计 count / median
count_stat, x_edge, y_edge, _ = binned_statistic_2d(tb_means, tb_stds, precip_near_surfaces, statistic='count', bins=[x_bins, y_bins])
median_stat, _, _, _ = binned_statistic_2d(tb_means, tb_stds, precip_near_surfaces, statistic='mean', bins=[x_bins, y_bins])

# mask 少样本格子
min_count = 5
stat_plot = np.where(count_stat >= min_count, median_stat, np.nan)

# 计算每个格子里的平均降水率
stat, x_edge, y_edge, binnumber = binned_statistic_2d(
    tb_means, tb_stds, precip_near_surfaces, statistic="median", bins=[x_bins, y_bins]
)
# 绘制热力图
plt.figure(figsize=(8,6),dpi=400)
X, Y = np.meshgrid(x_edge, y_edge)
pcm = plt.pcolormesh(
    X, Y, stat_plot.T, 
    cmap=cmap2, 
    norm=norm,  
)
cbar = plt.colorbar(pcm)
# ticks=[0.0,0.1,0.2,0.4,0.3,0.5,1,1.5,2,2.5,3]
cbar.set_ticks(bounds)
ticklabels = [f"{t:.1f}" for t in bounds]
ticklabels[-1] = " mm h$^{-1}$"
cbar.set_ticklabels(ticklabels)

plt.xlabel("TB$_{avg}$ (K)")
plt.ylabel("TB$_{SD}$ (K)")
plt.savefig(
    "Figure2.svg",
    format="svg",
    bbox_inches="tight"
)





