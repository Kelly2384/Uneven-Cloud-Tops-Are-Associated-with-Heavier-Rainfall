import h5py
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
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

#2406数据（待更新）
h5_file = r'.../data/PMR_MERSI_merge/merge_data_202406_2.h5'
tb_means = []
tb_ranges = []
precip_near_surfaces=[]
tb_stds=[]
lons=[]
lats=[]
echo_tops = []

with h5py.File(h5_file, "r") as f:
    for date_key in f.keys():  # 遍历每个 group
        tb_mean = f[date_key]["tb_mean"][:]
        tb_range = f[date_key]["tb_range"][:]
        precip_near_surface=f[date_key]["precip_near_surface"][:]
        tb_std=f[date_key]["tb_std"][:]
        lon=f[date_key]["lon"][:]
        lat=f[date_key]["lat"][:]
        height=f[date_key]["height"][:]
        ze=f[date_key]["ze"][:]
        
        #计算回波顶高
        mask = ze > 20
        echo_top = np.where(mask.any(axis=0),
                            np.nanmax(np.where(mask, height, np.nan), axis=0),
                            np.nan)
        
        tb_means.append(tb_mean)
        tb_ranges.append(tb_range)
        precip_near_surfaces.append(precip_near_surface)
        tb_stds.append(tb_std)
        lons.append(lon)
        lats.append(lat)
        echo_tops.append(echo_top)
        
# 拼接
tb_means = np.concatenate(tb_means)
tb_ranges = np.concatenate(tb_ranges)      
precip_near_surfaces=np.concatenate(precip_near_surfaces)
tb_stds=np.concatenate(tb_stds)
lons=np.concatenate(lons)
lats=np.concatenate(lats)
echo_tops=np.concatenate(echo_tops)

#km
echo_tops_km = echo_tops / 1000.0

precip_near_surfaces=np.where(precip_near_surfaces<=0.1,np.nan,precip_near_surfaces)

mask = ~np.isnan(tb_means) & ~np.isnan(tb_ranges) & ~np.isnan(precip_near_surfaces) & ~np.isnan(tb_stds)
tb_means = tb_means[mask]
tb_ranges = tb_ranges[mask] 
precip_near_surfaces=precip_near_surfaces[mask]  
tb_stds=tb_stds[mask]
lons=lons[mask]
lats=lats[mask]
echo_tops_km=echo_tops_km[mask]

bins = np.arange(215, 305, 10)  
mean_bins = [213, 233, 253, 273, 293]
tb_groups = np.digitize(tb_means, mean_bins)  # 得到每个点属于哪个区间

mix_mask= (tb_groups == 2) | (tb_groups == 3)
tb_mix = tb_means[mix_mask]

#==============================================================================
#二维直方图
# 定义分段区间
bounds = 0.01,0.03,0.05,0.1,0.3,0.5,1,3,5,10
norm = BoundaryNorm(bounds, ncolors=matplotlib.colormaps["YlOrRd"].N)

fig, axes = plt.subplots(2,2, figsize=(9,9), sharex=True, sharey=True,dpi=330)
axes = axes.ravel()
H_all = []
for i in range(len(mean_bins)-1):
    ax = axes[i]
    mask = tb_groups == (i+1)
    x=tb_stds[mask]
    y=precip_near_surfaces[mask]
    #--------------------------------------------------------------------------
    #二维直方图
    x_bins = np.arange(0, 10.5,0.5)
    y_bins = np.logspace(-1, 2,40)# Precip 区间 (0.1 - 100 mm/h，log 均匀)
    # # 定义对数分 bin
    # x_bins = np.logspace(np.log10(0.1), np.log10(10), 30)   # TB_std (0.1–10K)
    # y_bins = np.logspace(np.log10(0.1), np.log10(100), 30)  # Precip (0.1–100 mm/h)
    
    H, xedges, yedges = np.histogram2d(x,y, bins=[x_bins, y_bins])
    H_percent = H / H.sum() * 100
    H_percent[H_percent == 0] = np.nan
    H_all.append(H_percent)
    pcm = ax.pcolormesh(xedges, yedges, 
                        H_percent.T,
                        cmap="YlOrRd", 
                        shading="auto",
                        norm=norm
                        ) 
    #--------------------------------------------------------------------------
    #单对数坐标
    valid = (y > 0) & np.isfinite(x) & np.isfinite(y)
    if np.sum(valid) > 10:
        X = x[valid].reshape(-1,1)
        Y = np.log10(y[valid]).reshape(-1,1)

        reg = LinearRegression().fit(X, Y)
        a = float(reg.coef_[0,0])      # 斜率
        b = float(reg.intercept_)      # 截距

        # 预测
        x_fit = np.linspace(0, 10, 100).reshape(-1,1)
        y_fit = 10**(b + a * x_fit)

        # 残差与置信区间
        residuals = Y - reg.predict(X)
        dof = len(X) - 2
        s_err = np.sqrt(np.sum(residuals**2) / dof)
        mean_x = np.mean(X)
        se_slope = s_err / np.sqrt(np.sum((X - mean_x)**2))
        t_val = t.ppf(0.975, dof)
        a_lower, a_upper = a - t_val*se_slope, a + t_val*se_slope

        # 相关性
        r, p = pearsonr(X.ravel(), Y.ravel())

        # 绘制拟合线
        color = "black" if p < 0.05 else "gray"
        ax.plot(x_fit, y_fit, color=color, linewidth=2)
        
        # 处理显著性文本格式
        p_text = "p < 0.001" if p < 0.001 else f"p = {p:.3f}"
        n_samples = len(X)

        ax.text(
        0.05, 0.95,
        rf"$y = {10**b:.2f} \times 10^{{({a:.2f}x)}}$" + "\n"
        rf"$95\%\,\mathrm{{CI}}:[{a_lower:.2f},{a_upper:.2f}]$" + "\n"
        rf"${p_text}$" + "\n"
        rf"$n = {n_samples}$",
        transform=ax.transAxes,
        fontsize=14,
        va="top",
        ha="left",
        fontfamily="serif",
        linespacing=1.3,
        # bbox=dict(facecolor="white", alpha=0.8, edgecolor="none", boxstyle="round,pad=0.3")
    )

        # ax.text(0.05, 0.95,
        #         f"y = {10**b:.2f}·10^({a:.2f}x)\n"
        #         f"95% CI: [{a_lower:.2f}, {a_upper:.2f}]\n"
        #         f"p = {p:.3f}",
        #         transform=ax.transAxes,
        #         fontsize=15, va="top")

    # #拟合线-尝试双对数拟合
    # if len(x) > 10:
    #     X = np.log10(x + 1e-3).reshape(-1,1)
    #     Y = np.log10(y).reshape(-1,1)
        
    #     reg = LinearRegression().fit(X, Y)
    #     slope, intercept = reg.coef_[0,0], reg.intercept_
        
    #     # 转换公式
    #     slope = float(reg.coef_[0,0])
    #     intercept = float(reg.intercept_)
    #     a = slope
    #     C = 10**intercept
        
    #     # 相关性检验
    #     r, p = pearsonr(X.ravel(), Y.ravel())
        
        
    #     # 拟合预测
    #     x_fit = np.logspace(np.log10(0.1), np.log10(10), 100)
    #     X_fit = np.log10(x_fit).reshape(-1,1)
    #     Y_fit = reg.predict(X_fit)
    #     # 残差标准误差
    #     residuals = Y - reg.predict(X)
    #     dof = len(X) - 2
    #     s_err = np.sqrt(np.sum(residuals**2) / dof)

    #     # 计算置信区间（95%）
    #     t_val = t.ppf(0.975, dof)  # 95%置信水平
    #     mean_x = np.mean(X)
    #     se_fit = s_err * np.sqrt(1/len(X) + (X_fit - mean_x)**2 / np.sum((X - mean_x)**2))
    #     se_slope = s_err / np.sqrt(np.sum((X - mean_x)**2))  # 斜率标准误
    #     a_lower, a_upper = a - t_val*se_slope, a + t_val*se_slope
    #     # Y_fit_upper = Y_fit + t_val * se_fit
    #     # Y_fit_lower = Y_fit - t_val * se_fit

    #     # # 反变换回原尺度
    #     # y_fit = 10**Y_fit
    #     # y_fit_upper = 10**Y_fit_upper
    #     # y_fit_lower = 10**Y_fit_lower
    #     # 绘制拟合线
    #     x_fit = np.logspace(np.log10(0.1), np.log10(10), 100)
    #     y_fit = C * (x_fit**a)
    #     if p < 0.05:
    #         ax.plot(x_fit, y_fit, color="black", linewidth=2,label='fit')
    #     else:
    #         ax.plot(x_fit, y_fit, color="gray", linewidth=2,label='fit (p>0.05)')
                
            
        # # 在图中写公式 + 相关性
        # ax.text(0.05, 0.95,
        #         f"y={C:.2f}·x^{a:.2f}\n"
        #         f"95% CI: [{a_lower:.2f}, {a_upper:.2f}]\n"
        #         f"p={p:.3f}",
        #         transform=ax.transAxes,
        #         fontsize=15, va="top")
    #--------------------------------------------------------------------------
    # 优化
    print(ord("–"))  # 输出 8211 (U+2013)
    # ax.set_title(rf"${mean_bins[i]} \text{{–}} {mean_bins[i+1]}\ \mathrm{{K}}$")
    ax.set_title(f"{mean_bins[i]}\u2013{mean_bins[i+1]} K")
    # ax.set_title(f"${mean_bins[i]}$–${mean_bins[i+1]}$ K")

    ax.set_yscale("log")
    # ax.set_xscale("log")
    ax.set_ylim(1e-1, 1e2)
    # ax.set_xlim(1e-1,1e1)
    ax.set_xlim(0,10)
    ax.xaxis.set_ticks(range(0,10+2,2))
    # ax.legend(fontsize=14)
    

# [left, bottom, width, height]，取值范围 0~1，相对 figure 的比例
cax = fig.add_axes([0.99, 0.15, 0.02, 0.7]) 
ticks=[0.01,0.03,0.05,0.1,0.3,0.5,1,1.5,2,2.5,3]
cbar = fig.colorbar(pcm, cax=cax)
cbar.set_ticks(bounds)
ticklabels = [f"{t:.2f}" for t in bounds]
ticklabels[-1] = "%"
cbar.set_ticklabels(ticklabels)

fig.text(0.5, 0.005, "TB_${SD}$ (K)", ha="center")
fig.text(0.003, 0.5, "near-surface rain rate (mm h$^{-1}$)", va="center", 
         rotation="vertical")

plt.tight_layout()

print(ord('\u2013'))
plt.savefig(
    "Figure3.svg",
    format="svg",
    bbox_inches="tight"
)

