import h5py as hp
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from scipy.stats import binned_statistic_2d
import matplotlib as mpl
import cartopy.crs as ccrs
from cartopy.mpl.gridliner import LONGITUDE_FORMATTER, LATITUDE_FORMATTER
from sklearn.neighbors import BallTree
#import matplotlib.colors as colors
from matplotlib.patches import Rectangle
from matplotlib.colors import BoundaryNorm
import matplotlib.cm as cm
import matplotlib
import cartopy.feature as cf                                             
from cartopy.mpl.ticker import LongitudeFormatter,LatitudeFormatter
import matplotlib.ticker as mticker

#换cmap
from cmcrameri import cm
import cmaps

mpl.rcParams["font.family"] = 'Arial'  #默认字体类型
mpl.rcParams["mathtext.fontset"] = 'cm' #数学文字字体
mpl.rcParams["font.size"] = 17   #字体大小
mpl.rcParams["axes.linewidth"] = 1   #轴线边框粗细
#------------------------------------------------------------------------------
#计算亮温
def Plank_inverse(RAD):   #普朗克逆变换
    wn=929.837              #等效中心波数
    c1=1.191066*10**-5
    c2=1.438833
    Te=(c2*wn)/np.log(1+c1*(wn**3)/RAD)   #计算等效黑体亮温
    return Te

def Tbb_calculation(f):
    RAD=0.01*f['Data/EV_Emissive'][1,:]   #获取辐亮度
    Te=Plank_inverse(RAD)
    A=1.00143
    B=-0.425257
    Tbb=A*Te+B   #计算通道黑体亮温
    return Tbb
#------------------------------------------------------------------------------
#--------------------------方法2：计算像元内的加权平均值----------------------------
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
    idx ,d = tree.query_radius(pmr_rad, 
                            r=search_radius_rad,
                            count_only=False,
                            return_distance=True,
                            ) 
    #初始化结果
    tb_mean = np.full_like(lon_pmr_1, np.nan, dtype=float)
    tb_std = np.full_like(lon_pmr_1, np.nan, dtype=float)
    count = np.zeros_like(lon_pmr_1, dtype=int)
    tb_list = [np.array([]) for _ in range(len(pmr_rad))]
    #计算
    for i, (indices, distances_rad) in enumerate(zip(idx, d)):
        if len(indices) > 0:
            tb_values = tb_mersi_1[indices]
            distances_km = distances_rad * EARTH_RADIUS #转换为公里
            tb_list[i] = tb_values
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
    tb_range = np.full(len(tb_list), np.nan)
    for i, arr in enumerate(tb_list):
        if len(arr) > 0:
            tb_range[i] = np.nanmax(arr) - np.nanmin(arr)
    
    return tb_mean,tb_std,idx,tb_range

#------------------------------------------------------------------------------
#20240726数据
path_pmr = ".../FY3G_PMR--_ORBD_L2_KuR_MLT_NUL_20240726_0233_5000M_V0.HDF"
f1=hp.File(path_pmr)
lat_pmr = f1['Geo_Fields/Latitude'][:,:,1]  # 注意：纬度 (nscan×nray×2)！
lon_pmr = f1['Geo_Fields/Longitude'][:,:,1]
precip_rate = f1['SLV/precipRate'][:]  # 降水率廓线
precip_near_surface = f1['SLV/precipRateNearSurface'][:] 
precip_near_surface=np.where(precip_near_surface==0,np.nan,precip_near_surface)
precip_near_surface=np.where(precip_near_surface==-9999.9,np.nan,precip_near_surface)
lon_pmr1=lon_pmr.flatten()
lat_pmr1=lat_pmr.flatten()
precip_near_surface1=precip_near_surface.flatten()


#读取风云3g-mersi产品(40n-54n,65e-95e)
path_mersi=".../FY3G_MERSI_GRAN_L1_20240726_0235_0500M_V1.HDF"
f2=hp.File(path_mersi)
path_mersi_g=".../FY3G_MERSI_GRAN_L1_20240726_0235_GEOHK_V1.HDF"
g2=hp.File(path_mersi_g)
#ref_650,ref_1640=get_reflectance(f2)
tb_mersi =Tbb_calculation(f2)
lat_mersi=g2['Geolocation/Latitude'][:]
lon_mersi=g2['Geolocation/Longitude'][:]
lon_mersi1=lon_mersi.flatten()
lat_mersi1=lat_mersi.flatten()
tb_mersi1=tb_mersi.flatten()


#融合数据的组图
tb_mean,tb_std,idx,tb_range=data_weighted_average(lon_pmr1,lat_pmr1,
                                                      tb_mersi1,
                                                      lon_mersi1,lat_mersi1)

#------------------------------------------------------------------------------

mask = ~np.isnan(tb_mean) & ~np.isnan(tb_range) & ~np.isnan(precip_near_surface1) & ~np.isnan(tb_std)
tb_mean2 = tb_mean[mask]
precip_near_surface2=precip_near_surface1[mask]  
tb_std2=tb_std[mask]
lon2=lon_pmr1[mask]
lat2=lat_pmr1[mask]
idx2=idx[mask]

#==============================================================================
cmap1=cmaps.GMT_no_green
#选择雨团研究
extent=[71.3,71.8,48.5,49]
proj = ccrs.PlateCarree()
fig = plt.figure(figsize=(12,12),dpi=300,constrained_layout=True)

ax1 = fig.add_subplot(2, 2, 3, projection=proj)
ax1.set_extent(extent)
ax1.set_title('(c) TB$_{\mathrm{avg}}$',loc='left')
ax1.set_xticks([71.3,71.8])#指定要显示的经纬度                      
ax1.set_yticks([48.5,49])                  
ax1.xaxis.set_major_formatter(LongitudeFormatter())#刻度格式转换为经纬度样式                       
ax1.yaxis.set_major_formatter(LatitudeFormatter())                        
ax1.xaxis.set_minor_locator(mticker.MultipleLocator(5))#刻度格式转换为经纬度样式                       
ax1.yaxis.set_minor_locator(mticker.MultipleLocator(5))  
ax1.minorticks_on()

# 定义分段区间
bounds = [215,220,225,230,235,240,245,250,255,260,265,270]
norm = BoundaryNorm(bounds, ncolors=cmap1.N)
sc1 = ax1.scatter(lon2, lat2,
                  c=tb_mean2,               
                  s=940,
                  cmap=cmap1,norm=norm,           
                  transform=proj,
                  rasterized=True
                  )
cbar=fig.colorbar(sc1,ax=ax1,orientation='horizontal',shrink=0.9,
                  pad=0.05,aspect=20)
# 只保留关键刻度
ticks1=[215,225,235,245,255,265,270]
cbar.set_ticks(ticks1)
ticklabels = [str(t) for t in ticks1]
ticklabels[-1] = "K"
cbar.set_ticklabels(ticklabels)
# 去掉所有 minor ticks
cbar.ax.tick_params(which="minor", bottom=False, top=False)

#------------------------------------------------------------------------------
ax2 = fig.add_subplot(2,2,2, projection=proj)
ax2.set_extent(extent)
ax2.set_title('(b) TB',loc='left')
ax2.set_xticks([71.3,71.8])#指定要显示的经纬度                      
ax2.set_yticks([48.5,49])                  
ax2.xaxis.set_major_formatter(LongitudeFormatter())#刻度格式转换为经纬度样式                       
ax2.yaxis.set_major_formatter(LatitudeFormatter())                        
ax2.xaxis.set_minor_locator(mticker.MultipleLocator(5))#刻度格式转换为经纬度样式                       
ax2.yaxis.set_minor_locator(mticker.MultipleLocator(5)) 
in_region_mask = (lon_mersi1 >= extent[0]) & (lon_mersi1 <= extent[1]) & \
                  (lat_mersi1 >= extent[2]) & (lat_mersi1 <= extent[3])
# #为每个暖云PMR点绘制对应的TB点
# for i in np.argwhere(in_region_mask):
#     i = tuple(i)  # 转换为元组索引
#     flat_i = np.ravel_multi_index(i, lon2.shape)  # 展平索引
#     # 获取该PMR点对应的TB点索引
#     tb_indices = idx2[flat_i]
#     if len(tb_indices) == 0:
#         continue          
#     # 获取TB点的经纬度
#     tb_lons = lon_mersi1[tb_indices]
#     tb_lats = lat_mersi1[tb_indices]
#     tb = tb_mersi1[tb_indices]   
#     sc2=ax2.scatter(tb_lons, tb_lats,
#                 c=tb,
#                 s=7.5, 
#                 cmap='jet',
#                 norm=norm, 
#                 ) 
tb_mersi_region=tb_mersi1[in_region_mask]
lon_mersi_region=lon_mersi1[in_region_mask]
lat_mersi_region=lat_mersi1[in_region_mask]
sc2 = ax2.scatter(
       lon_mersi_region, lat_mersi_region,
       c=tb_mersi_region,
       s=7.5,
       cmap=cmap1,
       norm=norm,
       rasterized=True
       
    )                  
sc22 = ax2.scatter(
        lon2,lat2,
        facecolors='none',
        edgecolors='black',    
        linewidths=1.3,       
        s=940,
        transform=proj,
        rasterized=True                                                                             
    ) 
cbar=fig.colorbar(sc2,ax=ax2,orientation='horizontal',shrink=0.9,
                  pad=0.05,aspect=20)
# 只保留关键刻度
cbar.set_ticks(ticks1)
ticklabels = [str(t) for t in ticks1]
ticklabels[-1] = "K"
cbar.set_ticklabels(ticklabels)
# 去掉所有 minor ticks
cbar.ax.tick_params(which="minor", bottom=False, top=False)

#------------------------------------------------------------------------------
ax3 = fig.add_subplot(2, 2, 1, projection=proj)
ax3.set_extent(extent)
ax3.set_title('(a) near-surface rain rate',loc='left')
ax3.set_xticks([71.3,71.8])#指定要显示的经纬度                      
ax3.set_yticks([48.5,49])                  
ax3.xaxis.set_major_formatter(LongitudeFormatter())#刻度格式转换为经纬度样式                       
ax3.yaxis.set_major_formatter(LatitudeFormatter())                        
ax3.xaxis.set_minor_locator(mticker.MultipleLocator(5))#刻度格式转换为经纬度样式                       
ax3.yaxis.set_minor_locator(mticker.MultipleLocator(5))

cmap2=cmaps.precip_11lev
# 定义分段区间
bounds = [0, 0.1, 0.2, 0.4,0.6,0.8, 1, 2, 4, 6]
norm = BoundaryNorm(bounds, ncolors=cmap2.N)
sc3 = ax3.scatter(lon2, lat2,
                  c=precip_near_surface2,               
                  s=940,
                  cmap=cmap2,norm=norm,           
                  transform=proj,
                  rasterized=True
                  )
cbar=fig.colorbar(sc3,ax=ax3,orientation='horizontal',shrink=0.9,
                  boundaries=bounds, ticks=bounds,
                  pad=0.05,aspect=20)
ticklabels = [str(t) for t in bounds]
ticklabels[-1] = " mm h$^{-1}$"
cbar.set_ticklabels(ticklabels)


#------------------------------------------------------------------------------
ax4 = fig.add_subplot(2,2,4, projection=proj)
ax4.set_extent(extent)
ax4.set_title('(d) TB$_{\mathrm{sd}}$',loc='left')
ax4.set_xticks([71.3,71.8])#指定要显示的经纬度                      
ax4.set_yticks([48.5,49])                  
ax4.xaxis.set_major_formatter(LongitudeFormatter())#刻度格式转换为经纬度样式                       
ax4.yaxis.set_major_formatter(LatitudeFormatter())                        
ax4.xaxis.set_minor_locator(mticker.MultipleLocator(5))#刻度格式转换为经纬度样式                       
ax4.yaxis.set_minor_locator(mticker.MultipleLocator(5)) 
# 定义分段区间
bounds = [0,0.5,1,1.5,2,3,4,5,6]
norm = BoundaryNorm(bounds, ncolors=cmap1.N)
sc4 = ax4.scatter(lon2, lat2,
                  c=tb_std2,               
                  s=940,
                  cmap=cmap1,norm=norm,           
                  transform=proj,
                  rasterized=True
                 
                  )
cbar=fig.colorbar(sc4,ax=ax4,orientation='horizontal',shrink=0.9,
                  boundaries=bounds, ticks=bounds,
                  pad=0.05,aspect=20)
ticklabels = [str(t) for t in bounds]
ticklabels[-1] = "K"
cbar.set_ticklabels(ticklabels)

plt.savefig(
    "Fig1.svg",
    dpi=300,
    format="svg",
    bbox_inches="tight"
)



