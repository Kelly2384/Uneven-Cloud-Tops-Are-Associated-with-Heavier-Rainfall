#实现PMR与MERSI的时空匹配，并计算亮温统计特征，最终输出为HDF5格式。
import numpy as np
import h5py as hp
from sklearn.neighbors import BallTree
import os
from datetime import datetime
from pathlib import Path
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
    RAD=0.01*f['Data/EV_Emissive'][1,:]   #获取辐亮度
    Te=Plank_inverse(RAD)
    A=1.00143
    B=-0.425257
    Tbb=A*Te+B   #计算通道黑体亮温
    return Tbb
#=================================数据匹配======================================
#将MERSI数据对应到PMR像元内
#-----------------------------方法1：最近点匹配-----------------------------------
#为每个PMR像元找距离最近的MERSI像元（过滤掉距离 > 2.5 km 的点）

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
    tb_list = [np.array([]) for _ in range(len(pmr_rad))]
    #计算
    for i, (indices, distances_rad) in enumerate(zip(i, d)):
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
    
    return tb_mean,tb_std,tb_list,tb_range

#=============================时间匹配工具函数====================================
#时间匹配：找出与PMR文件时间上最接近的MERSI文件与对应的地理定位文件GEOHK
#从文件名中解析时间戳；
#time_matching()：比较PMR文件与MERSI文件时间差，选出时间最接近的MERSI；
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
def time_matching(pmr_file,mersi_files):
    pmr_timestamp = time_stamp_pmr(pmr_file)
    
    # 获取PMR文件的日期和小时
    pmr_date = pmr_timestamp.date()
    # pmr_hour = pmr_timestamp.hour
    
    best_mersi_file = None
    best_time_diff = 180
    
    # 查找与PMR文件时间最接近的MERSI文件
    # 过滤出与PMR相同日期和小时的MERSI
    filtered_mersi_files = [
        mersi_file for mersi_file in mersi_files
        if time_stamp_mersi(mersi_file).date() == pmr_date #and time_stamp_mersi(mersi_file).hour == pmr_hour
    ]
    
    # 如果没有找到匹配
    if not filtered_mersi_files:
        return None, None
    
    # 找到时间最接近的 mersi 文件
    for mersi_file in mersi_files:
        mersi_timestamp = time_stamp_mersi(mersi_file)
        time_diff = abs((pmr_timestamp - mersi_timestamp).total_seconds())
        
        if time_diff < best_time_diff:
            best_time_diff = time_diff
            best_mersi_file = mersi_file
            
        # 如果没有找到匹配
    if best_mersi_file is None:
            return None, None
    
    best_mersi_path = Path(best_mersi_file)
    best_mersi_geo_file = str(best_mersi_path.parent 
                              / best_mersi_path.name.replace("0500M", "GEOHK"))
    
    return best_mersi_file,best_mersi_geo_file

#==============================核心数据处理模块==================================
#完成一对PMR–MERSI文件的完整匹配
#读取三个文件（PMR、MERSI、MERSI-GEO），提取关键变量：经纬度、降水率、反射率、亮温（调用计算亮温函数）等；
#把数据裁剪成空间重叠区域，减少计算量；
#使用data_nearest()进行空间匹配（逻辑：确定达到设定的有效匹配点数量，则匹配成功）；
#调用data_weighted_average()计算亮温统计特征（平均、标准差、极差）
#筛选有效点,将匹配后的物理量与亮温计算结果一起返回字典

def process_file(pmr_file, mersi_file, mersi_geo_file, min_valid_points=10):
    # Step 1: 读取数据
    # 读取 PMR 文件
    try:
        f1 = hp.File(pmr_file, "r")
    except Exception as e:
        print(f"[跳过] 无法读取 PMR 文件 {pmr_file}: {e}")
        return None

    # 读取 MERSI 文件和 GEO 文件
    try:
        f2 = hp.File(mersi_file, "r")
        g2 = hp.File(mersi_geo_file, "r")
    except Exception as e:
        print(f"[跳过] 无法读取 MERSI 文件 {mersi_file} 或 {mersi_geo_file}: {e}")
        return None
    #经纬度
    lat_pmr = f1['Geo_Fields/Latitude'][:, :, 1]
    lon_pmr = f1['Geo_Fields/Longitude'][:, :, 1]
    #近地表降水率
    precip_near_surface = f1['SLV/precipRateNearSurface'][:] 
    precip_near_surface=np.where(precip_near_surface==0,np.nan,precip_near_surface)
    precip_near_surface=np.where(precip_near_surface==-9999.9,np.nan,precip_near_surface)
    #降水类型
    precip_type = f1['CSF/typePrecip'][:]
    #降水率廓线
    precip_rate = f1['SLV/precipRate'][:]
    precip_rate=np.where(precip_rate==-9999.9,np.nan,precip_rate)
    #反射率因子廓线（经过衰减订正的Ze)
    ze = f1['SLV/zFactorCorrected'][:] 
    ze = np.where(ze == -9999.9,np.nan,ze)
    #海拔高度
    height = f1['PRE/height'][:]
    
    lat_mersi = g2['Geolocation/Latitude'][:]
    lon_mersi = g2['Geolocation/Longitude'][:]
    #10.8μm亮温值
    tb_mersi = Tbb_calculation(f2)
    
    # Step 2:处理数据
    lon_pmr_1 = lon_pmr.flatten()
    lat_pmr_1 = lat_pmr.flatten()
    
    tb_mersi_1 = tb_mersi.flatten()
    lon_mersi_1 = lon_mersi.flatten()
    lat_mersi_1 = lat_mersi.flatten()
    #经纬度范围裁剪（减少计算量）
    in_region_mask = (
        (lon_pmr_1 >= lon_mersi_1.min()) & (lon_pmr_1 <= lon_mersi_1.max()) &
        (lat_pmr_1 >= lat_mersi_1.min()) & (lat_pmr_1 <= lat_mersi_1.max())
    )
    lon_crop = lon_pmr_1[in_region_mask]
    lat_crop = lat_pmr_1[in_region_mask]
    
    if lon_crop.size == 0:
        print(f"[跳过] {os.path.basename(pmr_file)} 与 MERSI 无空间重合")
        return None
    
    precip_near_surface_crop = precip_near_surface.flatten()[in_region_mask]
    precip_type_crop = precip_type.flatten()[in_region_mask]
    precip_rate_crop = np.transpose(precip_rate,(2,0,1)).reshape(precip_rate.shape[2], -1)[:, in_region_mask]
    ze_crop = np.transpose(ze,(2,0,1)).reshape(ze.shape[2], -1)[:, in_region_mask]
    height_crop = np.transpose(height,(2,0,1)).reshape(height.shape[2], -1)[:, in_region_mask]
    
    # Step 3:找最近点
    tb_near = data_nearest(lon_crop, lat_crop, 
                           tb_mersi_1, lon_mersi_1, lat_mersi_1)
    
    # Step 3:有效点数
    valid_count = np.sum(~np.isnan(tb_near))
    if valid_count < min_valid_points:
        print(f"空间匹配点数不足（有效点数 {valid_count} < {min_valid_points}），跳过")
        return None

    # Step 4:继续计算其它亮温统计值
    tb_mean, tb_std,tb_list,tb_range = data_weighted_average(lon_crop, lat_crop, 
                                            tb_mersi_1, lon_mersi_1, lat_mersi_1)
    
    #有效数据筛选
    valid_mask = ~(np.isnan(tb_mean)|np.isnan(tb_std)|np.isnan(tb_range))
    tb_mean_valid = tb_mean[valid_mask]   
    tb_std_valid = tb_std[valid_mask]   
    tb_range_valid = tb_range[valid_mask]
    lon_valid = lon_crop[valid_mask]
    lat_valid = lat_crop[valid_mask]
    
    precip_near_surface_valid = precip_near_surface_crop[valid_mask]
    precip_type_valid = precip_type_crop[valid_mask]
    
    precip_rate_valid = precip_rate_crop[:,valid_mask]
    ze_valid = ze_crop[:,valid_mask]
    height_valid = height_crop[:,valid_mask]
    
    print ("匹配结束~")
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
        "height": height_valid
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
#获取PMR与MERSI 文件列表；
#遍历每个PMR文件，通过时间匹配函数找对应的MERSI文件，检查是否已处理；
#如果能找到时间对应的MERSI文件，则执行process_file()完成这对PMR-MERSI文件的空间匹配和计算，调用 save_to_h5()保存结果；

pmr_dir = "PMR_L2/PMR_L2"
mersi_dir = "MERSI_202406"
# mersi_geo_dir = "d:/python/卫星数据/mersi_geo"

output_dir = "merge_data_202406_2.h5"
pmr_files = sorted([
    os.path.normpath(os.path.join(pmr_dir, f))
    for f in os.listdir(pmr_dir) if f.endswith(".HDF")
                    ])
mersi_files = sorted([
    os.path.normpath(os.path.join(mersi_dir, f)) 
    for f in os.listdir(mersi_dir) if f.endswith("0500M_V1.HDF")
                      ])
# mersi_geo_files = sorted([os.path.join(mersi_geo_dir, f) for f in os.listdir(mersi_geo_dir) if f.endswith(".HDF")])


# 逐日处理文件
results = []
for pmr_file in pmr_files:
    
    file_name = os.path.basename(pmr_file)
    
    print(f"Processing file: {os.path.basename(pmr_file)}")
    
    group_name = time_stamp_pmr(pmr_file).strftime("%Y%m%d_%H%M")
    
    with hp.File(output_dir, "a") as f:
            if group_name in f:
                print(f"[跳过] {group_name} 已经处理过")
                continue
            
    best_mersi,best_geo=time_matching(pmr_file,mersi_files)
    print("最优 MERSI 文件：", best_mersi)
    
    if best_mersi is None:
        print("无法匹配到对应的mersi文件")
        continue
    
    result = process_file(pmr_file, best_mersi,best_geo, min_valid_points=10)
    if result is None :
        continue
    
    save_to_h5(output_dir, group_name, result)
    print(f"{pmr_file}保存成功~")
       

    
        
        
