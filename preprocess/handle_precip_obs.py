import numpy as np
import pandas as pd
import os
import re, glob
from netCDF4 import Dataset
from datetime import datetime, timedelta

def check_nan_statistics(data, location_info):
    """
    检查数据中的NaN值并返回统计信息
    
    Parameters:
    data: numpy array, 输入数据
    location_info: str, 位置信息用于输出
    """
    nan_count = np.isnan(data).sum()
    total_elements = data.size
    nan_percentage = (nan_count / total_elements) * 100
    
    if nan_count > 0:
        print(f"Warning: {location_info}")
        print(f"    - NaN值数量: {nan_count}")
        print(f"    - 总数据点数: {total_elements}")
        print(f"    - NaN值占比: {nan_percentage:.2f}%")
        return True
    return False

def slice_precipitation_data(input_file, output_folder, date_str):
    """
    对降水数据进行切片，使用与Graphcast相同的空间范围和分辨率
    并检查NaN值
    """
    # 创建输出文件夹
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)
    
    # 创建日志文件
    log_file = os.path.join(output_folder, 'nan_check_log.txt')
    
    # 读取NC文件
    print(f"\nProcessing file: {input_file}")
    dataset = Dataset(input_file, 'r')
    
    # 读取数据
    precipitation = dataset.variables['PRCP'] [::-1,:]
    lat = dataset.variables['LAT'] [::-1]
    lon = dataset.variables['LON'][:]
    
    # 检查原始数据中的NaN值
    has_nan = check_nan_statistics(precipitation, "原始数据")
    if has_nan:
        with open(log_file, 'a') as f:
            f.write(f"\n{date_str} - 原始数据存在NaN值\n")
    
    # 确定目标区域的起始位置（与Graphcast相同）
    lat_start, lon_start = 29.5, 100.5
    lat_resolution, lon_resolution = 0.0625, 0.0625
    
    # 计算在原始数据中的索引位置 两个整数

    i0 = int(-1*(lat_start - lat[0]) / lat_resolution)
    j0 = int((lon_start - lon[0]) / lon_resolution)
    
    print(i0)
    print(j0)

    # 记录有问题的切片
    problematic_slices = []             ####简便起见，只采用最终标记为5的整数倍的切片
    
    # 执行切片操作
    for i in range(0, 37, 5):
        print(f"Processing slice at Line {i}...")
        for j in range(0, 77, 5):
            # 计算切片范围（97x97网格）
            idx = i0 +i*4
            jdx = j0 +j*4
            i_min, i_max = max(idx - 48, 0), min(idx + 49, lat.size - 1)
            j_min, j_max = max(jdx - 48, 0), min(jdx + 49, lon.size - 1)
            
            # 执行切片
            print(i_min, i_max, j_min, j_max)
            slice_data = precipitation[i_min:i_max, j_min:j_max]
            
            # 处理可能的缺失值
            if hasattr(slice_data, 'filled'):
                slice_data = slice_data.filled(np.nan)
            
            # 检查切片数据中的NaN值
            slice_info = f"切片 [{i}_{j}] (lat: {lat[i_min]:.2f}-{lat[i_max-1]:.2f}, lon: {lon[j_min]:.2f}-{lon[j_max-1]:.2f})"
            if check_nan_statistics(slice_data, slice_info):
                problematic_slices.append(f"slice_{i}_{j}")
            
            # 保存切片数据
            output_file = f'{output_folder}/slice_precipitation_{i}_{j}.npy'
            np.save(output_file, slice_data)
    
    # 记录问题切片到日志文件
    if problematic_slices:
        with open(log_file, 'a') as f:
            f.write(f"\n{date_str} - 存在NaN值的切片:\n")
            for slice_name in problematic_slices:
                f.write(f"    {slice_name}\n")
    
    dataset.close()
    return len(problematic_slices)

def process_all_files():
    import os
    import re
    
    # 设置输入输出路径
    input_dir = './Data/Obs/'  
    output_base_dir = './Obs_slice/'  
    
    # 文件名模式
    file_pattern = r'.*-(\d{4})(\d{2})(\d{2})(\d{2}).nc'
    
    # 获取所有nc文件
    all_files = []
    for root, dirs, files in os.walk(input_dir):
        for file in files:
            if file.endswith('.nc'):
                match = re.match(file_pattern, file)
                if match:
                    file_path = os.path.join(root, file)
                    all_files.append(file_path)
    
    # 按文件名排序
    all_files.sort()
    
    print(f"找到 {len(all_files)} 个nc文件")
    
    total_problematic = 0
    
    # 处理每个文件
    for file_path in all_files:
        filename = os.path.basename(file_path)
        match = re.match(file_pattern, filename)
        
        if match:
            year, month, day, hour = match.groups()
            date_str = f"{year}-{month}-{day} {hour}:00"
            
            print(f"正在处理: {date_str}")
            
            output_folder = os.path.join(output_base_dir, f"{year}{month}{day}{hour}")
            
            # 处理文件
            num_problems = slice_precipitation_data(file_path, output_folder, date_str)
            total_problematic += num_problems
    
    print(f"\n处理完成！总共发现 {total_problematic} 个存在问题的切片")

if __name__ == "__main__":
    process_all_files()