import numpy as np
import time
import os
import datetime
from ftplib import FTP
from netCDF4 import Dataset
import numpy as np

def Graphcast_slice(fn, date_str):
    # 打开NetCDF文件
    nc_file = fn
    dataset = Dataset(nc_file, 'r')

    output_folder = local_path_slice + date_str
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    # 获取变量并翻转纬度相关变量
    start_time = time.time()
    temperature = dataset.variables['temperature'][:6, :, [7, 9, 10], ::-1, :]
    temperature_time = time.time() - start_time
    print(f"Temperature time: {temperature_time} seconds")

    start_time = time.time()
    geopotential = dataset.variables['geopotential'][:6, :, [7, 9, 10], ::-1, :]
    geopotential_time = time.time() - start_time
    print(f"Geopotential time: {geopotential_time} seconds")

    start_time = time.time()
    specific_humidity = dataset.variables['specific_humidity'][:6, :, [7, 9, 10], ::-1, :]
    specific_humidity_time = time.time() - start_time
    print(f"Specific humidity time: {specific_humidity_time} seconds")

    start_time = time.time()
    u_component_of_wind = dataset.variables['u_component_of_wind'][:6, :, [7, 9, 10], ::-1, :]
    u_component_of_wind_time = time.time() - start_time
    print(f"U component of wind time: {u_component_of_wind_time} seconds")

    start_time = time.time()
    v_component_of_wind = dataset.variables['v_component_of_wind'][:6, :, [7, 9, 10], ::-1, :]
    v_component_of_wind_time = time.time() - start_time
    print(f"V component of wind time: {v_component_of_wind_time} seconds")

    # 对于四维数据，只需要前6个时间步长
    start_time = time.time()
    u_10m_component_of_wind = dataset.variables['10m_u_component_of_wind'][:6, :, ::-1, :]
    u_10m_component_of_wind_time = time.time() - start_time
    print(f"10m U component of wind time: {u_10m_component_of_wind_time} seconds")

    start_time = time.time()
    v_10m_component_of_wind = dataset.variables['10m_v_component_of_wind'][:6, :, ::-1, :]
    v_10m_component_of_wind_time = time.time() - start_time
    print(f"10m V component of wind time: {v_10m_component_of_wind_time} seconds")

    start_time = time.time()
    t2m = dataset.variables['2m_temperature'][:6, :, ::-1, :]
    t2m_time = time.time() - start_time
    print(f"2m temperature time: {t2m_time} seconds")

    start_time = time.time()
    tp = dataset.variables['total_precipitation_6hr'][:6, :, ::-1, :]
    tp_time = time.time() - start_time
    print(f"total_precipitation_6hr time: {tp_time} seconds")

    # 翻转纬度和经度数组
    lat = dataset.variables['lat'][::-1]
    print(lat)
    lon = dataset.variables['lon'][:]

    # 确定起始索引
    lat_start, lon_start = 29.5, 100.5
    lat_resolution, lon_resolution = 0.25, 0.25

    i0 = int(-1*(lat_start - lat[0]) / lat_resolution)
    j0 = int((lon_start - lon[0]) / lon_resolution)

    start_time = time.time()

    # 循环切片
    for i in range(i0, i0 + 37, 5):
        print(f"Processing slice at Line {i - i0}...")
        for j in range(j0, j0 + 77, 5):

            i_min, i_max = max(i - 12, 0), min(i + 13, lat.size - 1)
            j_min, j_max = max(j - 12, 0), min(j + 13, lon.size - 1)

            # 执行切片操作，考虑到边界条件
            slice_temperature = temperature[0:6, 0, 2, i_min:i_max, j_min:j_max].filled(np.nan)
            slice_geopotential = geopotential[0:6, 0, 0, i_min:i_max, j_min:j_max].filled(np.nan)
            slice_humidity = specific_humidity[0:6, 0, 1, i_min:i_max, j_min:j_max].filled(np.nan)
            slice_u500 = u_component_of_wind[0:6, 0, 0, i_min:i_max, j_min:j_max].filled(np.nan)
            slice_v500 = v_component_of_wind[0:6, 0, 0, i_min:i_max, j_min:j_max].filled(np.nan)
            slice_u850 = u_component_of_wind[0:6, 0, 2, i_min:i_max, j_min:j_max].filled(np.nan)
            slice_v850 = v_component_of_wind[0:6, 0, 2, i_min:i_max, j_min:j_max].filled(np.nan)

            # 对其他变量执行相同的切片操作
            slice_u10 = u_10m_component_of_wind[0:6, 0, i_min:i_max, j_min:j_max].filled(np.nan)
            slice_v10 = v_10m_component_of_wind[0:6, 0, i_min:i_max, j_min:j_max].filled(np.nan)
            slice_t2m = t2m[0:6, 0, i_min:i_max, j_min:j_max].filled(np.nan)
            slice_tp = tp[0:6, 0, i_min:i_max, j_min:j_max].filled(np.nan)



            # 保存切片为npy文件，使用适当的命名约定
            np.save(f'{output_folder}/slice_temperature_{i-i0}_{j-j0}.npy', slice_temperature)
            np.save(f'{output_folder}/slice_geopotential_{i-i0}_{j-j0}.npy', slice_geopotential)
            np.save(f'{output_folder}/slice_humidity_{i-i0}_{j-j0}.npy', slice_humidity)
            np.save(f'{output_folder}/slice_u500_{i-i0}_{j-j0}.npy', slice_u500)
            np.save(f'{output_folder}/slice_v500_{i-i0}_{j-j0}.npy', slice_v500)
            np.save(f'{output_folder}/slice_u850_{i-i0}_{j-j0}.npy', slice_u850)
            np.save(f'{output_folder}/slice_v850_{i-i0}_{j-j0}.npy', slice_v850)
            np.save(f'{output_folder}/slice_u10_{i-i0}_{j-j0}.npy', slice_u10)
            np.save(f'{output_folder}/slice_v10_{i-i0}_{j-j0}.npy', slice_v10)
            np.save(f'{output_folder}/slice_t2m_{i-i0}_{j-j0}.npy', slice_t2m)
            np.save(f'{output_folder}/slice_tp_{i - i0}_{j - j0}.npy', slice_tp)

    end_time = time.time()
    execution_time = end_time - start_time
    print(f"Total execution time: {execution_time} seconds")

    # 关闭文件
    dataset.close()

    return


# Define the path to the shared network drive
shared_drive_path = './Data/Graphcast'

# Check if the path exists
if os.path.exists(shared_drive_path):
    # List all files and directories in the path
    files_and_dirs = os.listdir(shared_drive_path)

    # Print the names of the files and directories
    for name in files_and_dirs:
        print(name)
else:
    print("The specified path does not exist or is not accessible.")

# 本地保存路径
local_path_slice = './Graphcast_slice/'

# 获取FTP目录下的文件列表
file_list = files_and_dirs
print(file_list)

# 遍历文件列表
for file_name in file_list:
    # 提取文件名中的日期和时间信息
    date_str = file_name.split('_')[-1].split('.')[0]
    print(file_name)
    date = datetime.datetime.strptime(date_str, '%Y%m%d%H')
    print(date)

    # 判断文件是否符合要求
    if (4 <= date.month <= 9) and date.hour % 6 == 0:
        # 下载文件到本地
        local_file_path = os.path.join(shared_drive_path, file_name)

        # 读取文件数据并操作
        try:
            Graphcast_slice(local_file_path, date_str)
            print('success!')
        except:
            print('file error!')

