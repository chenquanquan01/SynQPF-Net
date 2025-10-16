from datetime import datetime, timedelta
import os
import numpy as np

#### 双输入模型，这个程序用来给降水数据排序，然后合并成一个大的npy文件

# 递归获取所有的.npy文件
files = []
base_dir = './Obs_slice/'

for root, dirs, filenames in os.walk(base_dir):
    for filename in filenames:
        if filename.endswith('.npy'):
            file_path = os.path.join(root, filename)
            files.append(file_path)

print(f"找到 {len(files)} 个.npy文件")

# 先查看几个文件路径示例
if files:
    print("\n文件路径示例:")
    for idx in range(min(5, len(files))):
        print(f"  {files[idx]}")
    print()

# 将文件按照时间和切片序号分类
slices = {}
for file in files:
    # 从路径中提取时间（父文件夹名）
    parent_folder = os.path.basename(os.path.dirname(file))
    
    # 从文件名中提取切片坐标
    filename = os.path.basename(file)
    parts = filename.split('_')
    
    try:
        # 格式: slice_precipitation_i_j.npy
        if len(parts) == 4 and parts[0] == 'slice' and parts[1] == 'precipitation':
            time = parent_folder  # 时间来自父文件夹，例如：2020062508
            i = parts[2]
            j = parts[3].replace('.npy', '')
            
            # 验证时间格式
            if len(time) == 10 and time.isdigit():
                if (i, j) not in slices:
                    slices[(i, j)] = []
                slices[(i, j)].append((time, file))
            else:
                print(f"警告: 无效的时间格式 {time}, 文件: {file}")
        else:
            print(f"警告: 无法解析文件名 {filename}")
            
    except Exception as e:
        print(f"错误: 处理文件 {file} 时出错: {e}")
        continue

print(f"\n共找到 {len(slices)} 个不同的切片位置")

# 对于每个切片序号，将前面6个连续时间的.npy文件合并
for (i, j), file_list in slices.items():
    # 按照时间对文件名进行排序
    file_list.sort(key=lambda x: x[0])
    print(f"\n处理切片 ({i}, {j})，共 {len(file_list)} 个文件")
    
    # t 从 5 开始（确保前面有5个文件）
    for t in range(5, len(file_list)):
        # 获取当前文件的时间
        current_time = datetime.strptime(file_list[t][0], '%Y%m%d%H')
        
        # 判断当前时间是否是6的整数倍
        if current_time.hour % 6 != 0:
            continue
        
        # 判断前6个时间是否连续（t-5 到 t）
        try:
            times = [datetime.strptime(file_list[t - 5 + k][0], '%Y%m%d%H') for k in range(6)]
            
            # 检查时间是否连续（每小时一个）
            is_continuous = True
            for k in range(5):
                if times[k + 1] - times[k] != timedelta(hours=1):
                    is_continuous = False
                    break
            
            if not is_continuous:
                continue
            
            # 如果时间连续，合并.npy文件
            arrays = []
            for k in range(6):
                array = np.load(file_list[t - 5 + k][1])
                arrays.append(array)
            
            # 这里添加你的合并和保存逻辑
            merged_array = np.stack(arrays, axis=0)  # 形状: (6, height, width)
            
            # 保存合并后的文件
            output_dir = './Obs_npy/'
            os.makedirs(output_dir, exist_ok=True)
            output_filename = f"Obs_{current_time.strftime('%Y%m%d%H')}_{i}_{j}.npy"
            output_path = os.path.join(output_dir, output_filename)
            
            np.save(output_path, merged_array)
            print(f"  保存: {output_filename}")
            
        except Exception as e:
            print(f"  错误: {e}")
            continue

print("\n处理完成！")