import os
import numpy as np
from datetime import datetime, timedelta


class RainfallProcessor:
    def __init__(self, input_folder, output_folder):
        self.input_folder = input_folder
        self.output_folder = output_folder
        os.makedirs(output_folder, exist_ok=True)

    def get_time_window_data(self, start_time, files_in_slice, i, j):
        """处理6小时时间窗口的数据"""
        window_files = []
        for hour in range(6):  # 获取连续6小时的文件
            time = start_time + timedelta(hours=hour)
            time_str = time.strftime('%Y%m%d%H')
            matching_files = [f for f in files_in_slice if f[0] == time_str]
            window_files.extend(matching_files)

        if len(window_files) == 0:
            return None

        # 读取并处理该时间窗口的所有数据
        window_data = []
        for _, file_path in window_files:
            try:
                arr = np.load(file_path)
                if isinstance(arr, np.ndarray):
                    data = arr
                else:
                    data = arr.item()  # 处理0维数组

                # 确保数据形状正确
                if isinstance(data, (int, float)):
                    data = np.full((97, 97), data)
                elif data.shape != (97, 97):        #### 切片大小改变
                    print(f"Warning: Unexpected shape {data.shape} in {file_path}")
                    continue

                window_data.append(data)
            except Exception as e:
                print(f"Error loading file {file_path}: {e}")
                continue

        if not window_data:
            return None

        # 将数组堆叠并处理缺测值
        window_array = np.stack(window_data, axis=0)
        window_array = np.nan_to_num(window_array, nan=0.0)  # 将nan替换为0

        # 计算6小时总降水
        total_rainfall = np.sum(window_array, axis=0)
        return total_rainfall

    def process_time_window(self, i, j, window_start, window_end):
        """处理指定时间窗口的数据（从window_start到window_end）"""
        window_data = []
        
        # 构建文件路径并读取数据
        current_time = window_start
        while current_time <= window_end:
            time_str = current_time.strftime('%Y%m%d%H')
            folder_path = os.path.join(self.input_folder, time_str)
            
            if os.path.exists(folder_path):
                # 查找匹配的文件
                pattern = f"*_{i}_{j}.npy"
                matching_files = [f for f in os.listdir(folder_path) if f.endswith(f"_{i}_{j}.npy")]
                
                for filename in matching_files:
                    file_path = os.path.join(folder_path, filename)
                    try:
                        arr = np.load(file_path)
                        if isinstance(arr, np.ndarray):
                            data = arr
                        else:
                            data = arr.item()
                        
                        # 确保数据形状正确
                        if isinstance(data, (int, float)):
                            data = np.full((97, 97), data)
                        elif data.shape != (97, 97):
                            print(f"      Warning: Unexpected shape {data.shape} in {file_path}")
                            continue
                        
                        window_data.append(data)
                    except Exception as e:
                        print(f"      Error loading file {file_path}: {e}")
                        continue
            
            current_time += timedelta(hours=1)
        
        # 如果数据不完整（应该有6个小时的数据），返回None
        if len(window_data) != 6:
            return None
        
        # 将数组堆叠并处理缺测值
        window_array = np.stack(window_data, axis=0)
        window_array = np.nan_to_num(window_array, nan=0.0)
        
        # 计算6小时总降水
        total_rainfall = np.sum(window_array, axis=0)
        return total_rainfall

    def process_all_slices(self):
        # 确保输出文件夹存在
        os.makedirs(self.output_folder, exist_ok=True)
        print(f"输出文件夹: {os.path.abspath(self.output_folder)}")
        print(f"输出文件夹是否存在: {os.path.exists(self.output_folder)}\n")
    
        # 获取所有的.npy文件
        files = []
        for root, dirs, filenames in os.walk(self.input_folder):
            print(f"扫描文件夹: {root}")
            files.extend([os.path.join(root, file) for file in filenames if file.endswith('.npy')])
        
        print(f"找到 {len(files)} 个文件\n")
        
        # 将文件按照切片序号分类
        slices = {}
        for file in files:
            time = os.path.basename(os.path.dirname(file))
            i, j = os.path.basename(file)[0:-4].split('_')[-2:]
            if (i, j) not in slices:
                slices[(i, j)] = []
            slices[(i, j)].append((time, file))
        
        total_slices = len(slices)
        saved_count = 0  # 统计实际保存的文件数
        
        print(f"共有 {total_slices} 个切片\n")
    
        for idx, ((i, j), file_list) in enumerate(slices.items(), 1):
            file_list.sort(key=lambda x: x[0])
            print(f"Processing slice {i}_{j}: {idx}/{total_slices} ({idx/total_slices*100:.2f}%)")
        
            slice_saved = 0  # 当前切片保存的文件数
        
            for t in range(5, len(file_list)):
                current_time = datetime.strptime(file_list[t][0], '%Y%m%d%H')
            
                if current_time.hour % 6 != 0:
                    continue
            
                # 检查前6个时间是否连续
                try:
                    times = [datetime.strptime(file_list[t - 5 + k][0], '%Y%m%d%H') for k in range(6)]
                
                    is_continuous = all(times[k + 1] - times[k] == timedelta(hours=1) for k in range(5))
                
                    if not is_continuous:
                        continue
                
                    print(f"  找到连续时间: {times[0].strftime('%Y%m%d%H')} - {times[-1].strftime('%Y%m%d%H')}")
                
                    # 处理6个时间窗口
                    window_data = []
                    valid_windows = True
                
                    for w in range(6):
                        window_start = current_time + timedelta(hours=w * 6 + 1)
                        window_end = window_start + timedelta(hours=5)
                    
                        print(f"    处理窗口 {w+1}: {window_start.strftime('%Y%m%d%H')}-{window_end.strftime('%Y%m%d%H')}")
                    
                        window_result = self.process_time_window(i, j, window_start, window_end)
                    
                        if window_result is None:
                            print(f"    窗口 {w+1} 数据不完整，跳过")
                            valid_windows = False
                            break
                        window_data.append(window_result)
                
                    if not valid_windows:
                        print(f"  跳过此时间点（窗口数据不完整）")
                        continue
                
                    # 合并所有时间窗口的数据
                    combined_data = np.stack(window_data, axis=0)
                
                    # 保存文件
                    output_filename = f'Label_{current_time.strftime("%Y%m%d%H")}_slice_{i}_{j}.npy'
                    output_path = os.path.join(self.output_folder, output_filename)
                
                    print(f"  准备保存: {output_path}")
                    print(f"  数据形状: {combined_data.shape}")
                
                    np.save(output_path, combined_data)
                
                    # 验证文件是否真的保存了
                    if os.path.exists(output_path):
                        file_size = os.path.getsize(output_path)
                        print(f"  ✓ 文件已保存，大小: {file_size} bytes")
                        slice_saved += 1
                        saved_count += 1
                    else:
                        print(f"  ✗ 文件保存失败！")
                
                except Exception as e:
                    print(f"  错误: {e}")
                    import traceback
                    traceback.print_exc()
                    continue
        
            if slice_saved > 0:
                print(f"  切片 {i}_{j} 共保存 {slice_saved} 个文件\n")
    
        print(f"\n总计保存 {saved_count} 个文件")
        print(f"检查输出文件夹: ls {self.output_folder}")

if __name__ == "__main__":
    input_folder = './Obs_slice/'  # 输入文件夹路径
    output_folder = './Label_npy/'  # 输出文件夹路径

    processor = RainfallProcessor(input_folder, output_folder)
    processor.process_all_slices()