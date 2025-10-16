import os
import numpy as np
import pandas as pd

def generate_timestamps(start_str, end_str, freq='6H'):
    """生成指定时间范围和频率的时间戳。"""
    start = pd.to_datetime(start_str, format='%Y%m%d%H')
    end = pd.to_datetime(end_str, format='%Y%m%d%H')
    return pd.date_range(start, end, freq=freq)

def filter_weak_precipitation(data_a, data_b, data_c, threshold=5.0):
    """
    筛选弱降水样本
    data_c shape: (N, 6, 25, 25)
    返回：筛选后的data_a, data_b, data_c
    """
    # 计算每个样本在6个时次中的最大降水量
    max_precip = np.max(data_c.reshape(-1, 6, 97, 97), axis=(1,2,3))
    # 找出最大降水量超过阈值的样本索引
    keep_indices = np.where(max_precip > threshold)[0]
    
    if len(keep_indices) == 0:  # 如果没有样本保留，返回None
        return None, None, None
        
    # 返回筛选后的数据
    return data_a[keep_indices], data_b[keep_indices], data_c[keep_indices]

def main():
    base_path = r"./"
    folder_names = ["Obs_npy", "Graphcast_npy", "Label_npy"]
    file_names = ["Obs", "Graphcast", "Label"]
    
    # 创建输出目录
    train_data_path = "./Train_data"
    os.makedirs(train_data_path, exist_ok=True)
    ss = [
        os.path.join(train_data_path, "Obs_merge"),
        os.path.join(train_data_path, "GraphCast_merge"),
        os.path.join(train_data_path, "Label_merge")
    ]
    
    # 创建输出子目录
    for folder in ss:
        os.makedirs(folder, exist_ok=True)
    
    print(f"输出路径: {train_data_path}")
    print(f"创建目录: {ss}\n")

    # 生成时间戳列表
    timestamps = generate_timestamps("2019040100", "2019093018")
    # print(f"2019年时间戳数量: {len(timestamps)}")
    timestamps = timestamps.append(generate_timestamps("2020040100", "2020093018"))
    #print(f"2020年时间戳数量: {len(timestamps)}")
    # 如果需要添加更多时间段，可以使用 pd.DatetimeIndex.append() 或 pd.concat()
    timestamps = timestamps.append(generate_timestamps("2021040100", "2021093018"))
    print(f"总时间戳数量: {len(timestamps)}")

    for idx, timestamp in enumerate(timestamps, 1):
        timestamp_str = timestamp.strftime("%Y%m%d%H")
        data_a, data_b, data_c = [], [], []  # 存储每个 i, j 的数据
        print(f"\n[{idx}/{len(timestamps)}] 处理时间戳: {timestamp_str}")

        found_count = 0
        for i in range(36):
            if i % 5 == 0:  # 每5行打印一次进度
                print(f"  处理行 {i}/36...")
            for j in range(76):
                # 构建文件路径 - 注意 Obs 文件没有 "slice_" 前缀
                file_paths = [
                    os.path.join(base_path, folder_names[0], f"{file_names[0]}_{timestamp_str}_{i}_{j}.npy"),  # Obs
                    os.path.join(base_path, folder_names[1], f"{file_names[1]}_{timestamp_str}_slice_{i}_{j}.npy"),  # Graphcast
                    os.path.join(base_path, folder_names[2], f"{file_names[2]}_{timestamp_str}_slice_{i}_{j}.npy")   # Label
                ]

                if all(os.path.exists(path) for path in file_paths):
                    try:
                        data_a.append(np.load(file_paths[0]))
                        data_b.append(np.load(file_paths[1]))
                        data_c.append(np.load(file_paths[2]))
                        found_count += 1
                    except Exception as e:
                        print(f'  文件读取错误 ({i},{j}): {e}')
                        continue
        
        print(f"  找到 {found_count} 个完整样本")

        # 合并数据
        if data_a:  # 确保有数据再合并
            print(f'样本数量: {len(data_a)}')
            print(f'单个样本形状: data_a[0]: {data_a[0].shape}, data_b[0]: {data_b[0].shape}, data_c[0]: {data_c[0].shape}')
            try:
                merged_a = np.stack(data_a, axis=0)
                merged_b = np.stack(data_b, axis=0)
                merged_c = np.stack(data_c, axis=0)
                
                # 自动计算样本数量，不要硬编码
                num_samples = len(data_a)
                # 如果 merged_c 需要 reshape，确保维度正确
                if len(merged_c.shape) == 3:  # 如果是 (N, 6*97*97) 形状
                    merged_c = merged_c.reshape(num_samples, 6, 97, 97)
                elif len(merged_c.shape) == 2:  # 如果是 (N, 6*97*97) 扁平形状
                    merged_c = merged_c.reshape(num_samples, 6, 97, 97)

                print("原始数据形状:", merged_a.shape, merged_b.shape, merged_c.shape)
                
                # 筛选弱降水样本
                filtered_a, filtered_b, filtered_c = filter_weak_precipitation(
                    merged_a, merged_b, merged_c, threshold=-1
                )
                
                if filtered_a is not None:
                    print("筛选后数据形状:", filtered_a.shape, filtered_b.shape, filtered_c.shape)
                    
                    # 保存筛选后的文件
                    np.save(os.path.join(base_path, ss[0], f"merged_Obs_{timestamp_str}.npy"), filtered_a)
                    np.save(os.path.join(base_path, ss[1], f"merged_Graphcast_{timestamp_str}.npy"), filtered_b)
                    np.save(os.path.join(base_path, ss[2], f"merged_Label_{timestamp_str}.npy"), filtered_c)
                else:
                    print(f"时间戳 {timestamp_str} 没有足够强的降水样本，跳过保存")
                    
            except Exception as e:
                print(f"处理时间戳 {timestamp_str} 时发生错误: {str(e)}")
                continue

if __name__ == "__main__":
    main()