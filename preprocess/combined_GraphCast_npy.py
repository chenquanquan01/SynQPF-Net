import os
import re
import numpy as np

#### 双输入模型，这个程序用来处理成Graphcast预报数据，然后合并成一个大的npy文件

# 获取所有文件夹
folders = os.listdir('./Graphcast_slice/')

# 正则表达式用于从文件名中提取变量名和切片序号
pattern = re.compile(r'slice_(\w+)_(\d+)_(\d+)\.npy')

# 变量名的顺序
var_order = ['temperature', 'geopotential', 'humidity', 'u500', 'v500', 'u850', 'v850', 'u10', 'v10', 'tp']

for folder in folders:
    print(folder)
    # if folder[0:4] == '2021':
    #     print(folder)
    # else:
    #     continue
    # 获取所有的.npy文件
    files =os.listdir(os.path.join('./Graphcast_slice/', folder))
    # 将文件按照切片序号分类
    slices = {}
    for file in files:
        match = pattern.match(file)
        if match:
            var, i, j = match.groups()
            if var == 't2m':
                continue
            if (i, j) not in slices:
                slices[(i, j)] = []
            slices[(i, j)].append((var, os.path.join('./Graphcast_slice/', folder, file)))

    # 对于每个切片序号，将所有的.npy文件按照变量名的顺序合并成一个大的.npy文件
    for (i, j), files in slices.items():
        # 按照变量名的顺序对文件名进行排序
        files.sort(key=lambda x: var_order.index(x[0]))
        arrays = [np.load(file[1]).reshape(6, 1, 25, 25) for file in files]
        combined = np.concatenate(arrays, axis=1)

        # 增加一个样本维度
        try:
            combined = combined.reshape(1, 6, 10, 25, 25)               #### 最终大小：(1, 6, 10, 25, 25)
            # 确保输出目录存在
            output_dir = './Graphcast_npy'
            os.makedirs(output_dir, exist_ok=True)
            
            np.save(f'./Graphcast_npy/Graphcast_{folder}_slice_{i}_{j}.npy', combined)
        except:
            print(combined.shape)
            print(f'Graphcast_{folder}_slice_{i}_{j}', 'wrong shape')