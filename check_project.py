#!/usr/bin/env python3
"""
SynQPF-Net 项目配置检查脚本
检查文件路径、模型名称、数据格式等是否正确配置
"""

import os
import sys

def print_section(title):
    """打印分节标题"""
    print("\n" + "="*80)
    print(f" {title}")
    print("="*80)

def check_directory_structure():
    """检查目录结构"""
    print_section("1. 检查目录结构")
    
    required_dirs = {
        "数据目录": [
            "Data/GraphCast",
            "Data/Obs"
        ],
        "预处理脚本": [
            "preprocess"
        ],
        "训练脚本": [
            "train_evaluate"
        ],
        "输出目录": [
            "Train_data/Obs_merge",
            "Train_data/GraphCast_merge", 
            "Train_data/Label_merge"
        ]
    }
    
    issues = []
    
    for category, dirs in required_dirs.items():
        print(f"\n{category}:")
        for dir_path in dirs:
            full_path = os.path.join(os.getcwd(), dir_path)
            exists = os.path.exists(full_path)
            status = "✓" if exists else "✗"
            print(f"  {status} {dir_path}")
            if not exists:
                issues.append(f"缺少目录: {dir_path}")
    
    return issues

def check_preprocessing_scripts():
    """检查预处理脚本"""
    print_section("2. 检查预处理脚本")
    
    scripts = [
        "preprocess/run_preprocessing.py",
        "preprocess/handle_Graphcast_nc.py",
        "preprocess/combined_GraphCast_npy.py",
        "preprocess/handle_precip_obs.py",
        "preprocess/combined_Obs_npy.py",
        "preprocess/combined_label.py",
        "preprocess/precipitation_samples.py"
    ]
    
    issues = []
    
    for script in scripts:
        full_path = os.path.join(os.getcwd(), script)
        exists = os.path.exists(full_path)
        status = "✓" if exists else "✗"
        print(f"  {status} {script}")
        if not exists:
            issues.append(f"缺少脚本: {script}")
    
    return issues

def check_training_scripts():
    """检查训练脚本"""
    print_section("3. 检查训练脚本")
    
    scripts = [
        "train_evaluate/train_SynQPF.py",
        "train_evaluate/evaluate_model.py",
        "train_evaluate/evaluate_prediction.py"
    ]
    
    issues = []
    
    for script in scripts:
        full_path = os.path.join(os.getcwd(), script)
        exists = os.path.exists(full_path)
        status = "✓" if exists else "✗"
        print(f"  {status} {script}")
        if not exists:
            issues.append(f"缺少脚本: {script}")
    
    return issues

def check_path_references():
    """检查脚本中的路径引用"""
    print_section("4. 检查脚本中的路径引用")
    
    issues = []
    
    # 检查 train_SynQPF.py 中的路径
    train_script = "train_evaluate/train_SynQPF.py"
    if os.path.exists(train_script):
        print(f"\n检查 {train_script}:")
        with open(train_script, 'r') as f:
            content = f.read()
            
            # 检查数据路径
            if '../Train_data/Obs_merge' in content:
                print("  ✓ 使用相对路径 ../Train_data/Obs_merge (从 train_evaluate/ 目录运行)")
            
            # 检查GPU设备硬编码
            if 'cuda:3' in content:
                print("  ⚠️  警告: GPU设备硬编码为 'cuda:3'")
                issues.append("train_SynQPF.py: GPU设备硬编码为 'cuda:3'，应该使用 'cuda' 或 'cuda:0'")
            
            # 检查模型保存名称
            if 'best_HybridLoss_model.pth' in content:
                print("  ✓ 模型保存名称: best_HybridLoss_model.pth")
    
    # 检查 run_preprocessing.py 中的路径
    preprocess_script = "preprocess/run_preprocessing.py"
    if os.path.exists(preprocess_script):
        print(f"\n检查 {preprocess_script}:")
        with open(preprocess_script, 'r') as f:
            content = f.read()
            
            if './Data/Graphcast' in content:
                print("  ✓ 使用相对路径 ./Data/Graphcast (从 preprocess/ 目录运行)")
    
    return issues

def check_data_files():
    """检查数据文件"""
    print_section("5. 检查数据文件")
    
    # 检查原始数据
    print("\n原始数据文件:")
    graphcast_dir = "Data/GraphCast"
    obs_dir = "Data/Obs"
    
    if os.path.exists(graphcast_dir):
        nc_files = [f for f in os.listdir(graphcast_dir) if f.endswith('.nc')]
        print(f"  GraphCast .nc 文件: {len(nc_files)} 个")
        if nc_files:
            print(f"    示例: {nc_files[0]}")
    else:
        print(f"  ✗ {graphcast_dir} 不存在")
    
    if os.path.exists(obs_dir):
        nc_files = [f for f in os.listdir(obs_dir) if f.endswith('.nc')]
        print(f"  CLDAS .nc 文件: {len(nc_files)} 个")
        if nc_files:
            print(f"    示例: {nc_files[0]}")
    else:
        print(f"  ✗ {obs_dir} 不存在")
    
    # 检查训练数据
    print("\n训练数据文件:")
    train_dirs = {
        "Obs_merge": "Train_data/Obs_merge",
        "GraphCast_merge": "Train_data/GraphCast_merge",
        "Label_merge": "Train_data/Label_merge"
    }
    
    for name, dir_path in train_dirs.items():
        if os.path.exists(dir_path):
            npy_files = [f for f in os.listdir(dir_path) if f.endswith('.npy')]
            print(f"  {name}: {len(npy_files)} 个 .npy 文件")
            if npy_files:
                # 检查文件命名格式
                expected_prefix = f"merged_{name.split('_')[0]}_"
                if npy_files[0].startswith(expected_prefix):
                    print(f"    ✓ 文件命名格式正确")
                    print(f"    示例: {npy_files[0]}")
                else:
                    print(f"    ⚠️  文件命名格式可能不正确")
                    print(f"    期望: {expected_prefix}YYYYMMDDHH.npy")
                    print(f"    实际: {npy_files[0]}")
        else:
            print(f"  ✗ {dir_path} 不存在")
    
    return []

def check_model_files():
    """检查模型文件"""
    print_section("6. 检查模型文件")
    
    print("  ℹ️  注意: 预训练模型不包含在仓库中")
    print("  ℹ️  用户需要自行训练模型")
    
    # Check if any .pth files exist (should not be in repo)
    pth_files = []
    for root, dirs, files in os.walk('.'):
        # Skip .git directory
        if '.git' in root:
            continue
        for file in files:
            if file.endswith('.pth'):
                pth_files.append(os.path.join(root, file))
    
    if pth_files:
        print(f"\n  ⚠️  警告: 发现 {len(pth_files)} 个 .pth 文件")
        print("  这些文件不应该提交到GitHub:")
        for pth_file in pth_files[:5]:  # Show first 5
            print(f"    - {pth_file}")
        if len(pth_files) > 5:
            print(f"    ... 还有 {len(pth_files) - 5} 个文件")
        return [f"发现 {len(pth_files)} 个模型文件 (.pth) - 应该被 .gitignore 排除"]
    else:
        print("  ✓ 没有发现 .pth 模型文件 (符合预期)")
    
    return []

def check_documentation():
    """检查文档文件"""
    print_section("7. 检查文档文件")
    
    docs = [
        "preprocess/README.md",
        "preprocess/SETUP_GUIDE.md",
        "train_evaluate/EVALUATION_GUIDE.md"
    ]
    
    for doc in docs:
        full_path = os.path.join(os.getcwd(), doc)
        exists = os.path.exists(full_path)
        status = "✓" if exists else "✗"
        print(f"  {status} {doc}")
    
    return []

def check_import_compatibility():
    """检查Python导入兼容性"""
    print_section("8. 检查Python导入兼容性")
    
    imports_to_test = [
        ("numpy", "NumPy"),
        ("pandas", "Pandas"),
        ("netCDF4", "NetCDF4"),
        ("torch", "PyTorch"),
    ]
    
    issues = []
    
    for module_name, display_name in imports_to_test:
        try:
            __import__(module_name)
            print(f"  ✓ {display_name} 已安装")
        except ImportError:
            print(f"  ✗ {display_name} 未安装")
            issues.append(f"缺少Python包: {display_name} ({module_name})")
    
    return issues

def main():
    """主函数"""
    print("="*80)
    print(" SynQPF-Net 项目配置检查")
    print("="*80)
    print(f"\n当前工作目录: {os.getcwd()}")
    
    all_issues = []
    
    # 运行所有检查
    all_issues.extend(check_directory_structure())
    all_issues.extend(check_preprocessing_scripts())
    all_issues.extend(check_training_scripts())
    all_issues.extend(check_path_references())
    all_issues.extend(check_data_files())
    all_issues.extend(check_model_files())
    all_issues.extend(check_documentation())
    all_issues.extend(check_import_compatibility())
    
    # 总结
    print_section("检查总结")
    
    if all_issues:
        print(f"\n发现 {len(all_issues)} 个问题:\n")
        for i, issue in enumerate(all_issues, 1):
            print(f"  {i}. {issue}")
        print("\n建议:")
        print("  1. 修复上述问题后再运行项目")
        print("  2. 参考 preprocess/README.md 和 SETUP_GUIDE.md")
        return 1
    else:
        print("\n✓ 所有检查通过! 项目配置看起来正常。")
        print("\n下一步:")
        print("  1. 运行预处理: cd preprocess && python run_preprocessing.py")
        print("  2. 训练模型: cd train_evaluate && python train_SynQPF.py")
        return 0

if __name__ == "__main__":
    sys.exit(main())

