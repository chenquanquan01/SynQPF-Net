import torch
from torch.utils.data import TensorDataset, Dataset, DataLoader
import torch.nn as nn
from torch.utils.data import WeightedRandomSampler
import matplotlib.pyplot as plt
import os, math
import numpy as np
import pandas as pd
import random
import torch.nn.functional as F

def normalize_precipitation_data(data, global_min=None, global_max=None):
    """
    针对降水数据的特殊归一化方法
    """
    # 处理缺测值
    data = torch.nan_to_num(data, nan=0.0)
    
    # 裁剪到[0,10]毫米范围
    clipped = torch.clamp(data, min=0.0, max=10.0)
    
    # 对数变换 log(1+x)，保留零值信息
    log_data = torch.log1p(clipped)
    
    # 归一化
    if global_min is not None and global_max is not None:
        # 使用预计算的全局统计量
        log_min = global_min
        log_max = global_max
    else:
        # 局部统计量
        log_min = log_data.min()
        log_max = log_data.max()
    
    # 避免除零
    if log_max - log_min > 1e-8:
        normalized = (log_data - log_min) / (log_max - log_min)
    else:
        normalized = torch.zeros_like(log_data)
    
    return normalized

class PrecipitationDataset(Dataset):
    def __init__(self, cldas_path, gc_path, label_path, timestamp_str, use_x1, global_stats):
        """
        初始化数据集
        
        参数:
            cldas_path: CLDAS数据路径
            gc_path: GC数据路径
            label_path: 标签数据路径
            timestamp_str: 时间戳字符串
            use_x1: 是否使用X1数据
            global_stats: 全局归一化统计量
        """
        self.cldas_path = cldas_path
        self.gc_path = gc_path
        self.label_path = label_path
        self.timestamp_str = timestamp_str
        self.use_x1 = use_x1
        self.global_stats = global_stats
        
        # 加载数据
        self.load_data()
    
    def load_data(self):
        try:
            # 加载X1数据 (CLDAS)
            if self.use_x1:
                x1_file = os.path.join(self.cldas_path, f"merged_Obs_{self.timestamp_str}.npy")
                self.x1 = np.load(x1_file)
                
                # 打印原始形状以便调试
                # print(f"原始x1形状: {self.x1.shape}")
    
                # 根据实际形状决定是否需要添加维度
                if len(self.x1.shape) == 4:  # 如果是 [B, T, H, W]
                    self.x1 = np.expand_dims(self.x1, axis=2)  # 添加通道维度
                elif len(self.x1.shape) == 5 and self.x1.shape[2] == 1:
                    # 已经是正确形状 [B, T, C, H, W]，不需要额外处理
                    pass
                else:
                    print(f"警告: x1形状异常 {self.x1.shape}")
            
            # 加载X2数据 (GC)
            x2_file = os.path.join(self.gc_path, f"merged_Graphcast_{self.timestamp_str}.npy")
            self.x2 = np.load(x2_file)
            for c in range(self.x2.shape[2]):  # 通道维度(10)
                if c != 9:
                    self.x2[:,:,c,:,:] = self.x2[:,:,c,:,:]
                else:
                    self.x2[:,:,c,:,:] = self.x2[:,:,c,:,:]*1000  # 将降水通道转换为mm/6h 
            
            # 加载标签数据
            y_file = os.path.join(self.label_path, f"merged_Label_{self.timestamp_str}.npy")
            self.y = np.load(y_file)
            self.y = np.expand_dims(self.y, axis=2)
            
            # 转换为torch张量
            if self.use_x1:
                self.x1 = torch.FloatTensor(self.x1)
                # 应用全局归一化
                if self.global_stats:
                    self.x1 = torch.nan_to_num(self.x1, nan=0.0)
                    self.x1 = normalize_precipitation_data(self.x1,self.global_stats['x1_precip_log_min'],
                                                            self.global_stats['x1_precip_log_max'])
            
            self.x2 = torch.FloatTensor(self.x2)
            self.y = torch.FloatTensor(self.y)

            #print(self.x1.shape, self.x2.shape, self.y.shape)
            
            # 应用全局归一化
            if self.global_stats:
                self.x2 = torch.nan_to_num(self.x2, nan=0.0)
    
                # 按通道归一化x2
                for c in range(self.x2.shape[2]-1):  # 通道维度(10)
                    channel_min = self.global_stats['x2_min'][c]
                    channel_max = self.global_stats['x2_max'][c]
                    # 对特定通道进行归一化
                    self.x2[:,:,c,:,:] = (self.x2[:,:,c,:,:] - channel_min) / (channel_max - channel_min + 1e-8)

                # 对最后一个通道(降水)进行特殊归一化
                # 降水通道使用特殊归一化
                self.x2[:,:,-1,:,:] = normalize_precipitation_data(self.x2[:,:,-1,:,:],self.global_stats['x2_precip_log_min'],
                                        self.global_stats['x2_precip_log_max'])

        except Exception as e:
            print(f"Error loading data for timestamp {self.timestamp_str}: {str(e)}")
            raise
    
    def __getitem__(self, idx):
        if self.use_x1:
            x1_item = self.x1[idx]
            x2_item = self.x2[idx]
            y_item = self.y[idx]

            # 缺测值处理
            x1_item = torch.nan_to_num(x1_item, nan=0.0)
            x2_item = torch.nan_to_num(x2_item, nan=0.0)
            y_item = torch.nan_to_num(y_item, nan=0.0)
            
            # 如果没有全局统计量，使用局部归一化
            if not self.global_stats:
                # 对输入特征局部归一化
                log_x1 = np.log1p(x1_item)
                x1_min, x1_max = log_x1.min(), log_x1.max()
                if (x1_max - x1_min) > 1e-8:
                    x1_item = (log_x1 - x1_min) / (x1_max - x1_min)
                
                # 对x2的每个通道单独进行归一化
                for c in range(x2_item.shape[2]):  # 通道维度
                    if c==9:
                        x2_precip = x2_item[:,:,c,:,:]
                        log_x2_precip = np.log1p(x2_precip)
                        x2_min, x2_max = log_x2_precip.min(), log_x2_precip.max()
                        if (x2_max - x2_min) > 1e-8:
                            x2_item = (log_x2_precip - x2_min) / (x2_max - x2_min)                       
                    else:
                        x2_channel = x2_item[:,:,c,:,:]
                        x2_channel_min, x2_channel_max = x2_channel.min(), x2_channel.max()
                        if (x2_channel_max - x2_channel_min) > 1e-8:
                            x2_item[:,:,c,:,:] = (x2_channel - x2_channel_min) / (x2_channel_max - x2_channel_min)    

            # 不对标签进行归一化（序数分类需要原始值）
            return x1_item, x2_item, y_item
        else:
            x2_item = self.x2[idx]
            y_item = self.y[idx]
            
            # 缺测值处理
            x2_item = torch.nan_to_num(x2_item, nan=0.0)
            y_item = torch.nan_to_num(y_item, nan=0.0)
            
            # 如果没有全局统计量，使用局部归一化
            if not self.global_stats:
                # 对x2的每个通道单独进行归一化
                for c in range(x2_item.shape[2]):  # 通道维度
                    if c==9:
                        x2_precip = x2_item[:,:,c,:,:]
                        log_x2_precip = np.log1p(x2_precip)
                        x2_min, x2_max = log_x2_precip.min(), log_x2_precip.max()
                        if (x2_max - x2_min) > 1e-8:
                            x2_item = (log_x2_precip - x2_min) / (x2_max - x2_min)                       
                    else:
                        x2_channel = x2_item[:,:,c,:,:]
                        x2_channel_min, x2_channel_max = x2_channel.min(), x2_channel.max()
                        if (x2_channel_max - x2_channel_min) > 1e-8:
                            x2_item[:,:,c,:,:] = (x2_channel - x2_channel_min) / (x2_channel_max - x2_channel_min)
            
            # 不对标签进行归一化
            return x2_item, y_item
    
    def __len__(self):
        return len(self.y)

def get_balanced_data_loader(cldas_path, gc_path, label_path, timestamp_str, batch_size, use_x1, threshold, min_percentage, global_stats):
    """创建一个平衡的数据加载器，优先选择包含强降水的样本"""
    
    # 创建数据集
    dataset = PrecipitationDataset(cldas_path, gc_path, label_path, timestamp_str, use_x1=use_x1, global_stats=global_stats)
    
    # 计算每个样本的权重
    weights = []
    valid_indices = []
    
    for i in range(len(dataset)):
        # 获取标签
        if use_x1:
            _, _, y = dataset[i]
        else:
            _, y = dataset[i]

        # Output y shape
        #print(f"y shape: {y.shape}")
                
        # Count pixels above different thresholds
        thresholds_to_check = [0.1, 1, 5, 10] 
        pixel_counts = {}
        total_pixels = y.numel()
                
        for vvthreshold in thresholds_to_check:
            count = (y >= vvthreshold).sum().item()
            percentage = (count / total_pixels) * 100
            pixel_counts[vvthreshold] = (count, percentage)
            #print(f"Pixels > {vvthreshold}: {count} ({percentage:.2f}%)")
        
        # 计算大于阈值的像素百分比
        high_precip_percentage = 100.0 * (y >= threshold).sum().item()/total_pixels
        #print(f"强降水像素百分比: {high_precip_percentage:.2f}%")
        
        # 如果百分比超过最小要求，加入有效索引
        if high_precip_percentage >= min_percentage:
            valid_indices.append(i)
            # 设置权重与强降水百分比成正比
            weight_factor = 1.0 + min(1.5, np.log1p(high_precip_percentage))
            weights.append(weight_factor)
        # elif len(weights) < len(dataset) * 0.05:  # 保留一些非强降水样本(最多10%)
        #     valid_indices.append(i)
        #     weights.append(0.2)  # 低权重
    
    #print(f"时间点 {timestamp_str}: 筛选后样本数 {len(valid_indices)}/{len(dataset)} ({len(valid_indices)/len(dataset)*100:.1f}%)")
    
    if len(valid_indices) == 0:
        #print(f"警告: 时间点 {timestamp_str} 没有满足条件的样本")
        # 使用一些默认样本避免空加载器
        valid_indices = list(range(min(10, len(dataset))))
        weights = [1.0] * len(valid_indices)
    
    # 创建子集和加权采样器
    subset = torch.utils.data.Subset(dataset, valid_indices)
    sampler = WeightedRandomSampler(
        weights=weights,
        num_samples=min(len(weights), batch_size * 10),  # 限制样本数量
        replacement=True  # 允许重复采样强降水样本
    )
    
    # 返回使用子集和采样器的数据加载器
    return DataLoader(subset, batch_size=batch_size, sampler=sampler)

def post_process_predictions(class_probs, precip_values, thresholds=[0.1, 1, 5, 10], confidence_threshold=0.5):
    """
    结合分类概率和回归值生成最终预测（优化版：向量化操作）
    
    参数:
        class_probs: [B, num_thresholds, time_steps, H, W]
        precip_values: [B, time_steps, H, W]
        thresholds: 阈值列表
        confidence_threshold: 分类概率阈值
    
    返回:
        final_preds: [B, time_steps, H, W]
    """
    batch_size, num_thresholds, time_steps, height, width = class_probs.shape
    
    # 初始化为回归值
    final_preds = precip_values.clone()  # [B, time_steps, H, W]
    
    # 对每个阈值，找出概率超过 confidence_threshold 的位置
    for i, threshold in enumerate(thresholds):
        # 获取当前阈值的分类概率 [B, time_steps, H, W]
        prob_i = class_probs[:, i, :, :, :]
        
        # 找出概率超过阈值的位置
        mask = prob_i > confidence_threshold  # [B, time_steps, H, W]
        
        # 在这些位置，确保回归值至少达到该阈值
        final_preds = torch.where(
            mask, 
            torch.maximum(final_preds, torch.tensor(threshold, device=final_preds.device)), 
            final_preds
        )
    
    return final_preds

def evaluate_model_on_val(model, cldas_path, gc_path, label_path, val_timestamps, 
                          batch_size=4, use_x1=True, global_stats=None):
    """在验证集上评估模型，并与GraphCast预报进行对比（优化版）"""
    print("开始在验证集上评估模型...")
    model.eval()
    device = next(model.parameters()).device
    thresholds = [0.1, 1.0, 5.0, 10.0]
    
    # 存储所有结果
    all_model_preds_class = []
    all_model_preds_reg = []
    all_targets = []
    all_gc_preds = []

    num_val = 0
    total_timestamps = len(val_timestamps)
    
    with torch.no_grad():
        for timestamp_str in val_timestamps:
            num_val += 1
            # 每处理10%显示一次进度
            if num_val % max(1, total_timestamps // 10) == 0:
                print(f"  进度: {num_val}/{total_timestamps} ({num_val/total_timestamps*100:.1f}%)")
            val_loader = get_balanced_data_loader(cldas_path, gc_path, label_path, timestamp_str,
                        batch_size=batch_size, use_x1=use_x1,
                        threshold=0.1, min_percentage=0, global_stats=global_stats)
            
            if len(val_loader) == 0:
                continue
                
            for batch_data in val_loader:
                if use_x1:
                    x1_batch, x2_batch, y_batch = batch_data
                    x1_batch = x1_batch.to(device)
                    x2_batch = x2_batch.to(device)
                    
                    # 提取GraphCast原始预测
                    gc_pred = x2_batch[:, :, -1].clone()  # 降水通道 [B, 6, 25, 25]
                    gc_pred = reverse_normalize_gc_precip(gc_pred, global_stats)
                    
                    # 上采样GraphCast预测到标签分辨率
                    gc_pred_upsampled = F.interpolate(
                        gc_pred, 
                        size=(97, 97), 
                        mode='bilinear', 
                        align_corners=True
                    )
                    
                    # 模型预测
                    class_probs, precip_values = model(x1_batch, x2_batch)
                else:
                    x2_batch, y_batch = batch_data
                    x2_batch = x2_batch.to(device)
                    
                    # 提取GraphCast原始预测
                    gc_pred = x2_batch[:, :, -1].clone()  # 降水通道 [B, 6, 25, 25]
                    gc_pred = reverse_normalize_gc_precip(gc_pred, global_stats)
                    
                    # 上采样GraphCast预测到标签分辨率
                    gc_pred_upsampled = F.interpolate(
                        gc_pred, 
                        size=(97, 97), 
                        mode='bilinear', 
                        align_corners=True
                    )
                    
                    # 模型预测
                    class_probs, precip_values = model(x2_batch)
                
                # 收集结果
                all_model_preds_class.append(class_probs.cpu())
                all_model_preds_reg.append(precip_values.cpu())
                all_targets.append(y_batch.cpu())
                all_gc_preds.append(gc_pred_upsampled.cpu())  # 使用上采样后的GraphCast预报
    
    # 合并所有批次结果
    all_model_preds_class = torch.cat(all_model_preds_class, dim=0)
    all_model_preds_reg = torch.cat(all_model_preds_reg, dim=0)
    all_targets = torch.cat(all_targets, dim=0)
    all_gc_preds = torch.cat(all_gc_preds, dim=0)
    
    # 后处理模型预测
    final_preds = post_process_predictions(all_model_preds_class, all_model_preds_reg, thresholds)
    
    # 评估模型和GraphCast预测
    model_metrics = calculate_metrics(final_preds, all_targets.squeeze(2), thresholds)
    gc_metrics = calculate_metrics(all_gc_preds, all_targets.squeeze(2), thresholds)
    
    # 打印比较结果
    print_comparison_results(model_metrics, gc_metrics, thresholds)
    
    return model_metrics, gc_metrics

def reverse_normalize_gc_precip(gc_precip_normalized, global_stats):
    """将归一化后的GraphCast降水预测转回原始单位(mm)"""
    # 反归一化(回到log空间)
    log_min = global_stats['x2_precip_log_min']
    log_max = global_stats['x2_precip_log_max']
    log_precip = gc_precip_normalized * (log_max - log_min) + log_min
    
    # 反对数变换
    precip_mm = torch.expm1(log_precip)  # 即 exp(log_precip) - 1
    
    return precip_mm

def calculate_metrics(pred, target, thresholds):
    """计算降水预报评估指标（优化版）"""
    batch_size, time_steps = pred.size(0), pred.size(1)
    metrics = {t: {} for t in range(time_steps)}
    
    for t in range(time_steps):
        # 连续评分 - RMSE和MAE（向量化计算）
        mae = torch.abs(pred[:, t] - target[:, t]).mean().item()
        rmse = torch.sqrt(((pred[:, t] - target[:, t]) ** 2).mean()).item()
        
        metrics[t]['mae'] = mae
        metrics[t]['rmse'] = rmse
        
        # 分类评分 - 针对不同阈值（向量化计算）
        for threshold in thresholds:
            pred_mask = (pred[:, t] >= threshold).float()
            target_mask = (target[:, t] >= threshold).float()
            
            tp = (pred_mask * target_mask).sum().item()
            fp = (pred_mask * (1 - target_mask)).sum().item()
            fn = ((1 - pred_mask) * target_mask).sum().item()
            tn = ((1 - pred_mask) * (1 - target_mask)).sum().item()
            
            # 威胁评分(TS/CSI)
            ts = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 0
            
            # 公平技巧评分(ETS)
            total = tp + fp + fn + tn
            random_hits = (tp + fp) * (tp + fn) / total if total > 0 else 0
            ets = (tp - random_hits) / (tp + fp + fn - random_hits) if (tp + fp + fn - random_hits) > 0 else 0
            
            # 偏差评分(BIAS)
            bias = (tp + fp) / (tp + fn) if (tp + fn) > 0 else 0
            
            # POD (Probability of Detection) = TP / (TP + FN) = Recall
            pod = tp / (tp + fn) if (tp + fn) > 0 else 0
            
            # HSS (Heidke Skill Score)
            # HSS = 2*(TP*TN - FP*FN) / ((TP+FN)*(FN+TN) + (TP+FP)*(FP+TN))
            numerator = 2 * (tp * tn - fp * fn)
            denominator = (tp + fn) * (fn + tn) + (tp + fp) * (fp + tn)
            hss = numerator / denominator if denominator > 0 else 0
            
            # FAR (False Alarm Rate)
            far = fp / (tp + fp) if (tp + fp) > 0 else 0
            
            metrics[t][f'threshold_{threshold}'] = {
                'ts': ts,
                'csi': ts,  # CSI = TS
                'ets': ets,
                'bias': bias,
                'pod': pod,
                'hss': hss,
                'far': far,
                'precision': tp / (tp + fp) if (tp + fp) > 0 else 0,
                'recall': tp / (tp + fn) if (tp + fn) > 0 else 0
            }
    
    return metrics

def print_comparison_results(model_metrics, gc_metrics, thresholds):
    """打印模型与GraphCast预报效果对比（增强版，包含POD和HSS）"""
    print("\n===== 模型与GraphCast预报对比 =====")
    
    # 汇总表格
    print(f"\n{'Time':<8} {'Metric':<12} {'Model':<10} {'GraphCast':<10} {'Improve':<10}")
    print("-" * 60)
    
    for t in range(6):  # 6个时间步
        time_label = f"+{(t+1)*6}h"
        
        # 连续指标对比
        model_rmse = model_metrics[t]['rmse']
        gc_rmse = gc_metrics[t]['rmse']
        rmse_improve = (gc_rmse - model_rmse) / gc_rmse * 100 if gc_rmse > 0 else 0
        
        model_mae = model_metrics[t]['mae']
        gc_mae = gc_metrics[t]['mae']
        mae_improve = (gc_mae - model_mae) / gc_mae * 100 if gc_mae > 0 else 0
        
        print(f"{time_label:<8} {'RMSE':<12} {model_rmse:<10.4f} {gc_rmse:<10.4f} {rmse_improve:<10.2f}%")
        print(f"{time_label:<8} {'MAE':<12} {model_mae:<10.4f} {gc_mae:<10.4f} {mae_improve:<10.2f}%")
        
        # 关键阈值的详细指标对比
        for threshold in [1.0, 5.0, 10.0]:  # 只显示关键阈值
            model_ts = model_metrics[t][f'threshold_{threshold}']['ts']
            gc_ts = gc_metrics[t][f'threshold_{threshold}']['ts']
            ts_improve = (model_ts - gc_ts) * 100
            
            model_pod = model_metrics[t][f'threshold_{threshold}']['pod']
            gc_pod = gc_metrics[t][f'threshold_{threshold}']['pod']
            pod_improve = (model_pod - gc_pod) * 100
            
            model_hss = model_metrics[t][f'threshold_{threshold}']['hss']
            gc_hss = gc_metrics[t][f'threshold_{threshold}']['hss']
            hss_improve = (model_hss - gc_hss) * 100
            
            print(f"{time_label:<8} {'TS@'+str(threshold)+'mm':<12} {model_ts:<10.4f} {gc_ts:<10.4f} {ts_improve:<10.2f}%")
            print(f"{time_label:<8} {'POD@'+str(threshold)+'mm':<12} {model_pod:<10.4f} {gc_pod:<10.4f} {pod_improve:<10.2f}%")
            print(f"{time_label:<8} {'HSS@'+str(threshold)+'mm':<12} {model_hss:<10.4f} {gc_hss:<10.4f} {hss_improve:<10.2f}%")
    
    print(f"\n评估完成！")

def visualize_comparison(model_preds, targets, gc_preds, num_samples=3):
    """可视化模型与GraphCast预报对比"""
    for i in range(min(num_samples, model_preds.shape[0])):
        plt.figure(figsize=(18, 12))
        
        # 选择几个典型时间步
        time_steps = [0, 2, 5]  # 6h, 18h, 36h
        
        for col, t in enumerate(time_steps):
            # 真实降水
            plt.subplot(3, len(time_steps), col+1)
            im = plt.imshow(targets[i, t].squeeze(), cmap='Blues', vmin=0, vmax=10)
            plt.colorbar(im, fraction=0.046, pad=0.04)
            plt.title(f'真实降水 +{(t+1)*6}h')
            
            # 模型预报
            plt.subplot(3, len(time_steps), len(time_steps)+col+1)
            im = plt.imshow(model_preds[i, t].squeeze(), cmap='Blues', vmin=0, vmax=10)
            plt.colorbar(im, fraction=0.046, pad=0.04)
            plt.title(f'模型预报 +{(t+1)*6}h')
            
            # GraphCast预报
            plt.subplot(3, len(time_steps), 2*len(time_steps)+col+1)
            im = plt.imshow(gc_preds[i, t].squeeze(), cmap='Blues', vmin=0, vmax=10)
            plt.colorbar(im, fraction=0.046, pad=0.04)
            plt.title(f'GraphCast预报 +{(t+1)*6}h')
        
        plt.tight_layout()
        plt.savefig(f'sample_{i+1}_comparison.png', dpi=300)
        plt.show()