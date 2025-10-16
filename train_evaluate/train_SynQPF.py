import torch
from torch.utils.data import TensorDataset, Dataset, DataLoader
import torch.nn as nn
from torch.utils.data import WeightedRandomSampler
import matplotlib.pyplot as plt
import os, math, time
import numpy as np
import pandas as pd
import random
import torch.nn.functional as F
import json
from evaluate_prediction import evaluate_model_on_val, post_process_predictions

class ConvLSTMCell(nn.Module):
    def __init__(self, input_channels, hidden_channels, kernel_size=3, padding=1):
        super(ConvLSTMCell, self).__init__()
        self.input_channels = input_channels
        self.hidden_channels = hidden_channels
        self.kernel_size = kernel_size
        self.padding = padding
        
        # ConvLSTM gate convolution layer
        self.gates = nn.Conv2d(
            in_channels=input_channels + hidden_channels,
            out_channels=4 * hidden_channels,
            kernel_size=kernel_size,
            padding=padding
        )
    
    def forward(self, x, h_prev, c_prev):
        # Combine input and previous hidden state
        combined = torch.cat([x, h_prev], dim=1)
        
        # Compute all gate values
        gates = self.gates(combined)
        
        # Split gates
        i, f, g, o = gates.chunk(4, dim=1)
        
        # Apply activation functions
        i = torch.sigmoid(i)
        f = torch.sigmoid(f)
        g = torch.tanh(g)
        o = torch.sigmoid(o)
        
        # Update cell state and hidden state
        c_next = f * c_prev + i * g
        h_next = o * torch.tanh(c_next)
        
        return h_next, c_next

class ConvLSTM(nn.Module):
    def __init__(self, input_channels, hidden_channels, kernel_size=3, num_layers=1, batch_first=True):
        super(ConvLSTM, self).__init__()
        self.input_channels = input_channels
        self.hidden_channels = hidden_channels
        self.kernel_size = kernel_size
        self.num_layers = num_layers
        self.batch_first = batch_first
        
        # Create multi-layer ConvLSTM
        self.cell_list = nn.ModuleList()
        for i in range(num_layers):
            cur_input_channels = input_channels if i == 0 else hidden_channels
            self.cell_list.append(ConvLSTMCell(cur_input_channels, hidden_channels, kernel_size))
    
    def forward(self, x, hidden_state=None):
        # Input shape: [batch, seq_len, channels, height, width] if batch_first
        batch_size, seq_len, _, height, width = x.size()
        
        # Initialize hidden state
        if hidden_state is None:
            h, c = self._init_hidden(batch_size, height, width)
        else:
            h, c = hidden_state
        
        # Temporal traversal
        output_sequence = []
        for t in range(seq_len):
            x_t = x[:, t]
            
            # Layer traversal
            for i in range(self.num_layers):
                if i == 0:
                    h[i], c[i] = self.cell_list[i](x_t, h[i], c[i])
                else:
                    h[i], c[i] = self.cell_list[i](h[i-1], h[i], c[i])
                
            output_sequence.append(h[-1].unsqueeze(1))
        
        # Stack output sequence
        layer_output = torch.cat(output_sequence, dim=1)
        return layer_output, (h, c)
    
    def _init_hidden(self, batch_size, height, width):
        h = []
        c = []
        for i in range(self.num_layers):
            h.append(torch.zeros(batch_size, self.hidden_channels, height, width).to(next(self.parameters()).device))
            c.append(torch.zeros(batch_size, self.hidden_channels, height, width).to(next(self.parameters()).device))
        return h, c

class MultiHeadAttention(nn.Module):
    def __init__(self, input_dim, num_heads):
      super().__init__()
      assert input_dim % num_heads == 0, "Input dimension must be divisible by the number of heads"

      self.input_dim = input_dim
      self.num_heads = num_heads
      self.head_dim = input_dim // num_heads

      self.W_q = nn.Linear(input_dim, input_dim)
      self.W_k = nn.Linear(input_dim, input_dim)
      self.W_v = nn.Linear(input_dim, input_dim)
      self.W_o = nn.Linear(input_dim, input_dim)

    def scaled_dot_product_attention(self, Q, K, V, mask=None):
        attn_scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.head_dim)
        if mask is not None:
            attn_scores = attn_scores.masked_fill(mask == 0, -1e9)
        attn_probs = torch.softmax(attn_scores, dim=-1)
        output = torch.matmul(attn_probs, V)
        return output, attn_probs

    def split_heads(self, x):
        batch_size, seq_length, input_dim = x.size()
        return x.view(batch_size, seq_length, self.num_heads, self.head_dim).transpose(1, 2)

    def combine_heads(self, x):
        batch_size, _, seq_length, head_dim = x.size()
        return x.transpose(1, 2).contiguous().view(batch_size, seq_length, self.input_dim)

    def forward(self, Q, K, V, mask=None):
        # Q, K, V 形状: (batch_size, seq_length, input_dim)

        Q = self.split_heads(self.W_q(Q))  # (batch_size, num_heads, seq_length, head_dim)
        K = self.split_heads(self.W_k(K))
        V = self.split_heads(self.W_v(V))

        attn_output, attn_probs = self.scaled_dot_product_attention(Q, K, V, mask)
        output = self.W_o(self.combine_heads(attn_output))  # (batch_size, seq_length, input_dim)
        return output, attn_probs

class MultiHeadSpatialAttention(nn.Module):
    def __init__(self, in_channels, num_heads=4):
        super(MultiHeadSpatialAttention, self).__init__()
        self.num_heads = num_heads
        self.head_dim = in_channels // num_heads
        assert in_channels % num_heads == 0, "in_channels must be divisible by num_heads"
        
        # Q, K, V projection layers
        self.q_proj = nn.Conv2d(in_channels, in_channels, kernel_size=1)
        self.k_proj = nn.Conv2d(in_channels, in_channels, kernel_size=1)
        self.v_proj = nn.Conv2d(in_channels, in_channels, kernel_size=1)
        
        self.out_proj = nn.Conv2d(in_channels, in_channels, kernel_size=1)
    
    def forward(self, x):
        batch, channels, height, width = x.shape
        
        # Project to Q, K, V
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)
        
        # Reshape for multi-head attention
        q = q.view(batch, self.num_heads, self.head_dim, height*width)
        k = k.view(batch, self.num_heads, self.head_dim, height*width)
        v = v.view(batch, self.num_heads, self.head_dim, height*width)
        
        # Transpose Q, K for dot product
        q = q.permute(0, 1, 3, 2)
        k = k.permute(0, 1, 2, 3)
        v = v.permute(0, 1, 3, 2)
        
        # Compute attention scores
        scores = torch.matmul(q, k) / (self.head_dim ** 0.5)
        attention_weights = F.softmax(scores, dim=-1)
        
        # Apply attention
        context = torch.matmul(attention_weights, v)
        
        # Reshape to original shape
        context = context.permute(0, 1, 3, 2).contiguous()
        context = context.view(batch, channels, height, width)
        
        # Final projection
        output = self.out_proj(context)
        
        return output

class AttentionGate(nn.Module):
    def __init__(self, F_g, F_l, F_int, num_heads=4):
        super(AttentionGate, self).__init__()
        self.W_g = nn.Conv2d(F_g, F_int, kernel_size=1, stride=1, padding=0, bias=True)
        self.W_x = nn.Conv2d(F_l, F_int, kernel_size=1, stride=1, padding=0, bias=True)
        self.relu = nn.ReLU(inplace=True)
        
        # Multi-head spatial attention
        self.attention = MultiHeadSpatialAttention(F_int, num_heads)
        self.gate = nn.Conv2d(F_int, 1, kernel_size=1, bias=True)
        self.sigmoid = nn.Sigmoid()

    def forward(self, g, x):
        # Adjust g to match x dimensions
        if g.shape[2:] != x.shape[2:]:
            g = F.interpolate(g, size=x.shape[2:], mode='bilinear', align_corners=True)

        g1 = self.W_g(g)
        x1 = self.W_x(x)

        psi = self.relu(g1 + x1)
        
        # Apply multi-head attention
        psi = self.attention(psi)
        
        # Generate attention gate
        psi = self.gate(psi)
        psi = self.sigmoid(psi)
        
        return x * psi
    
class ResBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.main_path = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels)
        )
        self.shortcut = nn.Conv2d(in_channels, out_channels, kernel_size=1) if in_channels != out_channels else nn.Identity()
        self.relu = nn.ReLU(inplace=True)
        
    def forward(self, x):
        return self.relu(self.main_path(x) + self.shortcut(x))

class GraphCast_Attn_DNN(nn.Module):
    def __init__(self, input_channels=128, num_thresholds=3, num_heads=4, target_height=97, target_width=97):
        super(GraphCast_Attn_DNN, self).__init__()
        self.num_thresholds = num_thresholds
        self.target_height = target_height
        self.target_width = target_width

        # Encoder (downsampling)
        self.enc1 = ResBlock(input_channels, 64)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.enc2 = ResBlock(64, 64)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.enc3 = ResBlock(64, 128)
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.enc4 = ResBlock(128, 128)
        self.pool4 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.enc5 = ResBlock(128, 256)

        # Decoder (upsampling)
        self.upconv4 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.dec4 = ResBlock(256, 128)

        self.upconv3 = nn.ConvTranspose2d(128, 128, kernel_size=2, stride=2)
        self.dec3 = ResBlock(256, 128)

        self.upconv2 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.dec2 = ResBlock(128, 64)

        self.upconv1 = nn.ConvTranspose2d(64, 64, kernel_size=3, stride=2, output_padding=1)
        self.dec1 = ResBlock(128, 64)

        # Dual output heads
        self.time_classifier = nn.Conv2d(64, 6 * num_thresholds, kernel_size=1)
        self.time_regressor = nn.Conv2d(64, 6, kernel_size=1)

    def forward(self, x):
        # Encoder
        enc1 = self.enc1(x)
        enc2 = self.enc2(self.pool1(enc1))
        enc3 = self.enc3(self.pool2(enc2))
        enc4 = self.enc4(self.pool3(enc3))
        enc5 = self.enc5(self.pool4(enc4))

        # Decoder with skip connections
        dec4 = self.upconv4(enc5)
        dec4 = F.interpolate(dec4, size=enc4.shape[2:], mode='bilinear', align_corners=True)
        dec4 = torch.cat([enc4, dec4], dim=1)
        dec4 = self.dec4(dec4)

        dec3 = self.upconv3(dec4)
        dec3 = F.interpolate(dec3, size=enc3.shape[2:], mode='bilinear', align_corners=True)
        dec3 = torch.cat([enc3, dec3], dim=1)
        dec3 = self.dec3(dec3)

        dec2 = self.upconv2(dec3)
        dec2 = F.interpolate(dec2, size=enc2.shape[2:], mode='bilinear', align_corners=True)
        dec2 = torch.cat([enc2, dec2], dim=1)
        dec2 = self.dec2(dec2)
        
        dec1 = self.upconv1(dec2)
        dec1 = F.interpolate(dec1, size=(self.target_height, self.target_width), mode='bilinear', align_corners=True)
        dec1 = torch.cat([enc1, dec1], dim=1)
        dec1 = self.dec1(dec1)

        features = dec1
        
        # Dual outputs: classification and regression
        logits = self.time_classifier(features)
        logits = logits.view(-1, self.num_thresholds, 6, self.target_height, self.target_width)
        class_probs = torch.sigmoid(logits)
        
        precip_values = self.time_regressor(features)
        precip_values = F.relu(precip_values)
        precip_values = precip_values.view(-1, 6, self.target_height, self.target_width)
        
        return class_probs, precip_values

class HybridPrecipitationLoss(nn.Module):
    def __init__(self, thresholds=[1.0, 5.0, 10.0], class_weight=0.6, reg_weight=0.4):
        super(HybridPrecipitationLoss, self).__init__()
        self.thresholds = thresholds
        self.dice_loss = OrdinalBinaryDiceLoss(thresholds=thresholds)
        self.class_weight = class_weight
        self.reg_weight = reg_weight
        self.smooth = 1e-5
        
        # Time weights (higher for shorter lead times)
        self.time_weights = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5]

    def forward(self, pred_tuple, target):
        """
        Hybrid loss combining classification and regression.
        
        Args:
            pred_tuple: (class_probs, precip_values)
                class_probs: [B, num_thresholds, 6, H, W]
                precip_values: [B, 6, H, W]
            target: [B, 6, 1, H, W]
        """
        class_probs, precip_values = pred_tuple
        
        # Classification loss (Dice Loss)
        classification_loss = self.dice_loss(class_probs, target)
        
        # Regression loss (log-space MSE)
        target_adjusted = target.squeeze(2)
        
        log_pred = torch.log1p(precip_values + self.smooth)
        log_target = torch.log1p(target_adjusted + self.smooth)
        
        mse_loss = 0.0
        
        for t in range(6):
            weights = 1.0 + torch.log1p(target_adjusted[:, t]) / 2.0
            
            squared_error = (log_pred[:, t] - log_target[:, t]) ** 2
            weighted_error = weights * squared_error
            time_mse = weighted_error.mean() * self.time_weights[t]
            
            mse_loss += time_mse
        
        mse_loss /= sum(self.time_weights)
        
        total_loss = self.class_weight * classification_loss + self.reg_weight * mse_loss
        
        return total_loss, classification_loss, mse_loss
    
def normalize_precipitation_data(data, global_min=None, global_max=None):
    """
    Normalize precipitation data using log transformation.
    """
    data = torch.nan_to_num(data, nan=0.0)
    
    clipped = torch.clamp(data, min=0.0, max=10.0)
    
    log_data = torch.log1p(clipped)
    
    if global_min is not None and global_max is not None:
        log_min = global_min
        log_max = global_max
    else:
        log_min = log_data.min()
        log_max = log_data.max()
    
    if log_max - log_min > 1e-8:
        normalized = (log_data - log_min) / (log_max - log_min)
    else:
        normalized = torch.zeros_like(log_data)
    
    return normalized
    
def compute_global_stats(cldas_path, gc_path, timestamps, use_x1=True):
    """
    Compute global statistics across all timestamps for normalization.
    """
    print("Computing global data statistics...")
    
    x2_channels = 10
    x2_global_min = [float('inf')] * (x2_channels-1)
    x2_global_max = [float('-inf')] * (x2_channels-1)

    x1_precip_log_min, x1_precip_log_max = float('inf'), float('-inf')
    x2_precip_log_min, x2_precip_log_max = float('inf'), float('-inf')
    
    valid_count = 0
    for timestamp in timestamps:
        try:
            x2_file = os.path.join(gc_path, f"merged_Graphcast_{timestamp}.npy")
            if os.path.exists(x2_file):
                x2 = np.load(x2_file)
                
                for c in range(x2_channels-1):
                    x2_channel = x2[:, :, c, :, :]
                    x2_global_min[c] = min(x2_global_min[c], np.nanmin(x2_channel))
                    x2_global_max[c] = max(x2_global_max[c], np.nanmax(x2_channel))

                x2_precip = x2[:, :, -1, :, :]
                x2_precip = x2_precip * 1000.0
                clipped = np.clip(x2_precip, 0, 10.0)
                log_x2_precip = np.log1p(clipped)
                x2_precip_log_min = min(x2_precip_log_min, np.nanmin(log_x2_precip))
                x2_precip_log_max = max(x2_precip_log_max, np.nanmax(log_x2_precip))
            
            if use_x1:
                x1_file = os.path.join(cldas_path, f"merged_Obs_{timestamp}.npy")
                if os.path.exists(x1_file):
                    x1 = np.load(x1_file)
                    clipped = np.clip(x1, 0, 10.0)
                    log_x1 = np.log1p(clipped)
                    x1_precip_log_min = min(x1_precip_log_min, np.nanmin(log_x1))
                    x1_precip_log_max = max(x1_precip_log_max, np.nanmax(log_x1))
        
            valid_count += 1
            if valid_count % 10 == 0:
                print(f"Processed {valid_count}/{len(timestamps)} timestamps")
                
        except Exception as e:
            print(f"Error processing timestamp {timestamp}: {str(e)}")
    
    stats = {
        'x1_precip_log_min': x1_precip_log_min if use_x1 else None,
        'x1_precip_log_max': x1_precip_log_max if use_x1 else None,
        'x2_precip_log_min': x2_precip_log_min, 
        'x2_precip_log_max': x2_precip_log_max,
        'x2_min': x2_global_min,
        'x2_max': x2_global_max
    }
    
    print(f"Global statistics computation complete:")
    print(f"X1 range: [{stats['x1_precip_log_min']:.4f}, {stats['x1_precip_log_max']:.4f}]")
    print(f"X2 precip range: [{stats['x2_precip_log_min']:.4f}, {stats['x2_precip_log_max']:.4f}]")
    for c in range(x2_channels-1):
        print(f"X2 channel {c} range: [{stats['x2_min'][c]:.4f}, {stats['x2_max'][c]:.4f}]")
    return stats

class ImprovedFlexibleModel(nn.Module):
    def __init__(self, graphcast_model):
        super(ImprovedFlexibleModel, self).__init__()
        self.graphcast_model = graphcast_model
        
        # X1 branch (high-resolution) - ConvLSTM
        self.x1_encoder = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )
        
        self.x1_convlstm = ConvLSTM(
            input_channels=64,
            hidden_channels=64,
            kernel_size=3,
            num_layers=2,
            batch_first=True
        )
        
        # X2 branch (low-resolution) - ConvLSTM
        self.x2_encoder = nn.Sequential(
            nn.Conv2d(10, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )
        
        self.x2_convlstm = ConvLSTM(
            input_channels=64,
            hidden_channels=64,
            kernel_size=3,
            num_layers=2,
            batch_first=True
        )
        
        # X2 upsampler to 97x97
        self.x2_upsampler = nn.Sequential(
            nn.ConvTranspose2d(64, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=4, padding=0)
        )
        
        # Feature fusion layer
        self.fusion_processor = nn.Sequential(
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x1=None, x2=None):
        batch_size = x2.size(0) if x2 is not None else x1.size(0)
        
        # 处理x2（低分辨率GC数据）
        if x2 is not None:
            # 重塑x2以适应ConvLSTM处理
            # 原始: [batch, 6, 10, 25, 25] -> 重塑: [batch, 6, 10*25*25]
            seq_len, channels = x2.size(1), x2.size(2)
            x2_reshaped = x2.view(batch_size, seq_len, channels, 25, 25)
            
            # 时序处理每个时间步
            x2_features_seq = []
            for t in range(seq_len):
                # 处理每个时间步
                features = self.x2_encoder(x2_reshaped[:, t].view(batch_size, -1, 25, 25))
                x2_features_seq.append(features.unsqueeze(1))
            
            # 拼接时间步特征
            x2_features_seq = torch.cat(x2_features_seq, dim=1)  # [batch, seq_len, 64, 25, 25]
            
            # 通过ConvLSTM处理序列
            x2_lstm_out, _ = self.x2_convlstm(x2_features_seq)
            
            # 获取最后一个时间步并上采样
            x2_features = x2_lstm_out[:, -1]  # [batch, 64, 25, 25]
            x2_upsampled = self.x2_upsampler(x2_features)  # [batch, 64, 97, 97]
        
        # 处理x1（高分辨率FY数据）
        if x1 is not None:
            # 重塑x1以适应ConvLSTM处理
            # 原始: [batch, 6, 1, 97, 97] -> 重塑: [batch, 6, 1, 97, 97]
            seq_len = x1.size(1)
            x1_features_seq = []
            
            for t in range(seq_len):
                # 处理每个时间步
                features = self.x1_encoder(x1[:, t].view(batch_size, -1, 97, 97))
                x1_features_seq.append(features.unsqueeze(1))
            
            # 拼接时间步特征
            x1_features_seq = torch.cat(x1_features_seq, dim=1)  # [batch, seq_len, 64, 97, 97]
            
            # 通过ConvLSTM处理序列
            x1_lstm_out, _ = self.x1_convlstm(x1_features_seq)
            
            # 获取最后一个时间步
            x1_features = x1_lstm_out[:, -1]  # [batch, 64, 97, 97]
        
        # 特征融合
        if x1 is not None and x2 is not None:
            combined_features = torch.cat([x1_features, x2_upsampled], dim=1)  # [batch, 128, 97, 97]
        elif x1 is not None:
            # 如果只有x1，复制x1特征以保持通道维度
            combined_features = torch.cat([x1_features, x1_features], dim=1)
        else:
            # 如果只有x2，复制x2特征以保持通道维度
            combined_features = torch.cat([x2_upsampled, x2_upsampled], dim=1)
        
        # 特征融合处理
        combined_features = self.fusion_processor(combined_features)  # [batch, 128, 97, 97]
        
        # 将融合后的特征传递给GraphCast_Attn_DNN
        output = self.graphcast_model(combined_features)
        
        return output

class OrdinalBinaryDiceLoss(nn.Module):
    def __init__(self, thresholds=[1.0, 5.0, 10.0], smooth=1e-5):
        """
        Ordinal binary Dice loss with time weighting.

        Args:
            thresholds: Precipitation thresholds (mm/6h)
            smooth: Smoothing term to prevent division by zero
        """
        super(OrdinalBinaryDiceLoss, self).__init__()
        self.thresholds = thresholds
        self.smooth = smooth
        self.num_thresholds = len(thresholds)

        # Threshold weights (higher weight for heavy precipitation)
        self.threshold_weights = [1.0] * len(thresholds)

        # Time weights (higher for shorter lead times)
        self.time_weights = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5]

    def forward(self, pred, target):
        """
        Compute ordinal binary Dice loss with time weighting.

        Args:
            pred: [batch_size, num_thresholds, time_steps, height, width]
            target: [batch_size, time_steps, 1, height, width]
        """
        if target.dim() == 5 and target.size(2) == 1:
            target = target.squeeze(2)

        batch_size, num_thresholds, time_steps, height, width = pred.shape
        total_dice_loss = 0.0

        for t in range(time_steps):
            time_dice_loss = 0.0

            for i, threshold in enumerate(self.thresholds):
                pred_t_i = pred[:, i, t]
                target_t = target[:, t]
                target_t_i = (target_t >= threshold).float()

                intersection = torch.sum(pred_t_i * target_t_i, dim=[1, 2])
                union = torch.sum(pred_t_i, dim=[1, 2]) + torch.sum(target_t_i, dim=[1, 2])

                dice = (2.0 * intersection + self.smooth) / (union + self.smooth)
                threshold_loss = 1.0 - dice.mean()

                time_dice_loss += threshold_loss * self.threshold_weights[i]

            total_dice_loss += time_dice_loss * self.time_weights[t]

        weight_sum = sum(self.threshold_weights) * sum(self.time_weights)
        avg_dice_loss = total_dice_loss / weight_sum

        return avg_dice_loss
    
class MultiClassDiceLoss(nn.Module):
    def __init__(self, num_classes=7, smooth=1.0):
        super(MultiClassDiceLoss, self).__init__()
        self.num_classes = num_classes
        self.smooth = smooth
        # 降水量阈值，用于将连续值转换为类别标签
        self.thresholds = [0.1, 1.0, 3.0, 5.0, 10.0, 20.0]  # 示例阈值
        # 类别权重：无雨到特大暴雨逐级增加
        self.class_weights = [1.0, 5.0, 10.0, 20.0, 40.0, 60.0, 80.0]
        
    def forward(self, pred, target):
        # pred: [B, 6, num_classes, H, W] - 每个时间步、每个位置的类别概率
        # target: [B, 6, 1, H, W] - 实际降水量（连续值）
        
        batch_size, time_steps = target.shape[0], target.shape[1]
        
        # 将连续降水量转换为类别索引
        target = target.squeeze(2)  # [B, 6, H, W]
        target_classes = torch.zeros_like(target, dtype=torch.long)
        
        # 根据阈值分配类别
        for i, threshold in enumerate(self.thresholds):
            target_classes = torch.where(target >= threshold, torch.tensor(i+1, device=target.device), target_classes)
        
        # 转换为one-hot编码
        target_one_hot = F.one_hot(target_classes, num_classes=self.num_classes)  # [B, 6, H, W, num_classes]
        target_one_hot = target_one_hot.permute(0, 1, 4, 2, 3).float()  # [B, 6, num_classes, H, W]
        
        # 计算每个类别的Dice系数
        total_loss = 0.0
        for t in range(time_steps):  # 对每个时间步分别计算
            for c in range(self.num_classes):
                pred_tc = pred[:, t, c]  # [B, H, W]
                target_tc = target_one_hot[:, t, c]  # [B, H, W]
                
                intersection = torch.sum(pred_tc * target_tc, dim=[1, 2])
                union = torch.sum(pred_tc, dim=[1, 2]) + torch.sum(target_tc, dim=[1, 2])
                
                # 计算Dice系数
                dice = (2.0 * intersection + self.smooth) / (union + self.smooth)
                # 转换为损失（1 - dice）
                dice_loss = (1.0 - dice) * self.class_weights[c]
                
                # 给不同类别分配不同权重（可选）- 强降水类别权重更高
                class_weight = 1.0 + c * 0.5  # 类别越高，权重越大
                
                total_loss += class_weight * dice_loss.mean()
        
        # 归一化损失值
        return total_loss / (time_steps * self.num_classes)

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

def generate_timestamps(start_str, end_str, freq='6H'):
    start = pd.to_datetime(start_str, format='%Y%m%d%H')
    end = pd.to_datetime(end_str, format='%Y%m%d%H')
    date_range = pd.date_range(start, end, freq=freq)
    # 将DatetimeIndex转换为指定格式的字符串列表
    return [dt.strftime('%Y%m%d%H') for dt in date_range]

def check_timestamp_validity(timestamp_str, cldas_path, gc_path, label_path, use_x1=True):
    """检查时间点数据是否完整可用"""
    try:
        if use_x1:
            x1_file = os.path.join(cldas_path, f"merged_Obs_{timestamp_str}.npy")
            if not os.path.exists(x1_file):
                return False
                
        x2_file = os.path.join(gc_path, f"merged_Graphcast_{timestamp_str}.npy")
        if not os.path.exists(x2_file):
            return False
            
        y_file = os.path.join(label_path, f"merged_Label_{timestamp_str}.npy")
        if not os.path.exists(y_file):
            return False
            
        return True
    except:
        return False

def scan_available_timestamps(cldas_path, gc_path, label_path, use_x1=True):
    """
    扫描数据文件夹，自动检测所有可用的时间戳
    
    参数:
        cldas_path: CLDAS数据路径
        gc_path: GraphCast数据路径
        label_path: 标签数据路径
        use_x1: 是否使用X1数据
        
    返回:
        sorted list of available timestamp strings
    """
    print("Scanning available data files...")
    available_timestamps = set()
    
    # 从GraphCast文件中提取时间戳
    if os.path.exists(gc_path):
        for filename in os.listdir(gc_path):
            if filename.startswith('merged_Graphcast_') and filename.endswith('.npy'):
                timestamp_str = filename.replace('merged_Graphcast_', '').replace('.npy', '')
                if check_timestamp_validity(timestamp_str, cldas_path, gc_path, label_path, use_x1):
                    available_timestamps.add(timestamp_str)
    
    # 转换为排序列表
    timestamps = sorted(list(available_timestamps))
    print(f"Found {len(timestamps)} valid timestamps")
    if timestamps:
        print(f"Date range: {timestamps[0]} to {timestamps[-1]}")
    return timestamps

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

        thresholds_to_check = [1.0, 5.0, 10.0] 
        pixel_counts = {}
        total_pixels = y.numel()
                
        for vvthreshold in thresholds_to_check:
            count = (y >= vvthreshold).sum().item()
            percentage = (count / total_pixels) * 100
            pixel_counts[vvthreshold] = (count, percentage)
        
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

# # 创建数据加载器的函数
# def get_data_loader(cldas_path, gc_path, label_path, timestamp_str, batch_size=4, use_x1=True):
#     dataset = PrecipitationDataset(cldas_path, gc_path, label_path, timestamp_str, use_x1=use_x1)
#     return DataLoader(dataset, batch_size=batch_size, shuffle=True)

def visualize_data_sample(dataset, idx, use_x1, reverse_normalize, global_stats):
    """
    可视化数据集中的样本，对比归一化前后的效果
    
    参数:
        dataset: PrecipitationDataset实例
        idx: 要可视化的样本索引
        use_x1: 是否包含x1数据
        reverse_normalize: 是否反归一化以显示原始数值
        global_stats: 全局统计参数(用于反归一化)
    """

    # 显示不同时间步、不同变量  idx指定的是样本索引
    idx = 4*16+10
    time_step = 2  # 可以修改为0-5查看不同时间步
    
    # 获取原始数据(不考虑归一化)
    if use_x1:
        x1_file = os.path.join(dataset.cldas_path, f"merged_Obs_{dataset.timestamp_str}.npy")
        orig_x1 = np.load(x1_file)[idx, time_step, 0, :, :]
        x2_file = os.path.join(dataset.gc_path, f"merged_Graphcast_{dataset.timestamp_str}.npy")
        orig_x2 = np.load(x2_file)[idx, time_step, :, :, :]
    else:
        x2_file = os.path.join(dataset.gc_path, f"merged_Graphcast_{dataset.timestamp_str}.npy")
        orig_x2 = np.load(x2_file)[idx, time_step, :, :, :]
    y_file = os.path.join(dataset.label_path, f"merged_Label_{dataset.timestamp_str}.npy")
    orig_y = np.load(y_file)[idx, time_step, :, :]
    #print(orig_x1.shape, orig_x2.shape, orig_y.shape)

    #orig_x1 = np.flip(orig_x1, axis=0)
    #orig_x2 = np.flip(orig_x2, axis=1)          #### 含有不同通道，纬度在第二个维度
    #orig_y = np.flip(orig_y, axis=0)
    
    # 获取归一化样本
    if use_x1:
        x1, x2, y = dataset[idx]
        x1 = x1.cpu().numpy()
    else:
        x2, y = dataset[idx]
    x2 = x2.cpu().numpy()
    y = y.cpu().numpy()
    
    # 设置图形尺寸
    plt.figure(figsize=(18, 12))
    
    # 1. 显示原始降水数据(y)
    plt.subplot(2, 4, 1)
    im = plt.imshow(orig_y, cmap='jet', vmin=0, vmax=10)
    plt.colorbar(im, fraction=0.046, pad=0.04)
    plt.title(f'label precip1 t={time_step}')
    
    # 2. 显示归一化后的降水标签(y)
    plt.subplot(2, 4, 2)
    im = plt.imshow(y[time_step, 0].squeeze(), cmap='jet', vmin=0, vmax= 10)
    plt.colorbar(im, fraction=0.046, pad=0.04)
    plt.title(f'label precip2 t={time_step}')
    
    if use_x1:
        # 3. 显示原始x1数据
        plt.subplot(2, 4, 3)
        im = plt.imshow(orig_x1, cmap='jet', vmin=0, vmax=10)
        plt.colorbar(im, fraction=0.046, pad=0.04)
        plt.title(f'X1 precip t={time_step}')
        
        # 4. 显示归一化后的X1
        plt.subplot(2, 4, 4)
        im = plt.imshow(x1[time_step, 0].squeeze(), cmap='jet', vmin=0, vmax=1)
        plt.colorbar(im, fraction=0.046, pad=0.04)
        plt.title(f'Normalized X1 precip t={time_step}')
    
    # 5. 显示原始X2气象变量(选择降水通道)
    plt.subplot(2, 4, 5)
    precip_channel = 10 - 1  # 假设最后一个通道是降水
    im = plt.imshow(orig_x2[precip_channel, :, :]*1000, cmap='jet', vmin=0, vmax= 10)
    plt.colorbar(im, fraction=0.046, pad=0.04)
    plt.title(f'X2 precip t={time_step}')
    
    # 6. 显示归一化后的X2降水
    plt.subplot(2, 4, 6)
    im = plt.imshow(x2[time_step, precip_channel], cmap='jet', vmin=0, vmax=1)
    plt.colorbar(im, fraction=0.046, pad=0.04)
    plt.title(f'Normalized X2 precip t={time_step}')
    
    # 7. 显示X2的其他气象变量(例如温度)
    plt.subplot(2, 4, 7)
    temp_channel = 0  # 假设第一个通道是温度
    im = plt.imshow(orig_x2[temp_channel, :, :], cmap='jet', vmin=orig_x2[temp_channel, :, :].min(), vmax=orig_x2[temp_channel, :, :].max())
    plt.colorbar(im, fraction=0.046, pad=0.04)
    plt.title(f'X2 temp t={time_step}')
    
    # 8. 显示归一化后的X2温度
    plt.subplot(2, 4, 8)
    im = plt.imshow(x2[time_step, temp_channel], cmap='jet', vmin=0, vmax=1)
    plt.colorbar(im, fraction=0.046, pad=0.04)
    plt.title(f'Normalized X2 temp t={time_step}')
    
    plt.tight_layout()
    plt.savefig('data_visualization.png', dpi=300)
    plt.show()
    
    print("强降水区域百分比:")
    print(f"原始标签 > 1mm: {(orig_y > 1).mean()*100:.2f}%")
    print(f"原始标签 > 5mm: {(orig_y > 5).mean()*100:.2f}%")
    print(f"原始标签 > 10mm: {(orig_y > 10).mean()*100:.2f}%")


def train_model(model, optimizer, criterion, cldas_path, gc_path, label_path, timestamps, num_epochs, batch_size=80, use_x1=True, model_name="model"):
    
    # 首先计算全局统计量
    global_stats = compute_global_stats(cldas_path, gc_path, timestamps, use_x1)

    # 过滤出有效的时间点
    valid_timestamps = [ts for ts in timestamps if check_timestamp_validity(
        ts, cldas_path, gc_path, label_path, use_x1)]
    
    print(f"总时间点: {len(timestamps)}, 有效时间点: {len(valid_timestamps)}")
    if len(valid_timestamps) == 0:
        raise ValueError("没有找到有效的时间点数据！")
    
    # 随机打乱有效时间点
    random.shuffle(valid_timestamps)
    
    # 80% 训练集, 20% 验证集
    split_idx = int(0.8 * len(valid_timestamps))
    train_timestamps = valid_timestamps[:split_idx]
    val_timestamps = valid_timestamps[split_idx:]

    # 检查是否可用GPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")

    # # 在模型初始化后，移动到设备前添加
    # if torch.cuda.device_count() > 1:

    #     print(f"使用 {torch.cuda.device_count()} 个GPU进行训练!")
    #     model = nn.DataParallel(model)
    
    # 将模型移至设备
    model = model.to(device)
    
    train_losses = []
    val_losses = []
    best_val_loss = float('inf')
    best_epoch = 0
    epochs_without_improvement = 0

    # 使用ReduceLROnPlateau替代CosineAnnealing
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.7, patience=5, threshold=0.01, verbose=True)
    
    print(f"\n{'='*80}")
    print(f"开始训练 {model_name} 模型")
    print(f"训练时间点: {len(train_timestamps)}, 验证时间点: {len(val_timestamps)}")
    print(f"总轮次: {num_epochs}, 批次大小: {batch_size}")
    print(f"{'='*80}\n")
    
    for epoch in range(num_epochs):
        epoch_start_time = time.time()
        print(f"\n{'='*60}")
        print(f"Epoch {epoch+1}/{num_epochs} - {model_name}")
        print(f"{'='*60}")

        model.train()
        running_train_loss = 0.0
        train_samples = 0
        time_samples = 0
        time_val_samples = 0

        output_stds = []  # 跟踪输出标准差
        
        # Training phase over all training timestamps
        print(f"训练阶段: 处理 {len(train_timestamps)} 个时间点...")
        for timestamp_str in train_timestamps:
            # 更清晰的进度显示
            progress_percent = (time_samples + 1) / len(train_timestamps) * 100
            if time_samples % max(1, len(train_timestamps) // 10) == 0 or time_samples == len(train_timestamps) - 1:
                print(f"  训练进度: {progress_percent:.1f}% ({time_samples+1}/{len(train_timestamps)}) - 时间点: {timestamp_str}")
            time_samples += 1

            # 使用平衡数据加载器替代普通加载器
            train_loader = get_balanced_data_loader(cldas_path, gc_path, label_path, timestamp_str, 
                            batch_size=batch_size, use_x1=use_x1,
                            threshold=10, min_percentage=2, global_stats=global_stats)
            
            if len(train_loader) == 0:
                print(f"跳过时间点 {timestamp_str}: 没有满足条件的样本")
                continue
            
            for batch_data in train_loader:
                if use_x1:
                    x1_batch, x2_batch, y_batch = batch_data
                    x1_batch = x1_batch.to(device)
                    x2_batch = x2_batch.to(device)
                    y_batch = y_batch.to(device)
                    outputs = model(x1_batch, x2_batch)  # 现在outputs是一个元组(class_probs, precip_values)
                else:
                    x2_batch, y_batch = batch_data
                    x2_batch = x2_batch.to(device)
                    y_batch = y_batch.to(device)
                    outputs = model(x2_batch)  # 一个元组(class_probs, precip_values)
                    
                # 使用混合损失
                loss, class_loss, reg_loss = criterion(outputs, y_batch) 

                # 定期打印损失详情
                if time_samples % max(1, len(train_timestamps) // 5) == 0:
                    print(f"    批次损失 - 总损失: {loss.item():.6f}, 分类损失: {class_loss.item():.6f}, 回归损失: {reg_loss.item():.6f}")

                # 计算每个batch输出的标准差
                class_probs, precip_values = outputs  # 解包元组
                class_std = torch.std(class_probs).item()
                reg_std = torch.std(precip_values).item()
                output_stds.append((class_std + reg_std) / 2)  # 取平均作为整体标准差

                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                
                running_train_loss += loss.item() * y_batch.size(0)
                train_samples += y_batch.size(0)
        
        # 检查是否陷入常数输出
        avg_output_std = sum(output_stds) / len(output_stds) if output_stds else 0
        if avg_output_std < 0.001:
            print(f"警告: 模型可能陷入常数输出! 输出标准差: {avg_output_std:.6f}")
        
        # 计算平均训练损失
        epoch_train_loss = running_train_loss / train_samples if train_samples > 0 else 0
        train_losses.append(epoch_train_loss)
        
        # Validation phase
        print(f"\n验证阶段: 处理 {len(val_timestamps)} 个时间点...")
        model.eval()
        running_val_loss = 0.0
        val_samples = 0

        all_preds = []
        all_targets = []
        thresholds = [1.0, 5.0, 10.0]
        
        with torch.no_grad():
            for timestamp_str in val_timestamps:
                time_val_samples += 1
                # 验证进度显示
                val_progress = time_val_samples / len(val_timestamps) * 100
                if time_val_samples % max(1, len(val_timestamps) // 5) == 0 or time_val_samples == len(val_timestamps):
                    print(f"  验证进度: {val_progress:.1f}% ({time_val_samples}/{len(val_timestamps)})")
                
                val_loader = get_balanced_data_loader(cldas_path, gc_path, label_path, timestamp_str, 
                            batch_size=batch_size, use_x1=use_x1,
                            threshold=10, min_percentage=2, global_stats=global_stats)
            
                if len(val_loader) == 0:
                    print(f"跳过时间点 {timestamp_str}: 没有满足条件的样本")
                    continue

                for batch_data in val_loader:
                    if use_x1:
                        x1_batch, x2_batch, y_batch = batch_data
                        x1_batch = x1_batch.to(device)
                        x2_batch = x2_batch.to(device)
                        y_batch = y_batch.to(device)
                        outputs = model(x1_batch, x2_batch)
                    else:
                        x2_batch, y_batch = batch_data
                        x2_batch = x2_batch.to(device)
                        y_batch = y_batch.to(device)
                        outputs = model(x2_batch)
                    
                    val_loss, val_class_loss, val_reg_loss = criterion(outputs, y_batch)

                    # 为了评估，解包outputs元组
                    class_probs, precip_values = outputs

                    # 创建针对每个阈值的目标掩码
                    batch_targets_by_threshold = []
                    for threshold in thresholds:
                        # 对每个阈值创建二元标签 (是否>=阈值)
                        threshold_target = (y_batch.squeeze(2) >= threshold).float()  # [B, time_steps, H, W]
                        batch_targets_by_threshold.append(threshold_target)
        
                    # 将列表堆叠成张量 [B, thresholds, time_steps, H, W]
                    batch_targets = torch.stack(batch_targets_by_threshold, dim=1)
        
                    # 保存预测和目标
                    all_preds.append(class_probs.detach().cpu())  # 只保存分类预测用于评估
                    all_targets.append(batch_targets.detach().cpu())
        
                    # 添加相同的多样性惩罚（保持一致性）
                    # 改为更适合分类任务的多样性计算
                    # pred_probs = outputs.detach() 
                    # pred_classes = torch.argmax(pred_probs, dim=2).float()  # [B, 6, H, W]
                    # batch_diversity_term = -0.5 * torch.mean(torch.var(pred_classes, dim=1))

                    # 定期打印验证损失详情
                    if time_val_samples % max(1, len(val_timestamps) // 3) == 0:
                        print(f"    验证损失 - 总损失: {val_loss.item():.6f}, 分类损失: {val_class_loss.item():.6f}, 回归损失: {val_reg_loss.item():.6f}")
        
                    running_val_loss += val_loss.item() * y_batch.size(0)
                    val_samples += y_batch.size(0)
                
        epoch_val_loss = running_val_loss / val_samples if val_samples > 0 else 0
        val_losses.append(epoch_val_loss)

        # 计算准确率前先确保维度匹配
        all_preds = torch.cat(all_preds, dim=0) if all_preds else torch.tensor([])
        all_targets = torch.cat(all_targets, dim=0) if all_targets else torch.tensor([])

        print(f"验证预测形状: {all_preds.shape}, 目标形状: {all_targets.shape}")

        # 确保维度匹配后再计算
        if all_preds.shape == all_targets.shape:
            correct = (all_preds == all_targets).float().sum()
            total = all_targets.numel()
            accuracy = correct / total if total > 0 else 0
            print(f"验证集准确率: {accuracy:.4f}")
            print(f"{all_preds.shape} vs {all_targets.shape}")
        else:
            print(f"错误: 预测和目标维度不匹配: {all_preds.shape} vs {all_targets.shape}")
            accuracy = 0

        # 按阈值和时间步计算指标
        metrics = {}

        # 遍历时间步
        for t in range(6):  # 时间步在第三维(索引2)
            metrics[t] = {}
    
            # 遍历阈值(这里的c实际上是阈值索引)
            for c in range(len(thresholds)):  # 修复：使用动态阈值数量
                # 正确访问方式：指定阈值和时间步
                preds_tc = all_preds[:, c, t]  # [batch, H, W]
                targets_tc = all_targets[:, c, t]  # [batch, H, W]
        
                # 二元分类指标计算
                tp = (preds_tc * targets_tc).sum().item()
                fp = (preds_tc * (1 - targets_tc)).sum().item()
                fn = ((1 - preds_tc) * targets_tc).sum().item()
                tn = ((1 - preds_tc) * (1 - targets_tc)).sum().item()
        
                # 计算指标
                precision = tp / (tp + fp) if (tp + fp) > 0 else 0
                recall = tp / (tp + fn) if (tp + fn) > 0 else 0
                f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
                accuracy = (tp + tn) / (tp + tn + fp + fn) if (tp + tn + fp + fn) > 0 else 0
        
                # 存储指标
                metrics[t][c] = {
                    'threshold': thresholds[c],
                    'precision': precision,
                    'recall': recall, 
                    'f1': f1,
                    'accuracy': accuracy
                }

        # 打印指标
        for t in range(6):
            print(f"\n时间步 +{(t+1)*6}h:")
            for c in range(len(thresholds)):  # 修复：使用动态阈值数量
                threshold = thresholds[c]
                m = metrics[t][c]
                print(f"  阈值 {threshold} mm/6h: 准确率={m['accuracy']:.4f}, "
                    f"精确率={m['precision']:.4f}, 召回率={m['recall']:.4f}, F1={m['f1']:.4f}")

        # 计算并打印平均指标 (跨所有时间步)
        num_thresholds = len(thresholds)  # 修复：使用阈值数量
        avg_metrics = {c: {'precision': 0, 'recall': 0, 'f1': 0, 'accuracy': 0} for c in range(num_thresholds)}
        for c in range(num_thresholds):
            for metric in ['precision', 'recall', 'f1', 'accuracy']:
                avg_metrics[c][metric] = sum(metrics[t][c][metric] for t in range(6)) / 6

        print("\n平均指标 (所有时间步):")
        for c in range(num_thresholds):
            threshold = thresholds[c]
            print(f"  阈值 {threshold}mm: 准确率={avg_metrics[c]['accuracy']:.4f}, "
                  f"精确率={avg_metrics[c]['precision']:.4f}, "
                  f"召回率={avg_metrics[c]['recall']:.4f}, "
                  f"F1分数={avg_metrics[c]['f1']:.4f}")
        
        # Epoch总结
        epoch_time = time.time() - epoch_start_time
        print(f"\n{'='*60}")
        print(f"Epoch {epoch+1}/{num_epochs} 完成 - 用时: {epoch_time:.1f}秒")
        print(f"训练损失: {epoch_train_loss:.6f} | 验证损失: {epoch_val_loss:.6f}")
        
        # Save best model based on validation loss
        model_saved = False
        if epoch_val_loss < best_val_loss:
            best_val_loss = epoch_val_loss
            best_epoch = epoch + 1
            epochs_without_improvement = 0
            
            model_filename = f"best_{model_name}_model.pth"
            torch.save(model.state_dict(), model_filename)
            model_saved = True
            print(f"🎉 新的最佳模型! 验证损失: {best_val_loss:.6f} -> 已保存至 {model_filename}")
        else:
            epochs_without_improvement += 1
            print(f"验证损失未改善 (已连续 {epochs_without_improvement} 轮)")
            print(f"当前最佳: Epoch {best_epoch}, 损失: {best_val_loss:.6f}")

        # 在每个epoch验证后添加
        val_loss = epoch_val_loss  # 当前epoch的平均验证损失
        old_lr = optimizer.param_groups[0]['lr']
        scheduler.step(val_loss)   # 根据验证损失调整学习率
        new_lr = optimizer.param_groups[0]['lr']
        
        if new_lr < old_lr:
            print(f"📉 学习率已降低: {old_lr:.6f} -> {new_lr:.6f}")
        else:
            print(f"学习率: {new_lr:.6f}")
        
        print(f"{'='*60}")
        
        # 早停检查
        if epochs_without_improvement >= 10:
            print(f"⚠️  连续 {epochs_without_improvement} 轮验证损失未改善，考虑早停...")
            
        # 保存当前epoch的模型（备份）
        if (epoch + 1) % 5 == 0:  # 每5轮保存一次检查点
            checkpoint_filename = f"{model_name}_epoch_{epoch+1}.pth"
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'train_loss': epoch_train_loss,
                'val_loss': epoch_val_loss,
                'best_val_loss': best_val_loss
            }, checkpoint_filename)
            print(f"💾 检查点已保存: {checkpoint_filename}")

        # 在每个epoch结束时检查
        avg_output_std = sum(output_stds) / len(output_stds) if output_stds else 0
        if avg_output_std < 0.001:  # 设定一个阈值
            print(f"警告: 模型可能陷入常数输出! 输出标准差: {avg_output_std:.6f}")
    
            # 尝试恢复训练
            for param_group in optimizer.param_groups:
                param_group['lr'] *= 5  # 临时增大学习率
            print("尝试通过增大学习率恢复训练...")


    # 训练完成总结
    total_train_time = time.time() - epoch_start_time  # 这里需要调整，应该记录总训练开始时间
    print(f"\n{'='*80}")
    print(f"🎊 {model_name} 训练完成!")
    print(f"总轮次: {num_epochs}, 最佳轮次: {best_epoch}")
    print(f"最佳验证损失: {best_val_loss:.6f}")
    print(f"最终模型已保存为: best_{model_name}_model.pth")
    print(f"{'='*80}\n")
    
    # 在训练结束后添加以下代码以评估模型
    print("开始评估模型在验证集上的表现...")
    model_metrics, gc_metrics = evaluate_model_on_val(
        model, cldas_path, gc_path, label_path, val_timestamps, 
        batch_size=batch_size, use_x1=use_x1, global_stats=global_stats
    )

    # 保存评估结果
    evaluation_filename = f'{model_name}_evaluation_results.json'
    with open(evaluation_filename, 'w') as f:
        json.dump({
            'model_name': model_name,
            'best_epoch': best_epoch,
            'best_val_loss': best_val_loss,
            'model_metrics': {str(k): v for k, v in model_metrics.items()},
            'gc_metrics': {str(k): v for k, v in gc_metrics.items()}
        }, f, indent=4)

    print(f"✅ 评估结果已保存到 '{evaluation_filename}'")

    return train_losses, val_losses

def evaluate_precipitation_forecast(pred_tuple, target, thresholds=[1.0, 5.0, 10.0], mse_only=False):
    """
    Comprehensive evaluation of precipitation forecast quality.
    
    Args:
        pred_tuple: (class_probs, precip_values) or precip_values only
        target: [B, 6, 1, H, W]
        thresholds: Evaluation thresholds
        mse_only: Whether in MSE-only mode
    """
    if isinstance(pred_tuple, tuple) and not mse_only:
        class_probs, precip_values = pred_tuple
        final_precip = post_process_predictions(class_probs, precip_values, thresholds, mse_only=False)
    else:
        if isinstance(pred_tuple, tuple):
            _, precip_values = pred_tuple
        else:
            precip_values = pred_tuple
        final_precip = post_process_predictions(None, precip_values, thresholds, mse_only=True)
    
    batch_size, time_steps = target.size(0), target.size(1)
    target = target.squeeze(2)
    
    results = {t: {} for t in range(time_steps)}
    
    for t in range(time_steps):
        # Continuous metrics
        mae = torch.abs(final_precip[:, t] - target[:, t]).mean().item()
        rmse = torch.sqrt(((final_precip[:, t] - target[:, t]) ** 2).mean()).item()
        
        results[t]['mae'] = mae
        results[t]['rmse'] = rmse
        
        # Classification metrics by threshold
        for i, threshold in enumerate(thresholds):
            pred_mask = (final_precip[:, t] >= threshold).float()
            target_mask = (target[:, t] >= threshold).float()
            
            tp = (pred_mask * target_mask).sum().item()
            fp = (pred_mask * (1 - target_mask)).sum().item()
            fn = ((1 - pred_mask) * target_mask).sum().item()
            tn = ((1 - pred_mask) * (1 - target_mask)).sum().item()
            
            # Threat Score (TS/CSI)
            ts = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 0
            
            # Equitable Threat Score (ETS)
            total = tp + fp + fn + tn
            random_hits = (tp + fp) * (tp + fn) / total if total > 0 else 0
            ets = (tp - random_hits) / (tp + fp + fn - random_hits) if (tp + fp + fn - random_hits) > 0 else 0
            
            # Bias Score
            bias = (tp + fp) / (tp + fn) if (tp + fn) > 0 else 0
            
            results[t][f'threshold_{threshold}'] = {
                'ts': ts,
                'ets': ets,
                'bias': bias,
                'precision': tp / (tp + fp) if (tp + fp) > 0 else 0,
                'recall': tp / (tp + fn) if (tp + fn) > 0 else 0
            }
    
    return results

def post_process_predictions(class_probs, precip_values, thresholds=[1.0, 5.0, 10.0], confidence_threshold=0.5, mse_only=False):
    """
    Combine classification probabilities and regression values for final prediction.
    
    Args:
        class_probs: [B, num_thresholds, 6, H, W] (None in MSE-only mode)
        precip_values: [B, 6, H, W]
        thresholds: Threshold list
        confidence_threshold: Classification confidence threshold
        mse_only: Whether in MSE-only mode
    
    Returns:
        final_preds: [B, 6, H, W]
    """
    if mse_only or class_probs is None:
        return torch.clamp(precip_values, min=0.0)
    
    # Hybrid mode: combine classification and regression
    batch_size, num_thresholds, time_steps, height, width = class_probs.shape
    final_preds = torch.zeros_like(precip_values)
    
    for t in range(time_steps):
        for b in range(batch_size):
            for h in range(height):
                for w in range(width):
                    max_thresh_idx = -1
                    for i in range(num_thresholds):
                        if class_probs[b, i, t, h, w] > confidence_threshold:
                            max_thresh_idx = i
                    
                    if max_thresh_idx >= 0:
                        min_value = thresholds[max_thresh_idx]
                        final_preds[b, t, h, w] = max(precip_values[b, t, h, w], min_value)
                    else:
                        final_preds[b, t, h, w] = precip_values[b, t, h, w]
    
    return final_preds

if __name__ == "__main__":
    # =========================================================================
    # Configuration: Data Split Strategy
    # =========================================================================
    # USE_PAPER_SPLIT: If True, use the paper's data split (2019-2020 for train, 2021 for test)
    #                  If False, automatically detect available data and use 80/20 split
    USE_PAPER_SPLIT = True  # Set to False for small experimental datasets
    
    # 使用相对路径，指向预处理生成的Train_data文件夹
    # 如果脚本在train_evaluate文件夹中运行，需要使用../Train_data
    cldas_path = "../Train_data/Obs_merge"
    gc_path = "../Train_data/GraphCast_merge"
    label_path = "../Train_data/Label_merge"
    
    # 检查路径是否存在
    if not os.path.exists(cldas_path):
        print(f"Warning: CLDAS path not found: {cldas_path}")
        print("Trying alternative path: ./Train_data/Obs_merge")
        cldas_path = "./Train_data/Obs_merge"
        gc_path = "./Train_data/GraphCast_merge"
        label_path = "./Train_data/Label_merge"
    
    print(f"Data paths:")
    print(f"  CLDAS: {cldas_path}")
    print(f"  GraphCast: {gc_path}")
    print(f"  Label: {label_path}")
    
    # 自动扫描可用的时间戳
    use_x1 = True
    all_timestamps = scan_available_timestamps(cldas_path, gc_path, label_path, use_x1=use_x1)
    
    if len(all_timestamps) == 0:
        print("Error: No valid timestamps found! Please check your data paths.")
        print("Expected file format:")
        print(f"  - {gc_path}/merged_Graphcast_YYYYMMDDHH.npy")
        print(f"  - {cldas_path}/merged_Obs_YYYYMMDDHH.npy")
        print(f"  - {label_path}/merged_Label_YYYYMMDDHH.npy")
        exit(1)
    
    # =========================================================================
    # Data Split Strategy
    # =========================================================================
    if USE_PAPER_SPLIT:
        print("\n" + "="*80)
        print("Using paper's data split strategy")
        print("="*80)
        
        # Train+validation: 2019-2020 warm season (April-September)
        train_val_timestamps_target = generate_timestamps("2019040100", "2019093018")
        train_val_timestamps_target.extend(generate_timestamps("2020040100", "2020093018"))
        
        # Test: 2021 warm season (April-September)
        test_timestamps_target = generate_timestamps("2021040100", "2021093018")
        
        # Filter to only include available timestamps
        train_val_timestamps = [ts for ts in train_val_timestamps_target if ts in all_timestamps]
        test_timestamps = [ts for ts in test_timestamps_target if ts in all_timestamps]
        
        if len(train_val_timestamps) == 0:
            print("Warning: No training data found for 2019-2020 period.")
            print("Falling back to automatic split strategy...")
            USE_PAPER_SPLIT = False  # Fallback to automatic split
    
    if not USE_PAPER_SPLIT:
        print("\n" + "="*80)
        print("Using automatic data split strategy (80/20)")
        print("="*80)
        
        # 自动划分训练集和测试集
        # 使用前80%作为训练+验证，后20%作为测试
        split_idx = int(len(all_timestamps) * 0.8)
        train_val_timestamps = all_timestamps[:split_idx]
        test_timestamps = all_timestamps[split_idx:]
        
        # 如果没有足够的数据分割，使用全部数据进行训练（仅用于实验）
        if len(test_timestamps) < 2:
            print("Warning: Insufficient data for train/test split. Using all data for training.")
            train_val_timestamps = all_timestamps
            test_timestamps = all_timestamps[-2:] if len(all_timestamps) >= 2 else all_timestamps
    
    print(f"\nDataset split:")
    print(f"  Split strategy: {'Paper (2019-2020 train, 2021 test)' if USE_PAPER_SPLIT else 'Automatic (80/20)'}")
    print(f"  Train+validation timestamps: {len(train_val_timestamps)}")
    print(f"  Test timestamps: {len(test_timestamps)}")
    if train_val_timestamps:
        print(f"  Train+validation period: {train_val_timestamps[0]} - {train_val_timestamps[-1]}")
    if test_timestamps:
        print(f"  Test period: {test_timestamps[0]} - {test_timestamps[-1]}")
    
    #global_stats = compute_global_stats(cldas_path, gc_path, timestamps, use_x1=True)
    # 创建数据集实例
    #dataset = PrecipitationDataset(cldas_path, gc_path, label_path, timestamps[0], use_x1=True, global_stats=global_stats)
    
    # 可视化前5个样本
    # indexx = 6*16+10
    # for i in range(indexx, indexx+1):
    #     visualize_data_sample(dataset, idx=i, use_x1=True, global_stats=global_stats)
    
    # 根据数据量调整训练参数
    if len(train_val_timestamps) < 10:
        num_epochs = 10  # 少量数据时减少epoch
        batch_size = 16  # 减小batch size
        print(f"Warning: Small dataset detected ({len(train_val_timestamps)} timestamps)")
        print(f"Adjusting training parameters: epochs={num_epochs}, batch_size={batch_size}")
    else:
        num_epochs = 30
        batch_size = 80
    
    num_heads = 4
    height1 = 97
    width1 = 97
    
    num_classes = 3
    
    # use_x1已经在上面定义了
    if use_x1:
        input_channels = 64 + 64
    else:
        input_channels = 64
    
    thresholds = [1.0, 5.0, 10.0]
    criterion = HybridPrecipitationLoss(thresholds=thresholds)
    
    # Model definition
    graphcast_model = GraphCast_Attn_DNN(
        input_channels=128,
        num_thresholds=3,
        num_heads=4,
        target_height=97,
        target_width=97
    )
    
    # Create flexible model
    model = ImprovedFlexibleModel(graphcast_model)
    print("\nModel architecture:")
    print(model)
    
    # Define optimizer
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    
    # Train hybrid loss model
    print("\n" + "="*80)
    print("Starting Training")
    print("="*80)
    print(f"Training configuration:")
    print(f"  Using X1: {use_x1}")
    print(f"  Number of epochs: {num_epochs}")
    print(f"  Batch size: {batch_size}")
    print(f"  Training samples: {len(train_val_timestamps)}")
    print("="*80 + "\n")
    
    [train_losses, val_losses] = train_model(
        model, optimizer, criterion, cldas_path, gc_path, label_path, train_val_timestamps, 
        num_epochs=num_epochs, batch_size=batch_size, use_x1=use_x1, model_name="HybridLoss"
    )
    
    # Visualize training curves
    plt.figure(figsize=(10, 6))
    plt.plot(range(1, len(train_losses)+1), train_losses, 'b-', label="Training Loss", linewidth=2)
    plt.plot(range(1, len(val_losses)+1), val_losses, 'b--', label="Validation Loss", linewidth=2)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Hybrid Loss Model (Dice + MSE)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('training_curves.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Evaluate on test set
    print("\n" + "="*80)
    print("Evaluating on test set...")
    print("="*80)
    
    # Recompute global stats including test set
    all_timestamps = train_val_timestamps + test_timestamps
    global_stats_full = compute_global_stats(cldas_path, gc_path, all_timestamps, use_x1=use_x1)
    
    # Evaluate model
    print(f"\nEvaluating hybrid loss model on test set...")
    
    # Try to load the best model (check multiple possible locations)
    model_paths = [
        "best_HybridLoss_model.pth",
        "../best_HybridLoss_model.pth",
        "best model/best_model.pth",
        "../best model/best_model.pth"
    ]
    
    model_loaded = False
    for model_path in model_paths:
        if os.path.exists(model_path):
            print(f"Loading model from: {model_path}")
            model.load_state_dict(torch.load(model_path))
            model_loaded = True
            break
    
    if not model_loaded:
        print("Warning: Could not find saved model. Using current model state.")
    
    hybrid_test_metrics, _ = evaluate_model_on_val(
        model, cldas_path, gc_path, label_path, test_timestamps, 
        batch_size=batch_size, use_x1=use_x1, global_stats=global_stats_full
    )
    
    # Save test evaluation results
    test_period_str = f"{test_timestamps[0]}-{test_timestamps[-1]}" if test_timestamps else "N/A"
    test_results = {
        'test_period': test_period_str,
        'test_timestamps_count': len(test_timestamps),
        'model_metrics': {str(k): v for k, v in hybrid_test_metrics.items()}
    }
    
    with open('test_evaluation_results.json', 'w') as f:
        json.dump(test_results, f, indent=4)
    
    print(f"\n✅ Test set evaluation complete!")
    print(f"📊 Results saved to: test_evaluation_results.json")
    
    # Print key metrics
    print(f"\n{'='*80}")
    print("Test Set Key Metrics")
    print(f"{'='*80}")
    
    for t in range(6):
        print(f"\nTime step +{(t+1)*6}h:")
        print(f"{'Metric':<15} {'MAE':<8} {'RMSE':<8} {'TS@1mm':<8} {'TS@5mm':<8} {'TS@10mm':<8}")
        print("-" * 65)
        
        mae = hybrid_test_metrics.get(t, {}).get('mae', 0)
        rmse = hybrid_test_metrics.get(t, {}).get('rmse', 0)
        ts_1mm = hybrid_test_metrics.get(t, {}).get('threshold_1.0', {}).get('ts', 0)
        ts_5mm = hybrid_test_metrics.get(t, {}).get('threshold_5.0', {}).get('ts', 0)
        ts_10mm = hybrid_test_metrics.get(t, {}).get('threshold_10.0', {}).get('ts', 0)
        
        print(f"{'HybridLoss':<15} {mae:<8.4f} {rmse:<8.4f} {ts_1mm:<8.4f} {ts_5mm:<8.4f} {ts_10mm:<8.4f}")
    
    print(f"\n🎉 All experiments complete!")