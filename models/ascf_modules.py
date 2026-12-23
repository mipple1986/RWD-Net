"""
ASCF-HRNet的自适应空间通道融合模块：
- SSE (Spatial Semantic Enhancement): 多尺度并行卷积 + 空间注意力
- CFE (Channel Feature Enhancement): 通道注意力 + 空间注意力
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        attn = torch.cat([avg_out, max_out], dim=1)
        attn = self.sigmoid(self.conv(attn))
        return x * attn


class ChannelAttention(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(channels, channels // reduction, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // reduction, channels, 1, bias=False),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.fc(self.avg_pool(x))
        max_out = self.fc(self.max_pool(x))
        attn = self.sigmoid(avg_out + max_out)
        return x * attn


class SSEBlock(nn.Module):
    """
    Spatial Semantic Enhancement
    并行多尺度卷积(3x3, 5x5, 7x7) + 空间注意力
    插入在学生编码器第1-2个卷积阶段
    """
    def __init__(self, in_ch, out_ch):
        super().__init__()
        mid = out_ch // 3
        self.branch3 = nn.Conv2d(in_ch, mid, 3, padding=1, bias=False)
        self.branch5 = nn.Conv2d(in_ch, mid, 5, padding=2, bias=False)
        self.branch7 = nn.Conv2d(in_ch, mid, 7, padding=3, bias=False)
        self.bn = nn.BatchNorm2d(mid * 3)
        self.relu = nn.ReLU(inplace=True)
        self.spatial_attn = SpatialAttention()
        self.fuse = nn.Conv2d(mid * 3, out_ch, 1, bias=False)
        self.bn_fuse = nn.BatchNorm2d(out_ch)

    def forward(self, x):
        b3 = self.branch3(x)
        b5 = self.branch5(x)
        b7 = self.branch7(x)
        out = torch.cat([b3, b5, b7], dim=1)
        out = self.relu(self.bn(out))
        out = self.spatial_attn(out)
        out = self.bn_fuse(self.fuse(out))
        return self.relu(out)


class CFEBlock(nn.Module):
    """
    Channel Feature Enhancement
    通道注意力 + 空间注意力串联，插入在上采样之前
    """
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.channel_attn = ChannelAttention(channels, reduction)
        self.spatial_attn = SpatialAttention()
        self.residual = nn.Conv2d(channels, channels, 1, bias=False)
        self.bn = nn.BatchNorm2d(channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        identity = self.bn(self.residual(x))
        out = self.channel_attn(x)
        out = self.spatial_attn(out)
        out = out + identity
        return self.relu(out)