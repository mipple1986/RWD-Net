"""
Quad-Scan Mamba Block + Spatial-Spectral Enhancement (SSE).
[v27] 去掉 cuFFT，用固定高通滤波卷积模拟频域增强，避免 CUFFT_INTERNAL_ERROR。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from mamba_ssm import Mamba
    MAMBA_AVAILABLE = True
except ImportError:
    MAMBA_AVAILABLE = False
    print("警告: mamba_ssm 未安装，QuadScanMambaBlock 将退化为恒等映射。")


class SpectralSSEBlock(nn.Module):
    """
    空间 + 高频增强模块。
    [v27] 用固定高斯高通滤波卷积替代 FFT，模拟频域高频增强。
    """
    def __init__(self, channels):
        super().__init__()
        # 空间分支：深度可分离卷积 + 空间注意力
        self.spatial_conv = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False),
            nn.BatchNorm2d(channels),
            nn.GELU()
        )
        self.spatial_attn = nn.Sequential(
            nn.Conv2d(2, 1, 7, padding=3, bias=False),
            nn.Sigmoid()
        )
        # 高频分支：拉普拉斯卷积（固定权重，可微）
        self.register_buffer(
            "laplacian_kernel",
            torch.tensor([[[[0., -1., 0.], [-1., 4., -1.], [0., -1., 0.]]]])
        )
        # 可学习的高频增强权重
        self.high_freq_scale = nn.Parameter(torch.tensor(0.1))

    def forward(self, x):
        # 空间分支
        spatial_feat = self.spatial_conv(x)
        avg_out = torch.mean(spatial_feat, dim=1, keepdim=True)
        max_out, _ = torch.max(spatial_feat, dim=1, keepdim=True)
        attn_map = self.spatial_attn(torch.cat([avg_out, max_out], dim=1))
        spatial_out = spatial_feat * attn_map

        # 高频分支：深度可分离拉普拉斯滤波
        C = x.shape[1]
        lap_kernel = self.laplacian_kernel.repeat(C, 1, 1, 1)
        high_freq = F.conv2d(x, lap_kernel, padding=1, groups=C)

        # 融合
        return x + spatial_out + self.high_freq_scale * high_freq


class QuadScanMambaBlock(nn.Module):
    """四向扫描 Mamba 块。"""
    def __init__(self, channels, d_state=16, d_conv=4, expand=2):
        super().__init__()
        self.channels = channels
        self.norm = nn.LayerNorm(channels)
        if MAMBA_AVAILABLE:
            self.mamba = Mamba(d_model=channels, d_state=d_state,
                               d_conv=d_conv, expand=expand)
        else:
            self.mamba = nn.Identity()
        self.sse = SpectralSSEBlock(channels)
        self.gamma = nn.Parameter(torch.zeros(1))

    def _scan(self, x, direction):
        if direction == 'original':
            seq = x.flatten(2).transpose(1, 2)
            out = self.mamba(self.norm(seq))
            return out.transpose(1, 2).view_as(x)
        elif direction == 'vertical':
            x_flip = torch.flip(x, [2])
            seq = x_flip.flatten(2).transpose(1, 2)
            out = self.mamba(self.norm(seq))
            out = out.transpose(1, 2).view_as(x_flip)
            return torch.flip(out, [2])
        elif direction == 'horizontal':
            x_flip = torch.flip(x, [3])
            seq = x_flip.flatten(2).transpose(1, 2)
            out = self.mamba(self.norm(seq))
            out = out.transpose(1, 2).view_as(x_flip)
            return torch.flip(out, [3])
        else:  # both
            x_flip = torch.flip(x, [2, 3])
            seq = x_flip.flatten(2).transpose(1, 2)
            out = self.mamba(self.norm(seq))
            out = out.transpose(1, 2).view_as(x_flip)
            return torch.flip(out, [2, 3])

    def forward(self, x):
        out_orig = self._scan(x, 'original')
        out_vert = self._scan(x, 'vertical')
        out_horz = self._scan(x, 'horizontal')
        out_both = self._scan(x, 'both')
        mamba_out = (out_orig + out_vert + out_horz + out_both) / 4.0
        out = x + self.gamma * mamba_out
        out = self.sse(out)
        return out