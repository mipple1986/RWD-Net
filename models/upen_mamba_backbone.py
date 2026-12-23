"""
U-PEN Mamba backbone core modules (v26).
MGCBlock 使用 QuadScanMambaBlock。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from models.quad_scan_mamba import QuadScanMambaBlock


class STEMBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.relu(self.bn2(self.conv2(x)))
        return x


class PENABlock(nn.Module):
    def __init__(self, in_ch, out_ch, expansion_factor=2, num_heads=4, pool_size=8):
        super().__init__()
        self.align = nn.Conv2d(in_ch, out_ch, 1, bias=False) if in_ch != out_ch else nn.Identity()
        expanded_ch = out_ch * expansion_factor
        self.pel = nn.Sequential(
            nn.Conv2d(out_ch, expanded_ch, 1, bias=False),
            nn.BatchNorm2d(expanded_ch),
            nn.GELU(),
            nn.Conv2d(expanded_ch, out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch),
        )
        while out_ch % num_heads != 0 and num_heads > 1:
            num_heads -= 1
        self.attn = nn.MultiheadAttention(out_ch, num_heads, batch_first=True)
        self.norm1 = nn.LayerNorm(out_ch)
        self.norm2 = nn.LayerNorm(out_ch)
        self.ffn = nn.Sequential(
            nn.Linear(out_ch, out_ch * 2),
            nn.GELU(),
            nn.Linear(out_ch * 2, out_ch),
        )
        self.relu = nn.ReLU(inplace=True)
        self.pool_size = pool_size

    def forward(self, x):
        x = self.align(x)
        B, C, H, W = x.shape
        pen_out = self.pel(x) + x
        p = self.pool_size
        pooled = F.avg_pool2d(pen_out, kernel_size=p, stride=p, ceil_mode=True)
        Bp, Cp, Hp, Wp = pooled.shape
        x_flat = pooled.flatten(2).transpose(1, 2)
        attn_out, _ = self.attn(x_flat, x_flat, x_flat)
        attn_out = self.norm1(x_flat + attn_out)
        ffn_out = self.norm2(attn_out + self.ffn(attn_out))
        ffn_out = ffn_out.transpose(1, 2).view(Bp, Cp, Hp, Wp)
        if (Hp, Wp) != (H, W):
            ffn_out = F.interpolate(ffn_out, size=(H, W), mode="bilinear", align_corners=False)
        out = pen_out + ffn_out
        return self.relu(out)


class MGCBlock(nn.Module):
    """Mamba Global Context (使用四向扫描)。"""
    def __init__(self, channels, d_state=16, d_conv=4, expand=2):
        super().__init__()
        self.quad_mamba = QuadScanMambaBlock(
            channels=channels, d_state=d_state, d_conv=d_conv, expand=expand)

    def forward(self, x):
        return self.quad_mamba(x)