"""
U-Net backbone with SSE, CFE, SMR, Quad-Scan Mamba, and multi-scale supervision.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from models.ascf_modules import SSEBlock, CFEBlock
from models.upen_mamba_backbone import STEMBlock, PENABlock, MGCBlock
from losses.smr_module import SMRModule


class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )
    def forward(self, x):
        return self.net(x)


class Down(nn.Module):
    def __init__(self, in_ch, out_ch, use_mamba=True):
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.conv = PENABlock(in_ch, out_ch) if use_mamba else DoubleConv(in_ch, out_ch)
    def forward(self, x):
        return self.conv(self.pool(x))


class Up(nn.Module):
    def __init__(self, in_ch, out_ch, use_cfe=True):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, in_ch // 2, 2, stride=2)
        self.cfe = CFEBlock(in_ch // 2) if use_cfe else nn.Identity()
        self.conv = DoubleConv(in_ch, out_ch)
    def forward(self, x, skip):
        x = self.up(x)
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        x = self.cfe(x)
        x = torch.cat([skip, x], dim=1)
        return self.conv(x)


class UNetASCF(nn.Module):
    def __init__(self, in_ch=3, out_ch=1, base_ch=64,
                 use_sse=True, use_cfe=True, use_mamba=True,
                 d_state=16, d_conv=4, mamba_expand=2, use_smr=True,
                 use_multiscale=True):
        super().__init__()
        self.use_mamba = use_mamba
        self.use_smr = use_smr
        self.use_multiscale = use_multiscale
        if use_sse:
            self.inc = SSEBlock(in_ch, base_ch)
        elif use_mamba:
            self.inc = STEMBlock(in_ch, base_ch)
        else:
            self.inc = DoubleConv(in_ch, base_ch)
        self.down1 = Down(base_ch, base_ch * 2, use_mamba)
        self.down2 = Down(base_ch * 2, base_ch * 4, use_mamba)
        self.down3 = Down(base_ch * 4, base_ch * 8, use_mamba)
        self.down4 = Down(base_ch * 8, base_ch * 16, use_mamba)
        if use_mamba:
            self.mgc = MGCBlock(base_ch * 16, d_state=d_state,
                                d_conv=d_conv, expand=mamba_expand)
        if use_smr:
            self.smr = SMRModule(p=0.5, alpha=0.1)
        self.up1 = Up(base_ch * 16, base_ch * 8, use_cfe)
        self.up2 = Up(base_ch * 8, base_ch * 4, use_cfe)
        self.up3 = Up(base_ch * 4, base_ch * 2, use_cfe)
        self.up4 = Up(base_ch * 2, base_ch, use_cfe)
        self.outc = nn.Conv2d(base_ch, out_ch, 1)
        if use_multiscale:
            self.aux_head1 = nn.Conv2d(base_ch * 8, out_ch, 1)
            self.aux_head2 = nn.Conv2d(base_ch * 4, out_ch, 1)
            self.aux_head3 = nn.Conv2d(base_ch * 2, out_ch, 1)

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        if self.use_smr:
            x5 = self.smr(x5)
        if self.use_mamba:
            x5 = self.mgc(x5)
        d1 = self.up1(x5, x4)
        d2 = self.up2(d1, x3)
        d3 = self.up3(d2, x2)
        d4 = self.up4(d3, x1)
        out_main = self.outc(d4)
        if self.use_multiscale:
            aux1 = F.interpolate(self.aux_head1(d1), size=x.shape[-2:],
                                 mode="bilinear", align_corners=False)
            aux2 = F.interpolate(self.aux_head2(d2), size=x.shape[-2:],
                                 mode="bilinear", align_corners=False)
            aux3 = F.interpolate(self.aux_head3(d3), size=x.shape[-2:],
                                 mode="bilinear", align_corners=False)
            return out_main, aux1, aux2, aux3
        return out_main