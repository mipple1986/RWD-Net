import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import distance_transform_edt
import numpy as np


class VTDLLoss(nn.Module):
    """
    Vessel Thickness-Guided Dice Loss.
    根据血管厚度分配权重，细血管获得更高权重。
    参考: LHU-VT (Computers in Biology and Medicine 2025)
    """
    def __init__(self, smooth=1e-6, thin_weight=3.0):
        super().__init__()
        self.smooth = smooth
        self.thin_weight = thin_weight

    def _compute_thickness_weights(self, target):
        """根据距离变换计算每个前景像素的厚度权重。"""
        weights = []
        for b in range(target.shape[0]):
            gt_np = (target[b, 0] > 0.5).cpu().numpy().astype(np.uint8)
            if gt_np.sum() == 0:
                weights.append(torch.ones_like(target[b:b+1]))
                continue

            # 距离变换：血管中心线的距离值大，边缘小
            dist = distance_transform_edt(gt_np)
            # 血管半径 ≈ 最大距离值
            max_dist = dist[gt_np > 0].max()
            if max_dist < 1.0:
                weights.append(torch.ones_like(target[b:b+1]))
                continue

            # 细血管（厚度 < 3px）权重更高
            thin_mask = (dist > 0) & (dist <= 3.0)
            weight_map = np.ones_like(dist, dtype=np.float32)
            weight_map[thin_mask] = self.thin_weight
            # 背景权重设为 0（Dice 只关注前景）
            weight_map[gt_np == 0] = 0.0

            weights.append(
                torch.from_numpy(weight_map).float().unsqueeze(0).unsqueeze(0).to(target.device))
        return torch.cat(weights, dim=0)

    def forward(self, pred, target):
        if pred.shape[1] > 1:
            prob = torch.sigmoid(pred[:, 1:2])
        elif pred.min() < 0 or pred.max() > 1:
            prob = torch.sigmoid(pred)
        else:
            prob = pred

        weights = self._compute_thickness_weights(target)
        inter = (weights * prob * target).sum()
        union = (weights * prob).sum() + (weights * target).sum()
        dice = (2 * inter + self.smooth) / (union + self.smooth)
        return 1.0 - dice