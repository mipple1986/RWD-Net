"""
cbDice (Centerline Boundary Dice) Loss
参考: Shi et al., MICCAI 2024, "Centerline Boundary Dice Loss for Vascular Segmentation"
代码基于: https://github.com/PengchengShi1220/cbDice

cbDice 的核心改进：
  1. 在 clDice 基础上引入边界感知（boundary-aware）
  2. 利用骨架半径信息进行加权，平衡大小血管的贡献
  3. 减少 clDice 对模糊概率的偏好，缓解过预测问题
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import distance_transform_edt
import numpy as np

# 导入软骨架化函数（沿用你已有的 soft_skel）
from utils.skeleton import soft_skel


class cbDiceLoss(nn.Module):
    """
    cbDice Loss：中心线边界 Dice 损失。

    参数:
        iter_: 软骨架化迭代次数
        smooth: 平滑项
        dim: 数据维度（2 或 3）
    """
    def __init__(self, iter_=10, smooth=1e-6, dim=2):
        super().__init__()
        self.iter = iter_
        self.smooth = smooth
        self.dim = dim

    def _compute_radius_weights(self, target):
        """
        计算骨架半径权重 I_norm。
        采用线性反比方法（根据官方更新，线性方法在实践中表现更好）。
        """
        B = target.shape[0]
        device = target.device
        weights = []

        for b in range(B):
            gt_np = (target[b, 0] > 0.5).cpu().numpy().astype(np.uint8)
            if gt_np.sum() == 0:
                weights.append(torch.ones_like(target[b:b+1]))
                continue

            # 距离变换估计半径
            dist = distance_transform_edt(gt_np)
            # 提取骨架上的半径
            skel = soft_skel(target[b:b+1], self.iter)
            skel_np = (skel[0, 0] > 0.5).cpu().numpy()
            radii = dist[skel_np > 0]

            if len(radii) == 0:
                weights.append(torch.ones_like(target[b:b+1]))
                continue

            r_min = radii.min()
            r_max = radii.max()
            if r_max <= r_min:
                weights.append(torch.ones_like(target[b:b+1]))
                continue

            # 线性反比：细血管（半径小）获得更高权重
            # I_norm = (r_max - r_i + r_min) / r_max
            r_norm = (r_max - radii + r_min) / r_max
            r_norm = np.clip(r_norm, 0.0, 1.0)

            # 将骨架上的权重扩散到整个图像（用距离变换的最近邻）
            from scipy.ndimage import distance_transform_edt as dist_edt
            _, indices = dist_edt(gt_np == 0, return_indices=True)
            weight_map = np.zeros_like(gt_np, dtype=np.float32)
            skel_coords = np.argwhere(skel_np > 0)
            for (y, x), w in zip(skel_coords, r_norm):
                weight_map[y, x] = w
            weight_map = weight_map[indices[0], indices[1]]

            # 背景区域权重设为 1（中性）
            weight_map[gt_np == 0] = 1.0

            weights.append(
                torch.from_numpy(weight_map).float().unsqueeze(0).unsqueeze(0).to(device))

        return torch.cat(weights, dim=0)

    def forward(self, pred, target):
        """
        pred: (B, C, H, W) logits 或 (B, 1, H, W) 概率
        target: (B, 1, H, W) 二值 mask
        """
        # 处理多通道输入
        if pred.shape[1] > 1:
            prob = torch.sigmoid(pred[:, 1:2])
        elif pred.min() < 0 or pred.max() > 1:
            prob = torch.sigmoid(pred)
        else:
            prob = pred

        # 计算骨架
        skel_pred = soft_skel(prob, self.iter)
        skel_target = soft_skel(target, self.iter)

        # 计算半径权重
        radius_weights = self._compute_radius_weights(target)

        # 加权后的骨架
        skel_pred_w = skel_pred * radius_weights
        skel_target_w = skel_target * radius_weights

        # 中心线敏感度 (Sensitivity)
        tsens = (torch.sum(skel_target_w * prob) + self.smooth) / \
                (torch.sum(skel_target_w) + self.smooth)

        # 中心线精确度 (Precision)
        tprec = (torch.sum(skel_pred_w * target) + self.smooth) / \
                (torch.sum(skel_pred_w) + self.smooth)

        # cbDice = 2 * precision * sensitivity / (precision + sensitivity)
        cb_dice = 2.0 * tprec * tsens / (tprec + tsens + self.smooth)

        return 1.0 - cb_dice