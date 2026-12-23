"""
Skeleton-Aware Connectivity Loss (SAC Loss) — 结构感知约束。

核心: 检测预测与 GT 的骨架断裂，对断连段施加非对称惩罚。
参考: "SAC Loss for Curvilinear Structure Segmentation"
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import cv2
from skimage.morphology import skeletonize


class SACLoss(nn.Module):
    def __init__(self, smooth=1e-6, gap_penalty=2.0):
        super().__init__()
        self.smooth = smooth
        self.gap_penalty = gap_penalty

    def _get_skeleton_gaps(self, prob, threshold=0.3):
        """
        在概率图的低置信度区域检测骨架断裂。
        """
        gap_list = []
        for b in range(prob.shape[0]):
            p = prob[b, 0].cpu().numpy()
            # 二值化（低阈值，宽容）
            binary = (p > threshold).astype(np.uint8)
            if binary.sum() == 0:
                gap_list.append(np.zeros_like(p))
                continue
            skel = skeletonize(binary > 0).astype(np.uint8)
            if skel.sum() == 0:
                gap_list.append(np.zeros_like(p))
                continue
            # 检测骨架端点
            kernel = np.array([[1, 1, 1], [1, 10, 1], [1, 1, 1]],
                              dtype=np.uint8)
            neighbor_count = cv2.filter2D(skel, -1, kernel)
            endpoints = ((neighbor_count == 11) & (skel == 1)).astype(np.uint8)
            # 膨胀端点，形成断裂区域
            gap = cv2.dilate(endpoints, np.ones((5, 5), np.uint8),
                             iterations=1)
            gap_list.append(gap.astype(np.float32))
        return torch.from_numpy(np.stack(gap_list)) \
            .unsqueeze(1).to(prob.device)

    def forward(self, pred, target):
        if pred.shape[1] > 1:
            prob = torch.sigmoid(pred[:, 1:2])
        else:
            prob = torch.sigmoid(pred)

        # 用 GT 的骨架检测断裂位置
        gap_region = self._get_skeleton_gaps(target)

        # 在断裂区域对预测的低概率施加惩罚
        # 断裂区域应该被预测为血管，但概率低 → 惩罚
        bce = F.binary_cross_entropy_with_logits(
            pred, target, reduction='none')
        weighted_bce = bce * (1 + self.gap_penalty * gap_region)
        return weighted_bce.mean()