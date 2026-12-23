"""
Boundary DoU Loss (BDULoss) — 边界感知约束。

参考: "Boundary Difference over Union Loss for Medical Image Segmentation"
核心: 在边界区域计算 DoU（Intersection over Union），加权边界误差。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from scipy.ndimage import distance_transform_edt


class BDULoss(nn.Module):
    def __init__(self, smooth=1e-6, boundary_width=3):
        super().__init__()
        self.smooth = smooth
        self.boundary_width = boundary_width

    def _get_boundary(self, mask, width=2):
        """用形态学方法提取边界。"""
        kernel = np.ones((width * 2 + 1, width * 2 + 1), np.uint8)
        import cv2
        boundary_list = []
        for b in range(mask.shape[0]):
            m = (mask[b, 0] > 0.5).cpu().numpy().astype(np.uint8)
            if m.sum() == 0:
                boundary_list.append(np.zeros_like(m))
                continue
            # 膨胀 - 腐蚀 = 边界
            dilated = cv2.dilate(m, kernel, iterations=1)
            eroded = cv2.erode(m, kernel, iterations=1)
            boundary = dilated - eroded
            boundary_list.append(boundary)
        return torch.from_numpy(np.stack(boundary_list)).float() \
            .unsqueeze(1).to(mask.device)

    def forward(self, pred, target):
        if pred.shape[1] > 1:
            prob = torch.sigmoid(pred[:, 1:2])
        else:
            prob = torch.sigmoid(pred)

        # 提取边界
        boundary = self._get_boundary(target, self.boundary_width)

        # 边界加权：只在边界区域计算
        pred_b = prob * boundary
        target_b = target * boundary

        inter = (pred_b * target_b).sum()
        union = pred_b.sum() + target_b.sum() - inter
        dou = (inter + self.smooth) / (union + self.smooth)
        return 1.0 - dou