"""
Focal Tversky Loss — 类别不平衡约束。

参考: "A Novel Focal Tversky Loss Function for Image Segmentation"
核心: 用 alpha/beta 平衡 FP/FN，加 focal 处理难样本。
"""
import torch
import torch.nn as nn


class FocalTverskyLoss(nn.Module):
    def __init__(self, alpha=0.3, beta=0.7, gamma=0.75, smooth=1e-6):
        """
        alpha: FP 权重
        beta:  FN 权重（>0.5 时提升召回率，对细血管有利）
        gamma: focal 指数（<1 时强调难样本）
        """
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.smooth = smooth

    def forward(self, pred, target):
        if pred.shape[1] > 1:
            prob = torch.sigmoid(pred[:, 1:2])
        else:
            prob = torch.sigmoid(pred)

        # 展平
        prob = prob.view(prob.shape[0], -1)
        target = target.view(target.shape[0], -1)

        tp = (prob * target).sum(dim=1)
        fp = (prob * (1 - target)).sum(dim=1)
        fn = ((1 - prob) * target).sum(dim=1)

        tversky = (tp + self.smooth) / (
            tp + self.alpha * fp + self.beta * fn + self.smooth)
        focal = (1.0 - tversky) ** self.gamma
        return focal.mean()