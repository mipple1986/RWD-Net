"""
clDice损失：中心线Dice
参考: https://github.com/jocpae/clDice
"""
import torch
import torch.nn as nn
from utils.skeleton import soft_skel


class clDiceLoss(nn.Module):
    def __init__(self, iter_=10, smooth=1e-6):
        super().__init__()
        self.iter = iter_
        self.smooth = smooth

    def forward(self, pred, target):
        """
        pred: (B, C, H, W) logits
        target: (B, 1, H, W) 二值mask
        """
        if pred.shape[1] > 1:
            pred = torch.sigmoid(pred[:, 1:2])
        else:
            pred = torch.sigmoid(pred)

        skel_pred = soft_skel(pred, self.iter)
        skel_target = soft_skel(target, self.iter)

        tprec = (torch.sum(skel_pred * target) + self.smooth) / \
                (torch.sum(skel_pred) + self.smooth)
        tsens = (torch.sum(skel_target * pred) + self.smooth) / \
                (torch.sum(skel_target) + self.smooth)

        cl_dice = 2.0 * tprec * tsens / (tprec + tsens + self.smooth)
        return 1.0 - cl_dice