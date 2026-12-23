import torch
import torch.nn as nn
import torch.nn.functional as F
from utils.skeleton import soft_skel


class clCELoss(nn.Module):
    """
    Centerline-Cross Entropy Loss.
    结合交叉熵的稳定性和中心线 Dice 的拓扑聚焦能力。
    参考: MICCAI 2024, https://github.com/cesaracebes/centerline_CE
    """
    def __init__(self, iter_=10, smooth=1e-6, alpha=0.5):
        super().__init__()
        self.iter = iter_
        self.smooth = smooth
        self.alpha = alpha  # 平衡 CE 项和拓扑项的权重

    def forward(self, pred, target):
        # 标准交叉熵（数值稳定）
        bce = F.binary_cross_entropy_with_logits(pred, target, reduction='mean')

        # 中心线 Dice（拓扑聚焦）
        if pred.shape[1] > 1:
            prob = torch.sigmoid(pred[:, 1:2])
        else:
            prob = torch.sigmoid(pred)

        skel_pred = soft_skel(prob, self.iter)
        skel_target = soft_skel(target, self.iter)

        tprec = (torch.sum(skel_pred * target) + self.smooth) / \
                (torch.sum(skel_pred) + self.smooth)
        tsens = (torch.sum(skel_target * prob) + self.smooth) / \
                (torch.sum(skel_target) + self.smooth)
        cl_dice = 2.0 * tprec * tsens / (tprec + tsens + self.smooth)

        # clCE = alpha * CE + (1 - alpha) * (1 - clDice)
        return self.alpha * bce + (1 - self.alpha) * (1.0 - cl_dice)