"""
8 种专精损失的装配。
每种损失 = BCE + Dice + 专精损失（可自动加权）。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from losses.auto_weighted_loss import AutoWeightedLoss
from losses.cbdice_loss import cbDiceLoss
from losses.vtdl_loss import VTDLLoss
from losses.clce_loss import clCELoss
from losses.bdu_loss import BDULoss
from losses.focal_tversky_loss import FocalTverskyLoss
from losses.sac_loss import SACLoss


def soft_dice_loss(pred, target, smooth=1e-6):
    if pred.shape[1] > 1:
        prob = torch.sigmoid(pred[:, 1:2])
    else:
        prob = torch.sigmoid(pred)
    inter = (prob * target).sum()
    union = prob.sum() + target.sum()
    return 1 - (2 * inter + smooth) / (union + smooth)


def bce_loss(pred, target, pos_weight=None):
    if pos_weight is not None:
        pw = torch.tensor([pos_weight], device=pred.device).view(1, 1, 1, 1)
    else:
        pw = None
    return F.binary_cross_entropy_with_logits(pred, target, pos_weight=pw)


# ==================== 8 种专精配置 ====================
# 每个配置：
#   loss_names: 使用的损失名称
#   target_weights: 对应的目标权重（用于预热 + 软约束）
#   reg_weight: 自动加权的软约束强度

SPECIALIZED_CONFIGS = {
    "baseline": {
        "loss_names": ["bce", "dice"],
        "target_weights": [1.0, 0.5],
        "reg_weight": 0.01,
    },
    "cbdice": {
        "loss_names": ["bce", "dice", "cbDice"],
        "target_weights": [0.5, 0.3, 1.0],
        "reg_weight": 0.01,
    },
    "vtdl": {
        "loss_names": ["bce", "dice", "vtdl"],
        "target_weights": [0.5, 0.3, 1.0],
        "reg_weight": 0.01,
    },
    "clce": {
        "loss_names": ["bce", "dice", "clce"],
        "target_weights": [0.5, 0.3, 1.0],
        "reg_weight": 0.01,
    },
    "bdu": {
        "loss_names": ["bce", "dice", "bdu"],
        "target_weights": [0.5, 0.3, 1.0],
        "reg_weight": 0.01,
    },
    "focal_tversky": {
        "loss_names": ["bce", "dice", "ft"],
        "target_weights": [0.5, 0.3, 1.0],
        "reg_weight": 0.01,
    },
    "sac": {
        "loss_names": ["bce", "dice", "sac"],
        "target_weights": [0.5, 0.3, 1.0],
        "reg_weight": 0.01,
    },
    "multiscale": {
        "loss_names": ["bce", "dice", "ms"],
        "target_weights": [0.5, 0.3, 1.0],
        "reg_weight": 0.01,
    },
}


class SpecializedLoss(nn.Module):
    """
    专精损失：BCE + Dice + 专精损失（自动加权）。
    """
    def __init__(self, spec_type, pos_weight=1.5,
                 warmup_epochs=5, weight_min=0.05, weight_max=10.0):
        super().__init__()
        assert spec_type in SPECIALIZED_CONFIGS, \
            f"未知的专精类型: {spec_type}"

        cfg = SPECIALIZED_CONFIGS[spec_type]
        self.spec_type = spec_type
        self.loss_names = cfg["loss_names"]
        self.pos_weight = pos_weight

        # 自动加权器
        self.auto_weight = AutoWeightedLoss(
            loss_names=self.loss_names,
            target_weights=cfg["target_weights"],
            reg_weight=cfg["reg_weight"],
            weight_min=weight_min,
            weight_max=weight_max,
            warmup_epochs=warmup_epochs)

        # 实例化各损失模块
        self.cbdice = cbDiceLoss(iter_=10) if "cbDice" in self.loss_names else None
        self.vtdl = VTDLLoss() if "vtdl" in self.loss_names else None
        self.clce = clCELoss(iter_=10) if "clce" in self.loss_names else None
        self.bdu = BDULoss() if "bdu" in self.loss_names else None
        self.ft = FocalTverskyLoss() if "ft" in self.loss_names else None
        self.sac = SACLoss() if "sac" in self.loss_names else None

    def forward(self, pred, target, epoch=None, aux_logits=None,
                skeleton_masks=None):
        """
        pred: (B, 1, H, W) or tuple (main, aux1, aux2, ...)
        target: (B, 1, H, W)
        epoch: 当前 epoch（用于自动加权预热）
        """
        if isinstance(pred, (tuple, list)):
            pred_main = pred[0]
            pred_aux = pred[1:]
        else:
            pred_main = pred
            pred_aux = []

        loss_dict = {}

        # 基础 BCE + Dice
        loss_dict["bce"] = bce_loss(pred_main, target,
                                     pos_weight=self.pos_weight)
        loss_dict["dice"] = soft_dice_loss(pred_main, target)

        # 专精损失
        if self.cbdice is not None:
            loss_dict["cbDice"] = self.cbdice(pred_main, target)
        if self.vtdl is not None:
            loss_dict["vtdl"] = self.vtdl(pred_main, target)
        if self.clce is not None:
            loss_dict["clce"] = self.clce(pred_main, target)
        if self.bdu is not None:
            loss_dict["bdu"] = self.bdu(pred_main, target)
        if self.ft is not None:
            loss_dict["ft"] = self.ft(pred_main, target)
        if self.sac is not None:
            loss_dict["sac"] = self.sac(pred_main, target)

        # MultiScale：用 aux head 损失
        if "ms" in self.loss_names:
            if pred_aux and len(pred_aux) > 0:
                ms_loss = 0.0
                for aux in pred_aux:
                    ms_loss = ms_loss + F.binary_cross_entropy_with_logits(
                        aux, target)
                ms_loss = ms_loss / len(pred_aux)
            else:
                ms_loss = torch.tensor(0.0, device=pred_main.device)
            loss_dict["ms"] = ms_loss

        # 自动加权
        total_loss, info = self.auto_weight(loss_dict, epoch=epoch)
        return total_loss, info