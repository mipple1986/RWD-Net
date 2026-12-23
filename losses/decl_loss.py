"""
DECL损失：可微端点连接性损失 + clCE 拓扑项

L_DECL = alpha * L_clCE + (1 - alpha) * (L_d + L_c)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from utils.skeleton import (soft_skel, soft_erode,
                            compute_endpoint_weighted_center,
                            compute_endpoint_map)
from losses.clce_loss import clCELoss


class DECLLoss(nn.Module):
    def __init__(self, alpha=0.90, iter_=10, smooth=1e-6,
                 thin_vessel_only=True, thin_threshold=3,
                 l_d_max=1.0, l_c_max=2.0):
        super().__init__()
        self.alpha = alpha
        self.iter = iter_
        self.smooth = smooth
        self.thin_vessel_only = thin_vessel_only
        self.thin_threshold = thin_threshold
        self.l_d_max = l_d_max
        self.l_c_max = l_c_max
        self.clce = clCELoss(iter_, smooth)

    def _normalized_distance_loss(self, endpoint_pred, endpoint_target):
        center_pred = compute_endpoint_weighted_center(endpoint_pred)
        center_target = compute_endpoint_weighted_center(endpoint_target)
        euclidean_dist = torch.sqrt(
            ((center_pred - center_target) ** 2).sum(dim=1) + self.smooth
        )
        H, W = endpoint_pred.shape[2], endpoint_pred.shape[3]
        diag = float((H ** 2 + W ** 2) ** 0.5)
        normalized_dist = torch.clamp(euclidean_dist / diag, max=self.l_d_max)
        has_endpoint = ((endpoint_pred.sum(dim=(1, 2, 3)) > 0.5) &
                        (endpoint_target.sum(dim=(1, 2, 3)) > 0.5))
        if has_endpoint.any():
            return normalized_dist[has_endpoint].mean()
        return torch.tensor(0.0, device=endpoint_pred.device)

    def _normalized_count_penalty(self, endpoint_pred, endpoint_target):
        n_pred = endpoint_pred.sum(dim=(1, 2, 3))
        n_target = endpoint_target.sum(dim=(1, 2, 3))
        safe_target = torch.clamp(n_target, min=1.0)
        count_penalty = torch.abs(n_pred - n_target) / safe_target
        return torch.clamp(count_penalty, max=self.l_c_max).mean()

    def forward(self, pred, target, skeleton_mask=None,
                alpha_override=None):
        if pred.shape[1] > 1:
            prob = torch.sigmoid(pred[:, 1:2])
        else:
            prob = torch.sigmoid(pred)

        l_main = self.clce(pred, target)

        skel_pred = soft_skel(prob, self.iter)
        skel_target = soft_skel(target, self.iter)
        endpoint_pred = compute_endpoint_map(skel_pred)
        endpoint_target = compute_endpoint_map(skel_target)

        if skeleton_mask is not None and self.thin_vessel_only:
            endpoint_pred = endpoint_pred * skeleton_mask
            endpoint_target = endpoint_target * skeleton_mask

        l_d = self._normalized_distance_loss(endpoint_pred, endpoint_target)
        l_c = self._normalized_count_penalty(endpoint_pred, endpoint_target)

        alpha_eff = self.alpha if alpha_override is None else alpha_override
        loss = alpha_eff * l_main + (1 - alpha_eff) * (l_d + l_c)

        return loss, {
            "main": l_main.item(),
            "l_d": l_d.item(),
            "l_c": l_c.item(),
            "alpha": alpha_eff,
        }