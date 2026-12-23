"""
ContextLoss (CLoss) 数值稳定版。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import cv2
from skimage.morphology import skeletonize


class ContextLoss(nn.Module):
    def __init__(self, smooth=1e-6, context_radius=3):
        super().__init__()
        self.smooth = smooth
        self.context_radius = context_radius

    def _critical_mask(self, target):
        B, _, H, W = target.shape
        masks = []
        kernel = np.ones((self.context_radius * 2 + 1,
                          self.context_radius * 2 + 1), dtype=np.uint8)
        for b in range(B):
            gt_np = (target[b, 0] > 0.5).cpu().numpy().astype(np.uint8)
            skel = skeletonize(gt_np > 0).astype(np.uint8)
            ctx = cv2.dilate(skel, kernel, iterations=1)
            masks.append(ctx)
        return torch.tensor(np.stack(masks), dtype=torch.float32,
                            device=target.device).unsqueeze(1)

    def forward(self, pred_logits, target):
        ctx_mask = self._critical_mask(target)
        denom = ctx_mask.sum() + self.smooth
        if denom < 1.0:
            return torch.tensor(0.0, device=pred_logits.device)
        bce = F.binary_cross_entropy_with_logits(pred_logits, target,
                                                 reduction='none')
        val = (bce * ctx_mask).sum() / denom
        if not torch.isfinite(val):
            return torch.tensor(0.0, device=pred_logits.device)
        return torch.clamp(val, max=5.0)