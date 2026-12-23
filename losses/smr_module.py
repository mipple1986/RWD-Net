"""
Style Mixing and Randomization (SMR) module.
特征层面的风格混合与随机化。
参考: MCL+SMR, Applied Soft Computing 2026.
"""
import torch
import torch.nn as nn
import random


class SMRModule(nn.Module):
    def __init__(self, p=0.5, alpha=0.1, eps=1e-6):
        super().__init__()
        self.p = p
        self.alpha = alpha
        self.eps = eps

    def forward(self, x):
        if not self.training or random.random() > self.p:
            return x
        B = x.shape[0]
        if B < 2:
            return x
        mu = x.mean(dim=[2, 3], keepdim=True)
        var = x.var(dim=[2, 3], keepdim=True) + self.eps
        sigma = var.sqrt()
        perm = torch.randperm(B, device=x.device)
        mu_shuffled = mu[perm]
        sigma_shuffled = sigma[perm]
        lam = torch.distributions.Beta(self.alpha, self.alpha).sample(
            (B, 1, 1, 1)).to(x.device)
        mu_mix = mu * lam + mu_shuffled * (1 - lam)
        sigma_mix = sigma * lam + sigma_shuffled * (1 - lam)
        x_norm = (x - mu) / sigma
        x_mixed = x_norm * sigma_mix + mu_mix
        return x_mixed