"""
自动加权损失模块（Kendall Uncertainty Weighting）。

L_total = Σ [ (1/(2σ_i²)) · L_i + log(σ_i) ]

修复：
  - warmup 期 target_weights 是 Python float，不能用 .item()
"""
import torch
import torch.nn as nn
import math


class AutoWeightedLoss(nn.Module):
    def __init__(self, loss_names, target_weights,
                 reg_weight=0.01,
                 weight_min=0.05,
                 weight_max=10.0,
                 warmup_epochs=5):
        super().__init__()
        assert len(loss_names) == len(target_weights)
        self.loss_names = list(loss_names)
        self.target_weights = list(target_weights)
        self.reg_weight = reg_weight
        self.weight_min = weight_min
        self.weight_max = weight_max
        self.warmup_epochs = warmup_epochs

        init_log_sigma = torch.tensor(
            [-0.5 * math.log(2.0 * max(w, 1e-6)) for w in target_weights],
            dtype=torch.float32)
        self.log_sigma = nn.Parameter(init_log_sigma)

    def get_weights(self):
        sigma_sq = torch.exp(2 * self.log_sigma)
        w = 1.0 / (2.0 * sigma_sq)
        return torch.clamp(w, self.weight_min, self.weight_max)

    def forward(self, loss_dict, epoch=None):
        device = next(iter(loss_dict.values())).device

        if epoch is not None and epoch <= self.warmup_epochs:
            weights = torch.tensor(self.target_weights, device=device)
            total = torch.tensor(0.0, device=device)
            for i, name in enumerate(self.loss_names):
                if name in loss_dict:
                    total = total + weights[i] * loss_dict[name]
            info = {}
            for n, w in zip(self.loss_names, self.target_weights):
                info[f"w_{n}"] = float(w) if not isinstance(w, torch.Tensor) \
                    else float(w.item())
            return total, info

        log_sigma = self.log_sigma.to(device)
        sigma_sq = torch.exp(2 * log_sigma)
        w = torch.clamp(1.0 / (2.0 * sigma_sq), self.weight_min, self.weight_max)

        total = torch.tensor(0.0, device=device)
        for i, name in enumerate(self.loss_names):
            if name in loss_dict:
                total = total + w[i] * loss_dict[name]
        total = total + torch.sum(log_sigma)

        init_log_sigma = torch.tensor(
            [-0.5 * math.log(2.0 * max(tw, 1e-6))
             for tw in self.target_weights], device=device)
        reg = self.reg_weight * torch.sum((log_sigma - init_log_sigma) ** 2)
        total = total + reg

        info = {}
        for i, n in enumerate(self.loss_names):
            if n in loss_dict:
                info[f"w_{n}"] = w[i].item()
                info[f"sigma_{n}"] = torch.exp(log_sigma[i]).item()
        return total, info