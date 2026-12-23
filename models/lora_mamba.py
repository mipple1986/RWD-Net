"""
LoRA (Low-Rank Adaptation) for U-PEN Mamba backbone. 修复版。

关键修复：
  1. LoRALinear 的 alpha 默认取 2*rank，使 scaling = alpha/rank = 2.0
     （原版 alpha=1.0 / rank=4 => scaling=0.25，把 LoRA 表达力压死）。
  2. 注入遍历所有 nn.Linear（含 Mamba 内部 in_proj/out_proj/dt_proj，它们本身就是
     nn.Linear，named_modules 会命中），只跳过 nn.MultiheadAttention 的 out_proj。
     —— 因此无需改动 backbone，SSM 核心天然被覆盖。
  3. 只冻结 backbone，保留 LoRA / SSE / CFE / 输出头可训练。
"""
import torch
import torch.nn as nn
import math


class LoRALinear(nn.Module):
    """LoRA-augmented linear layer. Wraps a frozen nn.Linear, adds W + scaling*(B@A)."""
    def __init__(self, original_linear: nn.Linear, rank: int = 4,
                 alpha: float = None):
        super().__init__()
        self.original_linear = original_linear
        for param in self.original_linear.parameters():
            param.requires_grad = False

        in_features = original_linear.in_features
        out_features = original_linear.out_features

        self.rank = rank
        # [核心修复] alpha=None 时自动取 2*rank => scaling=2.0
        self.alpha = alpha if alpha is not None else rank * 2
        self.scaling = self.alpha / self.rank

        device = original_linear.weight.device
        dtype = original_linear.weight.dtype

        self.lora_A = nn.Parameter(
            torch.zeros(rank, in_features, device=device, dtype=dtype))
        self.lora_B = nn.Parameter(
            torch.zeros(out_features, rank, device=device, dtype=dtype))

        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

    # ---- attribute proxies ----
    @property
    def weight(self):
        return self.original_linear.weight

    @property
    def bias(self):
        return self.original_linear.bias

    @property
    def in_features(self):
        return self.original_linear.in_features

    @property
    def out_features(self):
        return self.original_linear.out_features

    def forward(self, x):
        original_out = self.original_linear(x)
        lora_out = (x @ self.lora_A.t()) @ self.lora_B.t()
        return original_out + self.scaling * lora_out


def _is_inside_multihead_attention(name: str) -> bool:
    """是否属于 nn.MultiheadAttention 的投影（这些不能包 LoRA）。"""
    lower = name.lower()
    forbidden = ["attn.out_proj", "attention.out_proj",
                 "self_attn.out_proj", "multiheadattention"]
    return any(kw in lower for kw in forbidden)


def inject_lora_to_mamba(model: nn.Module, rank: int = 4, alpha: float = None,
                         target_modules=None, exclude_mha=True,
                         verbose=True):
    """Generic LoRA injection:
    - 注入所有 nn.Linear（含 Mamba 的 in_proj/out_proj/dt_proj），除非被 target_modules 过滤。
    - 默认排除 nn.MultiheadAttention 内部投影。
    """
    lora_count = 0
    skipped_mha = 0
    total_linear = 0

    for name, module in model.named_modules():
        if not isinstance(module, nn.Linear):
            continue
        total_linear += 1

        if exclude_mha and _is_inside_multihead_attention(name):
            skipped_mha += 1
            continue

        if target_modules is not None and \
           not any(t in name for t in target_modules):
            continue

        parent_name = ".".join(name.split(".")[:-1])
        child_name = name.split(".")[-1]
        parent = model.get_submodule(parent_name)
        setattr(parent, child_name,
                LoRALinear(module, rank=rank, alpha=alpha))
        lora_count += 1

        if verbose:
            print(f"  [LoRA] injected: {name} "
                  f"({module.in_features} -> {module.out_features})")

    eff_alpha = alpha if alpha is not None else rank * 2
    print(f"[LoRA] Injected into {lora_count} / {total_linear} linear "
          f"layers (rank={rank}, alpha={eff_alpha}, scaling={eff_alpha / rank:.2f}), "
          f"skipped {skipped_mha} inside MHA")
    return model


def mark_only_lora_and_head_as_trainable(model: nn.Module):
    """冻结除 LoRA / SSE / CFE / 输出头以外的所有参数。"""
    for name, param in model.named_parameters():
        lname = name.lower()
        if "lora_" in lname:
            param.requires_grad = True
        elif any(k in lname for k in ["sse", "cfe"]):
            param.requires_grad = True
        elif "outc" in lname:
            param.requires_grad = True
        else:
            param.requires_grad = False

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"[LoRA] Trainable: {trainable / 1e6:.2f}M / {total / 1e6:.2f}M "
          f"({100 * trainable / total:.2f}%)")
    return model
