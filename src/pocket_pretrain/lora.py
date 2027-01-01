"""Low-Rank Adaptation (PEFT/LoRA) injection and zero-overhead inference weight merging."""

from __future__ import annotations

import math
from collections.abc import Iterable

import torch
import torch.nn.functional as F
from torch import nn


class LinearWithLoRA(nn.Module):
    """Wraps a frozen nn.Linear layer with trainable low-rank matrices A and B."""

    def __init__(
        self,
        base_linear: nn.Linear,
        r: int = 16,
        alpha: float = 32.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if r <= 0:
            raise ValueError("LoRA rank r must be strictly positive")

        self.in_features = base_linear.in_features
        self.out_features = base_linear.out_features
        self.r = r
        self.alpha = alpha
        self.scaling = alpha / r

        self.base = base_linear
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)

        dtype = base_linear.weight.dtype
        device = base_linear.weight.device
        self.lora_A = nn.Parameter(torch.empty((r, self.in_features), dtype=dtype, device=device))
        self.lora_B = nn.Parameter(torch.zeros((self.out_features, r), dtype=dtype, device=device))
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        lora_delta = F.linear(F.linear(self.dropout(x), self.lora_A), self.lora_B) * self.scaling
        return base_out + lora_delta

    @torch.no_grad()
    def merge_to_linear(self) -> nn.Linear:
        """Fold (B @ A) * scaling directly into base weights for zero-latency inference."""
        merged = nn.Linear(
            self.in_features,
            self.out_features,
            bias=self.base.bias is not None,
            device=self.base.weight.device,
            dtype=self.base.weight.dtype,
        )
        delta_w = (self.lora_B.float() @ self.lora_A.float()) * self.scaling
        merged.weight.copy_((self.base.weight.float() + delta_w).to(self.base.weight.dtype))
        if self.base.bias is not None and merged.bias is not None:
            merged.bias.copy_(self.base.bias)
        return merged


def apply_lora(
    model: nn.Module,
    r: int = 16,
    alpha: float = 32.0,
    dropout: float = 0.0,
    target_modules: Iterable[str] = (
        "q_proj",
        "k_proj",
        "v_proj",
        "g_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ),
) -> int:
    """Freeze base model parameters and inject LoRA adapters into matching Linear layers.

    Returns the number of adapted Linear layers.
    """
    targets = set(target_modules)
    for param in model.parameters():
        param.requires_grad_(False)

    replaced = 0
    for parent in model.modules():
        for child_name, child in list(parent.named_children()):
            if child_name in targets and isinstance(child, nn.Linear):
                setattr(
                    parent,
                    child_name,
                    LinearWithLoRA(child, r=r, alpha=alpha, dropout=dropout),
                )
                replaced += 1
    return replaced


@torch.no_grad()
def merge_lora(model: nn.Module) -> int:
    """Merge all LinearWithLoRA modules back into standard nn.Linear layers in-place."""
    merged_count = 0
    for parent in model.modules():
        for child_name, child in list(parent.named_children()):
            if isinstance(child, LinearWithLoRA):
                setattr(parent, child_name, child.merge_to_linear())
                merged_count += 1
    return merged_count
