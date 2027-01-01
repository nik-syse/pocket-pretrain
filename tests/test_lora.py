"""Unit tests for PEFT/LoRA injection, parameter freezing, and exact inference merging."""

from __future__ import annotations

import torch

from pocket_pretrain.config import ModelConfig
from pocket_pretrain.lora import LinearWithLoRA, apply_lora, merge_lora
from pocket_pretrain.model import PocketForCausalLM


def test_lora_injection_and_exact_weight_merge() -> None:
    torch.manual_seed(7)
    cfg = ModelConfig(
        vocab_size=256,
        dim=64,
        n_layers=4,
        n_heads=4,
        n_kv_heads=2,
        intermediate_size=128,
        hybrid_attn_interval=4,
        max_seq_len=32,
    )
    model = PocketForCausalLM(cfg)
    total_before = model.num_parameters(trainable_only=True)

    replaced = apply_lora(model, r=8, alpha=16.0, dropout=0.0)
    assert replaced > 0

    trainable_after = model.num_parameters(trainable_only=True)
    assert 0 < trainable_after < total_before * 0.25

    # Perturb LoRA B weights (initialized to zero) so adapter produces a non-trivial delta
    for mod in model.modules():
        if isinstance(mod, LinearWithLoRA):
            torch.nn.init.normal_(mod.lora_B, std=0.05)

    model.eval()
    x = torch.randint(0, cfg.vocab_size, (2, 16))
    with torch.no_grad():
        unmerged_logits, _ = model(x)
        merged_count = merge_lora(model)
        merged_logits, _ = model(x)

    assert merged_count == replaced
    assert not any(isinstance(m, LinearWithLoRA) for m in model.modules())
    assert torch.allclose(unmerged_logits, merged_logits, atol=1e-5)
