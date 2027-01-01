"""Unit tests for Qwen4-Hybrid (Gated DeltaNet + QK-Norm Gated GQA) architecture and FLOPs math."""

from __future__ import annotations

from pathlib import Path

import torch

from pocket_pretrain.config import ExperimentConfig, ModelConfig
from pocket_pretrain.model import GatedDeltaNetBlock, GatedGQAAttention, PocketForCausalLM
from pocket_pretrain.profiler import compute_flops_per_token


def test_qwen4_hybrid_layer_schedule_and_forward_causality() -> None:
    cfg = ModelConfig(
        vocab_size=512,
        dim=64,
        n_layers=4,
        n_heads=4,
        n_kv_heads=2,
        intermediate_size=128,
        hybrid_attn_interval=4,
        max_seq_len=64,
    )
    model = PocketForCausalLM(cfg).eval()
    summary = model.layer_type_summary()
    assert summary == {"gated_deltanet_layers": 3, "gated_gqa_layers": 1}
    assert isinstance(model.layers[0].attn, GatedDeltaNetBlock)
    assert isinstance(model.layers[1].attn, GatedDeltaNetBlock)
    assert isinstance(model.layers[2].attn, GatedDeltaNetBlock)
    assert isinstance(model.layers[3].attn, GatedGQAAttention)

    # Verify strict autoregressive causality across the hybrid DeltaNet + GQA stack:
    # mutating future tokens at t >= 8 must NOT alter logits at positions t < 8!
    x1 = torch.randint(0, cfg.vocab_size, (2, 16))
    x2 = x1.clone()
    x2[:, 8:] = (x2[:, 8:] + 7) % cfg.vocab_size

    with torch.no_grad():
        logits1, loss1 = model(x1, labels=x1)
        logits2, _ = model(x2, labels=x2)

    assert logits1.shape == (2, 16, cfg.vocab_size)
    assert loss1 is not None and torch.isfinite(loss1)
    assert torch.allclose(logits1[:, :8, :], logits2[:, :8, :], atol=1e-5)
    assert not torch.allclose(logits1[:, 8:, :], logits2[:, 8:, :], atol=1e-4)


def test_qwen4_200m_config_parameter_budget_and_linear_deltanet_scaling() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    cfg = ExperimentConfig.from_yaml(repo_root / "configs" / "qwen4_200m_fsdp.yaml")

    with torch.device("meta"):
        model = PocketForCausalLM(cfg.model)

    dedup_params = model.num_parameters()
    # Verify flagship config sits cleanly in the ~200M parameter class (195M - 215M)
    assert 195_000_000 <= dedup_params <= 215_000_000

    # Because 75% of layers are O(T) Gated DeltaNet, doubling seq_len increases per-token FLOPs
    # by 4x LESS than a pure quadratic full-attention Transformer
    flops_2k = compute_flops_per_token(cfg.model, seq_len=2048)
    flops_4k = compute_flops_per_token(cfg.model, seq_len=4096)
    pure_attn_cfg = ModelConfig(**{**cfg.model.__dict__, "hybrid_attn_interval": 1})
    pure_2k = compute_flops_per_token(pure_attn_cfg, seq_len=2048)
    pure_4k = compute_flops_per_token(pure_attn_cfg, seq_len=4096)

    assert (flops_4k - flops_2k) * 4 == (pure_4k - pure_2k)
