"""Unit tests for deterministic greedy and top-p nucleus autoregressive token generation."""

from __future__ import annotations

import torch

from pocket_pretrain.config import ModelConfig
from pocket_pretrain.generate import generate_tokens
from pocket_pretrain.model import PocketForCausalLM


def test_greedy_generation_determinism_and_bounds() -> None:
    torch.manual_seed(17)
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
    model = PocketForCausalLM(cfg).eval()
    prompt = torch.randint(0, cfg.vocab_size, (2, 8))

    out_a = generate_tokens(model, prompt, max_new_tokens=10, temperature=0.0, top_p=1.0)
    out_b = generate_tokens(model, prompt, max_new_tokens=10, temperature=0.0, top_p=1.0)

    assert out_a.shape == (2, 18)
    assert torch.equal(out_a[:, :8], prompt)
    assert torch.equal(out_a, out_b)
    assert int(out_a.min().item()) >= 0
    assert int(out_a.max().item()) < cfg.vocab_size


def test_top_p_nucleus_generation_respects_context_crop() -> None:
    torch.manual_seed(23)
    cfg = ModelConfig(
        vocab_size=128,
        dim=64,
        n_layers=4,
        n_heads=4,
        n_kv_heads=2,
        intermediate_size=128,
        hybrid_attn_interval=4,
        max_seq_len=16,
    )
    model = PocketForCausalLM(cfg).eval()
    prompt = torch.randint(0, cfg.vocab_size, (1, 14))

    out = generate_tokens(model, prompt, max_new_tokens=6, temperature=0.8, top_p=0.9)
    assert out.shape == (1, 20)
    assert int(out.min().item()) >= 0
    assert int(out.max().item()) < cfg.vocab_size
