"""Unit tests for HybridInferenceCache O(1) DeltaNet state scaling and KV-cache savings."""

from __future__ import annotations

import torch

from pocket_pretrain.cache import HybridInferenceCache
from pocket_pretrain.config import ModelConfig


def test_deltanet_state_is_constant_and_saves_over_85_pct_kv_vram() -> None:
    cfg = ModelConfig(
        vocab_size=32000,
        dim=896,
        n_layers=16,
        n_heads=14,
        n_kv_heads=2,
        intermediate_size=2752,
        hybrid_attn_interval=4,
        max_seq_len=8192,
    )
    cache_short = HybridInferenceCache(cfg, batch_size=1, max_seq_len=512)
    cache_long = HybridInferenceCache(cfg, batch_size=1, max_seq_len=8192)

    # 75% of layers are Gated DeltaNet -> recurrent state bytes stay strictly O(1)
    assert cache_short.deltanet_state_bytes() == cache_long.deltanet_state_bytes()
    assert len(cache_long.deltanet_states) == 12
    assert len(cache_long.kv_cache) == 4

    # Verify KV update writes cleanly into full-attention layer 3
    k_step = torch.ones((1, cfg.n_kv_heads, 4, cfg.head_dim))
    v_step = torch.full((1, cfg.n_kv_heads, 4, cfg.head_dim), 2.0)
    k_out, v_out = cache_short.update_gqa(layer_idx=3, k_step=k_step, v_step=v_step, pos=2)
    assert k_out.shape == (1, cfg.n_kv_heads, 6, cfg.head_dim)
    assert torch.all(k_out[:, :, 2:6, :] == 1.0)
    assert torch.all(v_out[:, :, 2:6, :] == 2.0)

    # 3:1 DeltaNet + 14:2 GQA cuts inference cache VRAM by >85% at 4096-token context
    assert cache_long.memory_savings_pct(seq_len=4096) > 85.0
