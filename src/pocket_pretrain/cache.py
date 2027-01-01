"""Hybrid inference cache pairing O(1) Gated DeltaNet states with sparse GQA KV-caches."""

from __future__ import annotations

import torch

from pocket_pretrain.config import ModelConfig


class HybridInferenceCache:
    """Stores recurrent matrix states for Gated DeltaNet layers and KV tensors only for GQA layers.

    Because 75% of layers in the Qwen4-style 3:1 hybrid stack maintain fixed-size associative
    states S_t in R^{H x d_h x d_h} plus a short causal conv buffer, inference cache VRAM grows
    dramatically slower with context length than a pure softmax-attention Transformer.
    """

    def __init__(
        self,
        cfg: ModelConfig,
        batch_size: int = 1,
        max_seq_len: int | None = None,
        dtype: torch.dtype = torch.float16,
        device: torch.device | str = "cpu",
    ) -> None:
        self.cfg = cfg
        self.batch_size = batch_size
        self.max_seq_len = max_seq_len if max_seq_len is not None else cfg.max_seq_len
        self.dtype = dtype
        self.device = torch.device(device)

        self.deltanet_states: dict[int, torch.Tensor] = {}
        self.conv_states: dict[int, torch.Tensor] = {}
        self.kv_cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

        inner_dim = cfg.n_heads * cfg.head_dim
        conv_hist_len = max(0, cfg.conv_kernel_size - 1)

        for layer_idx in range(cfg.n_layers):
            if cfg.is_full_attention_layer(layer_idx):
                shape = (batch_size, cfg.n_kv_heads, self.max_seq_len, cfg.head_dim)
                self.kv_cache[layer_idx] = (
                    torch.zeros(shape, dtype=dtype, device=self.device),
                    torch.zeros(shape, dtype=dtype, device=self.device),
                )
            else:
                self.deltanet_states[layer_idx] = torch.zeros(
                    (batch_size, cfg.n_heads, cfg.head_dim, cfg.head_dim),
                    dtype=dtype,
                    device=self.device,
                )
                self.conv_states[layer_idx] = torch.zeros(
                    (batch_size, conv_hist_len, 3 * inner_dim),
                    dtype=dtype,
                    device=self.device,
                )

    def update_gqa(
        self,
        layer_idx: int,
        k_step: torch.Tensor,
        v_step: torch.Tensor,
        pos: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Write step K/V tensors of shape (B, n_kv_heads, T_new, head_dim) starting at pos."""
        if layer_idx not in self.kv_cache:
            raise ValueError(f"Layer {layer_idx} is a Gated DeltaNet layer, not full GQA")
        k_buf, v_buf = self.kv_cache[layer_idx]
        t_new = k_step.size(2)
        end = pos + t_new
        if end > self.max_seq_len:
            raise ValueError(f"Cache overflow: end={end} exceeds max_seq_len={self.max_seq_len}")
        k_buf[:, :, pos:end, :].copy_(k_step.to(k_buf.dtype))
        v_buf[:, :, pos:end, :].copy_(v_step.to(v_buf.dtype))
        return k_buf[:, :, :end, :], v_buf[:, :, :end, :]

    def deltanet_state_bytes(self) -> int:
        total = 0
        for tensor in self.deltanet_states.values():
            total += tensor.numel() * tensor.element_size()
        for tensor in self.conv_states.values():
            total += tensor.numel() * tensor.element_size()
        return total

    def gqa_kv_bytes(self) -> int:
        total = 0
        for k_buf, v_buf in self.kv_cache.values():
            total += k_buf.numel() * k_buf.element_size()
            total += v_buf.numel() * v_buf.element_size()
        return total

    def memory_bytes(self) -> int:
        return self.deltanet_state_bytes() + self.gqa_kv_bytes()

    def equivalent_full_mha_kv_bytes(
        self,
        batch_size: int | None = None,
        seq_len: int | None = None,
        dtype_bytes: int = 2,
    ) -> int:
        """Compute KV-cache footprint of a standard pure-attention MHA Transformer baseline."""
        bsz = batch_size if batch_size is not None else self.batch_size
        t_len = seq_len if seq_len is not None else self.max_seq_len
        return 2 * self.cfg.n_layers * bsz * self.cfg.n_heads * t_len * self.cfg.head_dim * dtype_bytes

    def memory_savings_pct(self, seq_len: int) -> float:
        """Percentage VRAM saved versus a full-attention MHA KV-cache at context length seq_len."""
        dtype_bytes = torch.empty((), dtype=self.dtype).element_size()
        baseline = self.equivalent_full_mha_kv_bytes(
            batch_size=self.batch_size, seq_len=seq_len, dtype_bytes=dtype_bytes
        )
        # Active hybrid bytes at seq_len: constant DeltaNet state + sliced GQA KV
        n_full = len(self.kv_cache)
        active_gqa = (
            2 * n_full * self.batch_size * self.cfg.n_kv_heads * seq_len * self.cfg.head_dim * dtype_bytes
        )
        active_total = self.deltanet_state_bytes() + active_gqa
        return 100.0 * (1.0 - (active_total / max(1, baseline)))
