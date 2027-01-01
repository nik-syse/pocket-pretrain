"""Analytical FLOPs accounting and Model FLOPs Utilization (MFU) profiling for Qwen4-Hybrid models."""

from __future__ import annotations

import time
from dataclasses import dataclass

import torch

from pocket_pretrain.config import ModelConfig
from pocket_pretrain.model import PocketForCausalLM


def compute_flops_per_token(cfg: ModelConfig, seq_len: int) -> int:
    """Compute exact forward + backward training FLOPs per token for the 3:1 Qwen4 Hybrid stack.

    Accounts separately for:
    - Gated QK-Norm GQA layers: dense projections (q, k, v, g, o) + quadratic O(T) attention FLOPs/tok
    - Gated DeltaNet layers: dense projections (q, k, v, g, alpha, beta, o) + causal depthwise conv1d
      + linear-time O(H * head_dim^2) associative delta state updates (independent of sequence length!)
    - SwiGLU MLP + vocabulary head dense projections (6 FLOPs/param across fwd+bwd).
    """
    head_dim = cfg.head_dim
    inner_dim = cfg.n_heads * head_dim
    mlp_params = 3 * cfg.dim * cfg.intermediate_size

    n_full_attn = sum(1 for i in range(cfg.n_layers) if cfg.is_full_attention_layer(i))
    n_deltanet = cfg.n_layers - n_full_attn

    # 1. Full Gated GQA layer FLOPs/token
    gqa_dense_params = (
        2 * (cfg.dim * inner_dim)  # q_proj + g_proj
        + 2 * (cfg.dim * (cfg.n_kv_heads * head_dim))  # k_proj + v_proj
        + (inner_dim * cfg.dim)  # o_proj
        + mlp_params
    )
    gqa_flops = 6 * gqa_dense_params + (12 * cfg.n_heads * head_dim * seq_len)

    # 2. Gated DeltaNet linear recurrent layer FLOPs/token
    deltanet_dense_params = (
        4 * (cfg.dim * inner_dim)  # q_proj, k_proj, v_proj, g_proj
        + 2 * (cfg.dim * cfg.n_heads)  # alpha_proj, beta_proj
        + (inner_dim * cfg.dim)  # o_proj
        + mlp_params
    )
    conv_flops = 6 * (3 * inner_dim * cfg.conv_kernel_size)
    # State update (decay + v_pred + rank-1 delta outer product + query readout): ~8 * H * D^2 fwd -> 24x fwd+bwd
    delta_state_flops = 24 * cfg.n_heads * (head_dim**2)
    deltanet_flops = 6 * deltanet_dense_params + conv_flops + delta_state_flops

    vocab_head_flops = 6 * (cfg.vocab_size * cfg.dim)
    return (n_full_attn * gqa_flops) + (n_deltanet * deltanet_flops) + vocab_head_flops


@dataclass
class StepMetrics:
    step: int
    loss: float
    lr: float
    step_time_ms: float
    tokens_per_sec: float
    achieved_tflops: float
    mfu_pct: float
    peak_mem_mb: float


class MFUProfiler:
    """Tracks per-step throughput, achieved TFLOP/s, MFU percentage, and CUDA memory high-water mark."""

    def __init__(
        self,
        model: PocketForCausalLM,
        seq_len: int,
        hardware_peak_tflops: float = 312.0,
        world_size: int = 1,
    ) -> None:
        self.cfg = model.cfg
        self.seq_len = seq_len
        self.hardware_peak_tflops = hardware_peak_tflops
        self.world_size = max(1, world_size)
        self.flops_per_token = compute_flops_per_token(self.cfg, seq_len)
        self._t0: float = 0.0
        self._use_cuda = torch.cuda.is_available()

    def start_step(self) -> None:
        if self._use_cuda:
            torch.cuda.synchronize()
        self._t0 = time.perf_counter()

    def end_step(
        self,
        step: int,
        loss: float,
        lr: float,
        tokens_processed: int,
    ) -> StepMetrics:
        if self._use_cuda:
            torch.cuda.synchronize()
            peak_mem_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
        else:
            peak_mem_mb = 0.0

        elapsed = max(1e-9, time.perf_counter() - self._t0)
        tokens_per_sec = tokens_processed / elapsed
        total_flops = self.flops_per_token * tokens_processed
        achieved_tflops = (total_flops / elapsed) / 1e12
        cluster_peak_tflops = self.hardware_peak_tflops * self.world_size
        mfu_pct = 100.0 * (achieved_tflops / cluster_peak_tflops)

        return StepMetrics(
            step=step,
            loss=loss,
            lr=lr,
            step_time_ms=elapsed * 1000.0,
            tokens_per_sec=tokens_per_sec,
            achieved_tflops=achieved_tflops,
            mfu_pct=mfu_pct,
            peak_mem_mb=peak_mem_mb,
        )
