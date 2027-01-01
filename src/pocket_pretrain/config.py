"""Typed configuration schemas for Qwen4-Hybrid architecture, FSDP training, and AWQ quantization."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class ModelConfig:
    name: str = "qwen4-hybrid-200m"
    arch: str = "qwen4_hybrid"
    vocab_size: int = 32000
    dim: int = 896
    n_layers: int = 16
    n_heads: int = 14
    n_kv_heads: int = 2
    intermediate_size: int = 2944
    hybrid_attn_interval: int = 4  # 3:1 Gated DeltaNet to Full Gated QK-Norm GQA
    conv_kernel_size: int = 4
    use_qk_norm: bool = True
    zero_centered_norm: bool = True
    max_seq_len: int = 4096
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1000000.0
    dropout: float = 0.0
    tie_word_embeddings: bool = True

    def __post_init__(self) -> None:
        if self.dim % self.n_heads != 0:
            raise ValueError(f"dim ({self.dim}) must be divisible by n_heads ({self.n_heads})")
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError(
                f"n_heads ({self.n_heads}) must be divisible by n_kv_heads ({self.n_kv_heads})"
            )
        if (self.dim // self.n_heads) % 2 != 0:
            raise ValueError("head_dim must be even for Rotary Position Embeddings (RoPE)")
        if self.hybrid_attn_interval < 1:
            raise ValueError("hybrid_attn_interval must be >= 1")

    @property
    def head_dim(self) -> int:
        return self.dim // self.n_heads

    def is_full_attention_layer(self, layer_idx: int) -> bool:
        """Every Nth layer (e.g. 3, 7, 11, 15 for interval=4) uses full Gated QK-Norm GQA."""
        if self.hybrid_attn_interval == 1:
            return True
        return (layer_idx + 1) % self.hybrid_attn_interval == 0


@dataclass
class TrainConfig:
    micro_batch_size: int = 8
    grad_accum_steps: int = 8
    seq_len: int = 2048
    max_steps: int = 1000
    learning_rate: float = 3e-4
    min_lr: float = 3e-5
    warmup_steps: int = 100
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    precision: str = "bf16"  # "bf16" | "fp16" | "fp32"
    activation_checkpointing: bool = True
    fsdp_sharding_strategy: str = "FULL_SHARD"  # "FULL_SHARD" | "HYBRID_SHARD" | "SHARD_GRAD_OP"
    backward_prefetch: str = "BACKWARD_PRE"
    forward_prefetch: bool = True
    limit_all_gathers: bool = True
    hardware_peak_tflops: float = 312.0  # A100 BF16 peak TFLOP/s
    seed: int = 42
    log_interval: int = 10
    checkpoint_dir: str = "checkpoints"


@dataclass
class QuantConfig:
    bits: int = 4
    group_size: int = 128
    awq_alpha: float = 0.5
    calib_samples: int = 64

    def __post_init__(self) -> None:
        if self.bits != 4:
            raise ValueError("Int4AWQLinear currently targets packed 4-bit quantization (bits=4)")
        if self.group_size <= 0 or self.group_size % 2 != 0:
            raise ValueError("group_size must be a positive even integer")


@dataclass
class ExperimentConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    quant: QuantConfig = field(default_factory=QuantConfig)

    @classmethod
    def from_yaml(cls, path: str | Path) -> ExperimentConfig:
        raw: dict[str, Any] = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        return cls(
            model=ModelConfig(**raw.get("model", {})),
            train=TrainConfig(**raw.get("train", {})),
            quant=QuantConfig(**raw.get("quant", {})),
        )
