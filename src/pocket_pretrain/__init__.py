"""pocket-pretrain: Distributed FSDP pre-training, MFU profiling, LoRA, and 4-bit AWQ quantization."""

from pocket_pretrain.cache import HybridInferenceCache
from pocket_pretrain.config import ExperimentConfig, ModelConfig, QuantConfig, TrainConfig
from pocket_pretrain.export import export_quantized_checkpoint
from pocket_pretrain.generate import generate_tokens
from pocket_pretrain.lora import LinearWithLoRA, apply_lora, merge_lora
from pocket_pretrain.model import PocketForCausalLM
from pocket_pretrain.profiler import MFUProfiler, compute_flops_per_token
from pocket_pretrain.quantize import (
    Int4AWQLinear,
    evaluate_quantization_fidelity,
    quantize_model_awq,
)

__version__ = "0.3.1"

__all__ = [
    "ExperimentConfig",
    "HybridInferenceCache",
    "Int4AWQLinear",
    "LinearWithLoRA",
    "MFUProfiler",
    "ModelConfig",
    "PocketForCausalLM",
    "QuantConfig",
    "TrainConfig",
    "apply_lora",
    "compute_flops_per_token",
    "evaluate_quantization_fidelity",
    "export_quantized_checkpoint",
    "generate_tokens",
    "merge_lora",
    "quantize_model_awq",
]
