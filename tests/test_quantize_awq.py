"""Unit tests for bit-packed 2xINT4 storage and Activation-Aware Weight Quantization (AWQ)."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from pocket_pretrain.config import ModelConfig
from pocket_pretrain.model import PocketForCausalLM
from pocket_pretrain.quantize import (
    Int4AWQLinear,
    evaluate_quantization_fidelity,
    pack_int4_to_uint8,
    quantize_model_awq,
    unpack_uint8_to_int4,
)


def test_uint8_int4_bit_packing_roundtrip() -> None:
    q = torch.randint(0, 16, (32, 128), dtype=torch.uint8)
    packed = pack_int4_to_uint8(q)
    assert packed.dtype == torch.uint8
    assert packed.shape == (32, 64)
    unpacked = unpack_uint8_to_int4(packed)
    assert torch.equal(q, unpacked)


def test_awq_salient_scaling_beats_naive_rtn_on_outlier_channels() -> None:
    torch.manual_seed(123)
    linear = nn.Linear(128, 64, bias=False)
    nn.init.normal_(linear.weight, std=0.05)

    # Inject heavy-tailed activation outlier channels (100x magnitude on 4 salient channels),
    # mirroring emergent outlier features in LLMs that motivate Lin et al. (AWQ)
    acts = torch.randn(256, 128) * 0.2
    acts[:, [3, 19, 64, 111]] *= 80.0

    rtn_layer = Int4AWQLinear.from_linear(
        linear, group_size=64, calib_activations=acts, alpha_grid=(0.0,)
    )
    awq_layer = Int4AWQLinear.from_linear(
        linear, group_size=64, calib_activations=acts, alpha_grid=(0.0, 0.25, 0.5, 0.75, 1.0)
    )

    with torch.no_grad():
        ref = linear(acts)
        mse_rtn = F.mse_loss(rtn_layer(acts), ref).item()
        mse_awq = F.mse_loss(awq_layer(acts), ref).item()

    assert mse_awq < mse_rtn * 0.5, f"Expected AWQ MSE ({mse_awq:.6f}) << RTN MSE ({mse_rtn:.6f})"


def test_full_qwen4_hybrid_awq_vram_savings_and_fidelity() -> None:
    torch.manual_seed(99)
    cfg = ModelConfig(
        vocab_size=512,
        dim=256,
        n_layers=8,
        n_heads=4,
        n_kv_heads=2,
        intermediate_size=768,
        hybrid_attn_interval=4,
        max_seq_len=64,
    )
    model = PocketForCausalLM(cfg).eval()
    calib = torch.randint(0, cfg.vocab_size, (12, 32))
    eval_ids = torch.randint(0, cfg.vocab_size, (4, 32))

    q_model = quantize_model_awq(model, calibration_inputs=calib, group_size=64)
    report = evaluate_quantization_fidelity(model, q_model, eval_ids)

    assert report.linear_weight_reduction_pct >= 70.0
    assert report.vram_reduction_pct >= 62.0
    assert report.accuracy_retention_pct >= 98.0
