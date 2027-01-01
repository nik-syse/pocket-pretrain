"""Unit tests for quantized AWQ checkpoint and JSON layer bit-budget manifest export."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from pocket_pretrain.config import ModelConfig
from pocket_pretrain.export import export_quantized_checkpoint
from pocket_pretrain.model import PocketForCausalLM
from pocket_pretrain.quantize import quantize_model_awq


def test_export_quantized_checkpoint_writes_manifest_and_weights(tmp_path: Path) -> None:
    torch.manual_seed(5)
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
    calib = torch.randint(0, cfg.vocab_size, (4, 16))
    q_model = quantize_model_awq(model, calibration_inputs=calib, group_size=32)

    manifest_path = export_quantized_checkpoint(q_model, tmp_path / "exported_awq")
    assert manifest_path.exists()
    state_path = manifest_path.parent / "quant_state.pt"
    assert state_path.exists()

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["int4_layers"] > 0
    assert manifest["total_bytes"] > 0
    assert len(manifest["layers"]) == manifest["int4_layers"]
