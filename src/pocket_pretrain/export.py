"""Quantized checkpoint and layer bit-budget manifest exporter."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from torch import nn

from pocket_pretrain.quantize import Int4AWQLinear


def export_quantized_checkpoint(model: nn.Module, out_dir: str | Path) -> Path:
    """Persist packed 4-bit model weights alongside a JSON layer bit-budget manifest."""
    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)

    int4_layers: list[dict[str, object]] = []
    total_bytes = 0
    seen: set[int] = set()

    for tensor in list(model.parameters()) + list(model.buffers()):
        ptr = tensor.data_ptr()
        if ptr in seen:
            continue
        seen.add(ptr)
        total_bytes += tensor.numel() * tensor.element_size()

    for name, module in model.named_modules():
        if isinstance(module, Int4AWQLinear):
            int4_layers.append(
                {
                    "name": name,
                    "in_features": module.in_features,
                    "out_features": module.out_features,
                    "group_size": module.group_size,
                    "qweight_packed_shape": list(module.qweight_packed.shape),
                }
            )

    state_path = target / "quant_state.pt"
    torch.save(model.state_dict(), state_path)

    manifest = {
        "total_bytes": total_bytes,
        "total_mb": round(total_bytes / (1024 * 1024), 4),
        "int4_layers": len(int4_layers),
        "state_file": state_path.name,
        "layers": int4_layers,
    }
    manifest_path = target / "quant_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest_path
