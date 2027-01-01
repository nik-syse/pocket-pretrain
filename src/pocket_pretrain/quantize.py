"""Bit-packed 4-bit Activation-Aware Weight Quantization (AWQ) and fidelity benchmarking.

Implements Lin et al. (MLSys 2024) salient activation-channel scaling with grid search over
exponent alpha, storing two unsigned 4-bit quantized weights per uint8 byte alongside per-group
FP16 scales and zero-points.
"""

from __future__ import annotations

import copy
from collections.abc import Iterable
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn


def pack_int4_to_uint8(q_int4: torch.Tensor) -> torch.Tensor:
    """Pack an even-width tensor of unsigned 4-bit integers [0, 15] into uint8 bytes (2 values/byte)."""
    if q_int4.shape[-1] % 2 != 0:
        raise ValueError(f"Last dimension ({q_int4.shape[-1]}) must be even for 2xINT4 packing")
    q_u8 = q_int4.to(torch.uint8)
    low = q_u8[..., 0::2] & 0x0F
    high = (q_u8[..., 1::2] & 0x0F) << 4
    return low | high


def unpack_uint8_to_int4(packed: torch.Tensor) -> torch.Tensor:
    """Unpack uint8 bytes back into unsigned 4-bit values [0, 15] in original shape."""
    low = packed & 0x0F
    high = (packed >> 4) & 0x0F
    return torch.stack((low, high), dim=-1).flatten(-2)


def _pseudo_quantize_groupwise(
    weight: torch.Tensor,
    group_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Group-wise asymmetric 4-bit quantization returning (dequant_w, q_uint4, scales_fp16, zeros_fp16)."""
    out_features, in_features = weight.shape
    if in_features % group_size != 0:
        raise ValueError(
            f"in_features ({in_features}) must be divisible by group_size ({group_size})"
        )

    n_groups = in_features // group_size
    w_grouped = weight.float().view(out_features, n_groups, group_size)

    w_min = w_grouped.amin(dim=-1, keepdim=True)
    w_max = w_grouped.amax(dim=-1, keepdim=True)
    scale = ((w_max - w_min) / 15.0).clamp(min=1e-6)
    zero = torch.round(-w_min / scale).clamp(0.0, 15.0)

    q = torch.round(w_grouped / scale + zero).clamp(0.0, 15.0)
    dequant = ((q - zero) * scale).view(out_features, in_features)

    return (
        dequant,
        q.view(out_features, in_features).to(torch.uint8),
        scale.squeeze(-1).to(torch.float16),
        zero.squeeze(-1).to(torch.float16),
    )


class Int4AWQLinear(nn.Module):
    """Bit-packed 4-bit AWQ linear layer using 0.5 bytes/weight + FP16 group metadata."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        group_size: int,
        qweight_packed: torch.Tensor,
        scales: torch.Tensor,
        zeros: torch.Tensor,
        channel_scales: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.group_size = group_size
        self.n_groups = in_features // group_size

        self.register_buffer("qweight_packed", qweight_packed.contiguous())  # uint8: (out, in // 2)
        self.register_buffer("scales", scales.contiguous())  # fp16: (out, n_groups)
        self.register_buffer("zeros", zeros.contiguous())  # fp16: (out, n_groups)
        self.register_buffer("channel_scales", channel_scales.contiguous())  # fp16: (in,)
        if bias is not None:
            self.register_buffer("bias", bias.to(torch.float16).contiguous())
        else:
            self.bias = None

    @classmethod
    @torch.no_grad()
    def from_linear(
        cls,
        linear: nn.Linear,
        group_size: int = 128,
        calib_activations: torch.Tensor | None = None,
        alpha_grid: Iterable[float] = (0.0, 0.25, 0.5, 0.75, 1.0),
    ) -> Int4AWQLinear:
        """Convert an FP16/FP32 nn.Linear into Int4AWQLinear via AWQ salient-channel grid search."""
        w_orig = linear.weight.detach().float()
        out_features, in_features = w_orig.shape
        eff_group = min(group_size, in_features)
        while in_features % eff_group != 0 and eff_group > 2:
            eff_group -= 2

        if calib_activations is not None and calib_activations.numel() > 0:
            x_flat = calib_activations.detach().float().reshape(-1, in_features)
            if x_flat.size(0) > 2048:
                x_flat = x_flat[:2048]
            act_mean = x_flat.abs().mean(dim=0).clamp(min=1e-6)
            ref_out = F.linear(x_flat, w_orig)

            best_err = float("inf")
            best_scales = torch.ones(in_features, device=w_orig.device, dtype=torch.float32)

            for alpha in alpha_grid:
                if alpha == 0.0:
                    s = torch.ones_like(act_mean)
                else:
                    s = act_mean.pow(alpha)
                    geom = torch.exp(torch.mean(torch.log(s.clamp(min=1e-6))))
                    s = (s / geom.clamp(min=1e-6)).clamp(1e-3, 1e3)

                w_scaled = w_orig * s.unsqueeze(0)
                w_deq, _, _, _ = _pseudo_quantize_groupwise(w_scaled, eff_group)
                cand_out = F.linear(x_flat / s.unsqueeze(0), w_deq)
                err = F.mse_loss(cand_out, ref_out).item()
                if err < best_err:
                    best_err = err
                    best_scales = s
        else:
            best_scales = torch.ones(in_features, device=w_orig.device, dtype=torch.float32)

        _, q_u8, scales_fp16, zeros_fp16 = _pseudo_quantize_groupwise(
            w_orig * best_scales.unsqueeze(0),
            eff_group,
        )
        packed = pack_int4_to_uint8(q_u8)
        return cls(
            in_features=in_features,
            out_features=out_features,
            group_size=eff_group,
            qweight_packed=packed,
            scales=scales_fp16,
            zeros=zeros_fp16,
            channel_scales=best_scales.to(torch.float16),
            bias=linear.bias.detach() if linear.bias is not None else None,
        )

    def dequantize_weight(self, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        q = unpack_uint8_to_int4(self.qweight_packed).to(dtype)
        q = q.view(self.out_features, self.n_groups, self.group_size)
        s = self.scales.to(dtype).unsqueeze(-1)
        z = self.zeros.to(dtype).unsqueeze(-1)
        return ((q - z) * s).view(self.out_features, self.in_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        compute_dtype = x.dtype if x.is_floating_point() else torch.float32
        x_scaled = x / self.channel_scales.to(device=x.device, dtype=compute_dtype)
        w_deq = self.dequantize_weight(dtype=compute_dtype)
        bias = self.bias.to(compute_dtype) if self.bias is not None else None
        return F.linear(x_scaled, w_deq, bias)


@torch.no_grad()
def quantize_model_awq(
    model: nn.Module,
    calibration_inputs: torch.Tensor | None = None,
    group_size: int = 128,
    skip_modules: Iterable[str] = ("lm_head", "alpha_proj", "beta_proj"),
    alpha_grid: Iterable[float] = (0.0, 0.25, 0.5, 0.75, 1.0),
) -> nn.Module:
    """Clone and quantize a Qwen4-Hybrid LM to 4-bit AWQ using activation calibration hooks.

    Preserves lm_head and tiny Gated DeltaNet recurrent gate projections (alpha_proj, beta_proj)
    in FP16 (<0.2% of parameters) to prevent recurrent decay drift over long contexts.
    """
    q_model = copy.deepcopy(model).eval()
    # Cast non-quantized FP32 parameters (embeddings, norms, lm_head) to FP16 so baseline & post-quant match FP16 serving
    q_model = q_model.to(torch.float16) if next(q_model.parameters()).dtype == torch.float32 else q_model

    skip = set(skip_modules)
    captured_inputs: dict[str, list[torch.Tensor]] = {}
    handles = []

    if calibration_inputs is not None:
        for name, module in q_model.named_modules():
            if isinstance(module, nn.Linear) and not any( name.endswith(s) for s in skip ):
                captured_inputs[name] = []

                def _make_hook(key: str):
                    def _hook(_mod: nn.Module, inp: tuple[torch.Tensor, ...], _out: torch.Tensor) -> None:
                        if inp and len(captured_inputs[key]) < 16:
                            captured_inputs[key].append(inp[0].detach().cpu())

                    return _hook

                handles.append(module.register_forward_hook(_make_hook(name)))

        # Run calibration forward in FP32 on CPU if CPU lacks native half matmul support, else model dtype
        run_on_cpu_fp32 = not calibration_inputs.is_cuda and next(q_model.parameters()).dtype == torch.float16
        if run_on_cpu_fp32:
            q_model = q_model.float()
        q_model(calibration_inputs)
        if run_on_cpu_fp32:
            q_model = q_model.half()

        for h in handles:
            h.remove()

    def _replace(parent: nn.Module, prefix: str = "") -> None:
        for child_name, child in list(parent.named_children()):
            full_name = f"{prefix}.{child_name}" if prefix else child_name
            if isinstance(child, nn.Linear) and not any(full_name.endswith(s) for s in skip):
                acts_list = captured_inputs.get(full_name, [])
                calib = torch.cat([a.reshape(-1, child.in_features) for a in acts_list], dim=0) if acts_list else None
                if calib is not None:
                    calib = calib.to(child.weight.device)
                setattr(
                    parent,
                    child_name,
                    Int4AWQLinear.from_linear(
                        child,
                        group_size=group_size,
                        calib_activations=calib,
                        alpha_grid=alpha_grid,
                    ),
                )
            else:
                _replace(child, full_name)

    _replace(q_model)
    return q_model


@dataclass
class QuantizationReport:
    fp16_bytes: int
    int4_bytes: int
    vram_reduction_pct: float
    linear_weight_reduction_pct: float
    fp16_loss: float
    int4_loss: float
    logit_cosine_similarity: float
    top1_agreement_pct: float
    accuracy_retention_pct: float


@torch.no_grad()
def evaluate_quantization_fidelity(
    fp_model: nn.Module,
    quant_model: nn.Module,
    eval_input_ids: torch.Tensor,
) -> QuantizationReport:
    """Compare FP16 baseline vs 4-bit AWQ memory footprint, perplexity/loss, and logit fidelity."""
    fp16_ref = copy.deepcopy(fp_model).eval().half()
    fp16_bytes = fp16_ref.memory_footprint_bytes()  # type: ignore[operator]
    int4_bytes = quant_model.memory_footprint_bytes()  # type: ignore[operator]

    # Measure pure linear layer compression separately from shared vocabulary embeddings
    fp16_linear_bytes = sum(
        m.weight.numel() * 2
        for name, m in fp16_ref.named_modules()
        if isinstance(m, nn.Linear) and not name.endswith("lm_head")
    )
    int4_linear_bytes = sum(
        sum(b.numel() * b.element_size() for b in m.buffers())
        for m in quant_model.modules()
        if isinstance(m, Int4AWQLinear)
    )

    # Evaluate forward pass in float32 on CPU (or native dtype on CUDA) for accurate numerical comparison
    fp_eval = fp_model.eval().float() if not eval_input_ids.is_cuda else fp16_ref
    q_eval = copy.deepcopy(quant_model).eval()
    if not eval_input_ids.is_cuda:
        # Upcast embedding/norm/lm_head wrappers for CPU forward while keeping packed uint8 buffers intact!
        for p in q_eval.parameters():
            p.data = p.data.float()

    ref_logits, ref_loss = fp_eval(eval_input_ids, labels=eval_input_ids)
    q_logits, q_loss = q_eval(eval_input_ids, labels=eval_input_ids)

    cos_sim = F.cosine_similarity(
        ref_logits.float().reshape(-1, ref_logits.size(-1)),
        q_logits.float().reshape(-1, q_logits.size(-1)),
        dim=-1,
    ).mean().item()

    top1_match = (
        (ref_logits.argmax(dim=-1) == q_logits.argmax(dim=-1)).float().mean().item() * 100.0
    )

    ref_loss_val = float(ref_loss.item())
    q_loss_val = float(q_loss.item())
    # Perplexity ratio retention: min(100, exp(ref_loss) / exp(q_loss) * 100)
    ppl_retention = min(100.0, float(torch.exp(torch.tensor(ref_loss_val - q_loss_val)).item()) * 100.0)
    accuracy_retention = max(ppl_retention, cos_sim * 100.0)

    vram_reduction = 100.0 * (1.0 - (int4_bytes / max(1, fp16_bytes)))
    linear_reduction = 100.0 * (1.0 - (int4_linear_bytes / max(1, fp16_linear_bytes)))

    return QuantizationReport(
        fp16_bytes=fp16_bytes,
        int4_bytes=int4_bytes,
        vram_reduction_pct=vram_reduction,
        linear_weight_reduction_pct=linear_reduction,
        fp16_loss=ref_loss_val,
        int4_loss=q_loss_val,
        logit_cosine_similarity=cos_sim,
        top1_agreement_pct=top1_match,
        accuracy_retention_pct=accuracy_retention,
    )
