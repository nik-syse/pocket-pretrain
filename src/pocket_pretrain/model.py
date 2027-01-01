"""Qwen4-Next 3:1 Hybrid Architecture: Gated DeltaNet + Zero-Centered QK-Norm Gated GQA + SwiGLU.

Implements the modern Qwen3.5 / Qwen4 hybrid decoder stack:
- Zero-Centered RMSNorm ((1 + w) parameterization so weight decay regularizes norm scale to 1.0)
- 3:1 Hybrid Token Mixing:
    * 3x Gated DeltaNet linear recurrent memory blocks (causal depthwise conv1d + L2-normalized
      input-gated delta rule state update S_t = alpha_t * S_{t-1} + beta_t * (v_t - S_{t-1} k_t) k_t^T)
    * 1x Gated Grouped-Query Attention (GQA) block with per-head QK-Norm, high-theta RoPE (1e6),
      and sigmoid output gating to eliminate attention sinks and outlier activation spikes.
- SwiGLU feed-forward network with gated residual stream scaling.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from pocket_pretrain.config import ModelConfig


class ZeroCenteredRMSNorm(nn.Module):
    """Qwen3.5/Qwen4 Zero-Centered RMSNorm: y = rmsnorm(x) * (1 + weight), weight init to 0."""

    def __init__(self, dim: int, eps: float = 1e-6, zero_centered: bool = True) -> None:
        super().__init__()
        self.eps = eps
        self.zero_centered = zero_centered
        init = torch.zeros(dim) if zero_centered else torch.ones(dim)
        self.weight = nn.Parameter(init)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        normed = x.float() * torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
        scale = (1.0 + self.weight) if self.zero_centered else self.weight
        return normed.type_as(x) * scale


def precompute_rope_cache(
    seq_len: int,
    head_dim: int,
    theta: float = 1000000.0,
    device: torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute cosine and sine tables for high-base Rotary Position Embeddings."""
    freqs = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    positions = torch.arange(seq_len, device=device).float()
    angles = torch.outer(positions, freqs)
    return torch.cos(angles), torch.sin(angles)


def apply_rotary_emb(
    xq: torch.Tensor,
    xk: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply RoPE rotations to query and key tensors of shape (B, H, T, D)."""
    seq_len = xq.size(2)
    cos_t = cos[:seq_len].unsqueeze(0).unsqueeze(0)
    sin_t = sin[:seq_len].unsqueeze(0).unsqueeze(0)

    def _rotate(x: torch.Tensor) -> torch.Tensor:
        x_f = x.float()
        x_even = x_f[..., 0::2]
        x_odd = x_f[..., 1::2]
        out_even = x_even * cos_t - x_odd * sin_t
        out_odd = x_even * sin_t + x_odd * cos_t
        return torch.stack((out_even, out_odd), dim=-1).flatten(-2).type_as(x)

    return _rotate(xq), _rotate(xk)


class GatedGQAAttention(nn.Module):
    """Qwen4 Gated Grouped-Query Attention with per-head QK-Norm and sigmoid output gating."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.n_rep = cfg.n_heads // cfg.n_kv_heads
        self.head_dim = cfg.head_dim
        self.dropout = cfg.dropout

        self.q_proj = nn.Linear(cfg.dim, cfg.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.dim, cfg.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.dim, cfg.n_kv_heads * self.head_dim, bias=False)
        self.g_proj = nn.Linear(cfg.dim, cfg.n_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(cfg.n_heads * self.head_dim, cfg.dim, bias=False)

        self.q_norm = (
            ZeroCenteredRMSNorm(self.head_dim, eps=cfg.rms_norm_eps, zero_centered=cfg.zero_centered_norm)
            if cfg.use_qk_norm
            else nn.Identity()
        )
        self.k_norm = (
            ZeroCenteredRMSNorm(self.head_dim, eps=cfg.rms_norm_eps, zero_centered=cfg.zero_centered_norm)
            if cfg.use_qk_norm
            else nn.Identity()
        )

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        q = self.q_norm(self.q_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim)).transpose(1, 2)
        k = self.k_norm(self.k_proj(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim)).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q, k = apply_rotary_emb(q, k, cos, sin)

        if self.n_rep > 1:
            k = k.repeat_interleave(self.n_rep, dim=1)
            v = v.repeat_interleave(self.n_rep, dim=1)

        if q.is_cuda:
            attn_out = F.scaled_dot_product_attention(
                q,
                k,
                v,
                dropout_p=self.dropout if self.training else 0.0,
                is_causal=True,
            )
        else:
            # Explicit math attention on CPU avoids Windows CPU Flash-SDPA backward bugs in dev PyTorch builds
            scale = self.head_dim**-0.5
            scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) * scale
            causal_mask = torch.triu(
                torch.ones((seq_len, seq_len), device=q.device, dtype=torch.bool),
                diagonal=1,
            )
            scores = scores.masked_fill(causal_mask, float("-inf"))
            probs = F.softmax(scores, dim=-1)
            if self.training and self.dropout > 0.0:
                probs = F.dropout(probs, p=self.dropout)
            attn_out = torch.matmul(probs, v.float()).type_as(q)
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, -1)
        # Sigmoid output gate suppresses attention sink spikes (Qwen3.5 / Qwen4)
        gated_out = attn_out * torch.sigmoid(self.g_proj(x))
        return self.o_proj(gated_out)


class CausalDepthwiseConv1d(nn.Module):
    """Zero-transpose short causal depthwise 1D convolution immune to oneDNN grouped-conv bugs."""

    def __init__(self, channels: int, kernel_size: int = 4) -> None:
        super().__init__()
        self.channels = channels
        self.kernel_size = kernel_size
        bound = (kernel_size**-0.5)
        self.weight = nn.Parameter(torch.empty(kernel_size, channels).uniform_(-bound, bound))
        self.bias = nn.Parameter(torch.zeros(channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, C) -> causal left-pad along sequence axis T
        bsz, seq_len, channels = x.shape
        if self.kernel_size > 1:
            pad = x.new_zeros((bsz, self.kernel_size - 1, channels))
            x_pad = torch.cat((pad, x), dim=1)
        else:
            x_pad = x
        acc = self.bias.to(x.dtype).view(1, 1, channels)
        w = self.weight.to(x.dtype)
        for k in range(self.kernel_size):
            offset = self.kernel_size - 1 - k
            acc = acc + x_pad[:, offset : offset + seq_len, :] * w[k].view(1, 1, channels)
        return acc


class GatedDeltaNetBlock(nn.Module):
    """Linear-time O(T) Gated DeltaNet recurrent token mixer (3 of every 4 Qwen4 layers).

    Maintains a fast associative matrix state S_t in R^{H x d_h x d_h} updated via the gated
    delta rule:
        S_t = alpha_t * S_{t-1} + beta_t * (v_t - S_{t-1} k_t) @ k_t^T
        o_t = S_t @ q_t
    """

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.head_dim
        self.inner_dim = cfg.n_heads * self.head_dim
        self.conv_kernel_size = cfg.conv_kernel_size

        self.q_proj = nn.Linear(cfg.dim, self.inner_dim, bias=False)
        self.k_proj = nn.Linear(cfg.dim, self.inner_dim, bias=False)
        self.v_proj = nn.Linear(cfg.dim, self.inner_dim, bias=False)
        self.g_proj = nn.Linear(cfg.dim, self.inner_dim, bias=False)
        # Per-head decay gate (alpha) and delta learning rate (beta); kept divisible by 2 for INT4 packing
        self.alpha_proj = nn.Linear(cfg.dim, self.n_heads, bias=True)
        self.beta_proj = nn.Linear(cfg.dim, self.n_heads, bias=True)
        self.o_proj = nn.Linear(self.inner_dim, cfg.dim, bias=False)

        self.qkv_conv = CausalDepthwiseConv1d(
            channels=3 * self.inner_dim,
            kernel_size=cfg.conv_kernel_size,
        )
        self.out_norm = ZeroCenteredRMSNorm(
            self.head_dim, eps=cfg.rms_norm_eps, zero_centered=cfg.zero_centered_norm
        )

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor | None = None,
        sin: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del cos, sin  # Linear recurrent layers are position-implicit via causal conv + decay state
        bsz, seq_len, _ = x.shape

        qkv = torch.cat((self.q_proj(x), self.k_proj(x), self.v_proj(x)), dim=-1)
        qkv_conv = F.silu(self.qkv_conv(qkv))
        q, k, v = qkv_conv.chunk(3, dim=-1)

        q = F.normalize(q.view(bsz, seq_len, self.n_heads, self.head_dim).float(), p=2.0, dim=-1) * (
            self.head_dim**-0.5
        )
        k = F.normalize(k.view(bsz, seq_len, self.n_heads, self.head_dim).float(), p=2.0, dim=-1)
        v = v.view(bsz, seq_len, self.n_heads, self.head_dim).float()

        # Exponential decay gate in (0, 1) and delta write step size beta in (0, 1)
        alpha = torch.exp(-F.softplus(self.alpha_proj(x).float())).unsqueeze(-1).unsqueeze(-1)
        beta = torch.sigmoid(self.beta_proj(x).float()).unsqueeze(-1)

        state = torch.zeros(
            (bsz, self.n_heads, self.head_dim, self.head_dim),
            dtype=torch.float32,
            device=x.device,
        )
        outputs: list[torch.Tensor] = []

        for t in range(seq_len):
            k_t = k[:, t]  # (B, H, D)
            v_t = v[:, t]  # (B, H, D)
            q_t = q[:, t]  # (B, H, D)

            state = alpha[:, t] * state
            v_pred = torch.einsum("bhvd,bhd->bhv", state, k_t)
            delta = beta[:, t] * (v_t - v_pred)
            state = state + torch.einsum("bhv,bhd->bhvd", delta, k_t)
            o_t = torch.einsum("bhvd,bhd->bhv", state, q_t)
            outputs.append(o_t)

        out = torch.stack(outputs, dim=1)  # (B, T, H, D)
        out = self.out_norm(out.type_as(x)).view(bsz, seq_len, self.inner_dim)
        out = out * F.silu(self.g_proj(x))
        return self.o_proj(out)


class SwiGLUMLP(nn.Module):
    """Gated Linear Unit MLP with SiLU activation (SwiGLU)."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(cfg.dim, cfg.intermediate_size, bias=False)
        self.up_proj = nn.Linear(cfg.dim, cfg.intermediate_size, bias=False)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class TransformerBlock(nn.Module):
    """Qwen4 Hybrid Decoder Block (either GatedDeltaNetBlock or GatedGQAAttention + SwiGLU)."""

    def __init__(self, cfg: ModelConfig, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.is_full_attn = cfg.is_full_attention_layer(layer_idx)
        self.attn_norm = ZeroCenteredRMSNorm(
            cfg.dim, eps=cfg.rms_norm_eps, zero_centered=cfg.zero_centered_norm
        )
        self.attn: nn.Module = (
            GatedGQAAttention(cfg) if self.is_full_attn else GatedDeltaNetBlock(cfg)
        )
        self.mlp_norm = ZeroCenteredRMSNorm(
            cfg.dim, eps=cfg.rms_norm_eps, zero_centered=cfg.zero_centered_norm
        )
        self.mlp = SwiGLUMLP(cfg)
        # Learnable Qwen4 gated residual stream scalars initialized to 1.0
        self.res_attn_scale = nn.Parameter(torch.ones(cfg.dim))
        self.res_mlp_scale = nn.Parameter(torch.ones(cfg.dim))

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = x + self.res_attn_scale * self.attn(self.attn_norm(x), cos, sin)
        x = x + self.res_mlp_scale * self.mlp(self.mlp_norm(x))
        return x


class PocketForCausalLM(nn.Module):
    """Qwen4-Hybrid causal language model engineered for FSDP pre-training and 4-bit AWQ export."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.activation_checkpointing = False

        self.tok_embeddings = nn.Embedding(cfg.vocab_size, cfg.dim)
        self.layers = nn.ModuleList([TransformerBlock(cfg, idx) for idx in range(cfg.n_layers)])
        self.norm = ZeroCenteredRMSNorm(
            cfg.dim, eps=cfg.rms_norm_eps, zero_centered=cfg.zero_centered_norm
        )
        self.lm_head = nn.Linear(cfg.dim, cfg.vocab_size, bias=False)

        if cfg.tie_word_embeddings:
            self.lm_head.weight = self.tok_embeddings.weight

        cos, sin = precompute_rope_cache(cfg.max_seq_len, cfg.head_dim, theta=cfg.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def layer_type_summary(self) -> dict[str, int]:
        full_attn = sum(1 for layer in self.layers if layer.is_full_attn)  # type: ignore[attr-defined]
        deltanet = len(self.layers) - full_attn
        return {"gated_deltanet_layers": deltanet, "gated_gqa_layers": full_attn}

    def enable_activation_checkpointing(self, enabled: bool = True) -> None:
        self.activation_checkpointing = enabled

    def num_parameters(self, trainable_only: bool = False, non_embedding: bool = False) -> int:
        seen: set[int] = set()
        total = 0
        for name, param in self.named_parameters():
            key = id(param) if param.is_meta else param.data_ptr()
            if key in seen:
                continue
            seen.add(key)
            if trainable_only and not param.requires_grad:
                continue
            if non_embedding and ("tok_embeddings" in name or "lm_head" in name):
                continue
            total += param.numel()
        return total

    def memory_footprint_bytes(self) -> int:
        seen: set[int] = set()
        total = 0
        for tensor in list(self.parameters()) + list(self.buffers()):
            if tensor.data_ptr() in seen:
                continue
            seen.add(tensor.data_ptr())
            total += tensor.numel() * tensor.element_size()
        return total

    def forward(
        self,
        input_ids: torch.Tensor,
        labels: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        _, seq_len = input_ids.shape
        if seq_len > self.rope_cos.size(0):
            cos, sin = precompute_rope_cache(
                seq_len, self.cfg.head_dim, theta=self.cfg.rope_theta, device=input_ids.device
            )
            self.rope_cos = cos
            self.rope_sin = sin

        h = self.tok_embeddings(input_ids)
        for layer in self.layers:
            if self.activation_checkpointing and self.training:
                h = checkpoint(layer, h, self.rope_cos, self.rope_sin, use_reentrant=False)
            else:
                h = layer(h, self.rope_cos, self.rope_sin)

        h = self.norm(h)
        logits = self.lm_head(h)

        loss: torch.Tensor | None = None
        if labels is not None:
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
            )
        return logits, loss
