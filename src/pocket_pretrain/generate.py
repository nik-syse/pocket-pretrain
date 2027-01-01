"""Autoregressive token generation with deterministic greedy decoding and top-p nucleus sampling."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from pocket_pretrain.model import PocketForCausalLM


@torch.no_grad()
def generate_tokens(
    model: PocketForCausalLM,
    prompt_ids: torch.Tensor,
    max_new_tokens: int = 32,
    temperature: float = 0.8,
    top_p: float = 0.9,
) -> torch.Tensor:
    """Autoregressively sample tokens from a PocketForCausalLM model.

    When temperature <= 0.0, performs deterministic greedy argmax decoding. Otherwise applies
    temperature scaling and sorted cumulative-probability nucleus (top-p) filtering.
    """
    if max_new_tokens < 0:
        raise ValueError(f"max_new_tokens must be >= 0, got {max_new_tokens}")
    if not (0.0 < top_p <= 1.0):
        raise ValueError(f"top_p must be in (0, 1], got {top_p}")

    was_training = model.training
    model.eval()
    try:
        seq = prompt_ids.clone()
        max_seq_len = model.cfg.max_seq_len

        for _ in range(max_new_tokens):
            context = seq[:, -max_seq_len:] if seq.size(1) > max_seq_len else seq
            logits, _ = model(context)
            next_logits = logits[:, -1, :].float()

            if temperature <= 0.0:
                next_token = torch.argmax(next_logits, dim=-1, keepdim=True)
            else:
                scaled_logits = next_logits / temperature
                if top_p < 1.0:
                    sorted_logits, sorted_indices = torch.sort(
                        scaled_logits, descending=True, dim=-1
                    )
                    sorted_probs = F.softmax(sorted_logits, dim=-1)
                    cumulative_probs = torch.cumsum(sorted_probs, dim=-1)

                    # Shift mask right so the token pushing cumulative mass over top_p is kept
                    remove_mask = cumulative_probs > top_p
                    remove_mask[..., 1:] = remove_mask[..., :-1].clone()
                    remove_mask[..., 0] = False

                    sorted_logits = sorted_logits.masked_fill(remove_mask, float("-inf"))
                    filtered_logits = torch.full_like(scaled_logits, float("-inf"))
                    filtered_logits.scatter_(dim=-1, index=sorted_indices, src=sorted_logits)
                    scaled_logits = filtered_logits

                probs = F.softmax(scaled_logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)

            seq = torch.cat((seq, next_token), dim=1)

        return seq
    finally:
        if was_training:
            model.train()
