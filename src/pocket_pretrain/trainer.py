"""Distributed pre-training loop with cosine LR warmup, AMP, gradient accumulation, and checkpointing."""

from __future__ import annotations

import json
import math
from contextlib import nullcontext
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, DistributedSampler

from pocket_pretrain.config import ExperimentConfig
from pocket_pretrain.distributed import DistributedContext, wrap_model_fsdp
from pocket_pretrain.model import PocketForCausalLM
from pocket_pretrain.profiler import MFUProfiler, StepMetrics


def cosine_lr_schedule(
    step: int,
    max_steps: int,
    max_lr: float,
    min_lr: float,
    warmup_steps: int,
) -> float:
    """Linear warmup followed by cosine decay down to min_lr."""
    if step < warmup_steps:
        return max_lr * float(step + 1) / float(max(1, warmup_steps))
    if step >= max_steps:
        return min_lr
    progress = float(step - warmup_steps) / float(max(1, max_steps - warmup_steps))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + cosine * (max_lr - min_lr)


class PretrainTrainer:
    """Orchestrates FSDP/single-worker training, gradient clipping, MFU telemetry, and checkpoints."""

    def __init__(
        self,
        cfg: ExperimentConfig,
        model: PocketForCausalLM,
        dataset: Dataset[tuple[torch.Tensor, torch.Tensor]],
        ctx: DistributedContext | None = None,
    ) -> None:
        self.cfg = cfg
        self.ctx = ctx or DistributedContext()
        torch.manual_seed(cfg.train.seed + self.ctx.rank)

        model.enable_activation_checkpointing(cfg.train.activation_checkpointing)
        self.raw_model = model
        self.model = wrap_model_fsdp(model, cfg.train, self.ctx)

        sampler = (
            DistributedSampler(dataset, num_replicas=self.ctx.world_size, rank=self.ctx.rank)
            if self.ctx.is_distributed
            else None
        )
        self.loader = DataLoader(
            dataset,
            batch_size=cfg.train.micro_batch_size,
            shuffle=(sampler is None),
            sampler=sampler,
            drop_last=True,
        )

        decay_params = [p for p in self.model.parameters() if p.requires_grad and p.dim() >= 2]
        nodecay_params = [p for p in self.model.parameters() if p.requires_grad and p.dim() < 2]
        self.optimizer = torch.optim.AdamW(
            [
                {"params": decay_params, "weight_decay": cfg.train.weight_decay},
                {"params": nodecay_params, "weight_decay": 0.0},
            ],
            lr=cfg.train.learning_rate,
            betas=(0.9, 0.95),
            eps=1e-8,
        )

        use_cuda_amp = self.ctx.device.type == "cuda" and cfg.train.precision in ("fp16", "bf16")
        self.amp_dtype = torch.bfloat16 if cfg.train.precision == "bf16" else torch.float16
        self.use_amp = use_cuda_amp
        self.scaler = torch.amp.GradScaler("cuda", enabled=(use_cuda_amp and cfg.train.precision == "fp16"))

        self.profiler = MFUProfiler(
            model=self.raw_model,
            seq_len=cfg.train.seq_len,
            hardware_peak_tflops=cfg.train.hardware_peak_tflops,
            world_size=self.ctx.world_size,
        )

    def train(self, max_steps: int | None = None, telemetry_path: str | Path | None = None) -> list[StepMetrics]:
        total_steps = max_steps if max_steps is not None else self.cfg.train.max_steps
        accum = self.cfg.train.grad_accum_steps
        history: list[StepMetrics] = []
        data_iter = iter(self.loader)

        self.model.train()
        for step in range(total_steps):
            lr = cosine_lr_schedule(
                step=step,
                max_steps=total_steps,
                max_lr=self.cfg.train.learning_rate,
                min_lr=self.cfg.train.min_lr,
                warmup_steps=self.cfg.train.warmup_steps,
            )
            for group in self.optimizer.param_groups:
                group["lr"] = lr

            self.optimizer.zero_grad(set_to_none=True)
            self.profiler.start_step()

            accum_loss = 0.0
            tokens_this_step = 0

            for _ in range(accum):
                try:
                    x, y = next(data_iter)
                except StopIteration:
                    data_iter = iter(self.loader)
                    x, y = next(data_iter)

                x = x.to(self.ctx.device, non_blocking=True)
                y = y.to(self.ctx.device, non_blocking=True)
                tokens_this_step += x.numel() * self.ctx.world_size

                amp_ctx = (
                    torch.autocast(device_type="cuda", dtype=self.amp_dtype)
                    if self.use_amp
                    else nullcontext()
                )
                with amp_ctx:
                    _, loss = self.model(x, labels=y)
                    assert loss is not None
                    scaled_loss = loss / accum

                self.scaler.scale(scaled_loss).backward()
                accum_loss += float(loss.item()) / accum

            if self.cfg.train.grad_clip > 0.0:
                self.scaler.unscale_(self.optimizer)
                nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.train.grad_clip)

            self.scaler.step(self.optimizer)
            self.scaler.update()

            metrics = self.profiler.end_step(
                step=step + 1,
                loss=accum_loss,
                lr=lr,
                tokens_processed=tokens_this_step,
            )
            history.append(metrics)

        if telemetry_path is not None and self.ctx.is_primary:
            out = Path(telemetry_path)
            out.parent.mkdir(parents=True, exist_ok=True)
            with out.open("w", encoding="utf-8") as fh:
                for m in history:
                    fh.write(json.dumps(m.__dict__) + "\n")

        return history

    def save_checkpoint(self, path: str | Path, step: int) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "step": step,
            "model_config": self.cfg.model.__dict__,
            "model_state_dict": self.raw_model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
        }
        torch.save(payload, out)
        return out
