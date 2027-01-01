"""Smoke tests for PretrainTrainer convergence, memmap dataset, and checkpoint round-trip."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from pocket_pretrain.config import ExperimentConfig, ModelConfig, TrainConfig
from pocket_pretrain.data import (
    MemmapTokenDataset,
    StructuredMarkovTokenDataset,
    write_memmap_shard,
)
from pocket_pretrain.model import PocketForCausalLM
from pocket_pretrain.trainer import PretrainTrainer


def test_trainer_loss_convergence_and_checkpoint(tmp_path: Path) -> None:
    cfg = ExperimentConfig(
        model=ModelConfig(
            vocab_size=128,
            dim=64,
            n_layers=4,
            n_heads=4,
            n_kv_heads=2,
            intermediate_size=128,
            hybrid_attn_interval=4,
            max_seq_len=64,
        ),
        train=TrainConfig(
            micro_batch_size=4,
            grad_accum_steps=1,
            seq_len=32,
            max_steps=20,
            learning_rate=3e-3,
            min_lr=3e-4,
            warmup_steps=3,
            precision="fp32",
            activation_checkpointing=True,
        ),
    )
    dataset = StructuredMarkovTokenDataset(vocab_size=128, seq_len=32, num_samples=64, seed=11)
    model = PocketForCausalLM(cfg.model)
    trainer = PretrainTrainer(cfg=cfg, model=model, dataset=dataset)

    telemetry_file = tmp_path / "metrics.jsonl"
    history = trainer.train(max_steps=20, telemetry_path=telemetry_file)

    assert len(history) == 20
    assert telemetry_file.exists()
    assert history[-1].loss < history[0].loss
    assert history[-1].tokens_per_sec > 0.0

    ckpt_path = trainer.save_checkpoint(tmp_path / "step_20.pt", step=20)
    loaded = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    assert loaded["step"] == 20
    assert "model_state_dict" in loaded


def test_memmap_token_dataset_roundtrip(tmp_path: Path) -> None:
    tokens = np.arange(0, 512, dtype=np.uint16)
    shard = write_memmap_shard(tmp_path / "train.bin", tokens)
    ds = MemmapTokenDataset(shard, seq_len=64)
    assert len(ds) == 8
    x, y = ds[3]
    assert x.shape == (64,)
    assert torch.equal(x, y)
    assert int(x[0].item()) == 192
