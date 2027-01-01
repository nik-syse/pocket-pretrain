"""PyTorch FSDP sharding policy, mixed precision setup, and NCCL collective tuning utilities."""

from __future__ import annotations

import functools
import os
from dataclasses import dataclass, field

import torch
import torch.distributed as dist
from torch import nn

from pocket_pretrain.config import TrainConfig
from pocket_pretrain.model import TransformerBlock


@dataclass
class DistributedContext:
    rank: int = 0
    local_rank: int = 0
    world_size: int = 1
    is_distributed: bool = False
    device: torch.device = field(default_factory=lambda: torch.device("cpu"))

    @property
    def is_primary(self) -> bool:
        return self.rank == 0


def recommended_nccl_env(interconnect: str = "infiniband") -> dict[str, str]:
    """Return battle-tested NCCL collective tuning environment flags for multi-node A100 clusters."""
    env = {
        "TORCH_NCCL_ASYNC_ERROR_HANDLING": "1",
        "NCCL_ALGO": "Ring,Tree",
        "NCCL_PROTO": "Simple",
        "NCCL_MIN_NCHANNELS": "8",
        "NCCL_BUFFSIZE": "8388608",
        "CUDA_DEVICE_MAX_CONNECTIONS": "1",
    }
    if interconnect == "infiniband":
        env.update(
            {
                "NCCL_IB_DISABLE": "0",
                "NCCL_IB_GID_INDEX": "3",
                "NCCL_NET_GDR_LEVEL": "5",
            }
        )
    else:
        env["NCCL_IB_DISABLE"] = "1"
    return env


def init_distributed() -> DistributedContext:
    """Initialize torch.distributed if launched under torchrun/Ray, else fall back to single worker."""
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))

    if world_size > 1 and not dist.is_initialized():
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
        dist.init_process_group(backend=backend, rank=rank, world_size=world_size)

    if torch.cuda.is_available():
        device = torch.device(f"cuda:{local_rank}")
    else:
        device = torch.device("cpu")

    return DistributedContext(
        rank=rank,
        local_rank=local_rank,
        world_size=world_size,
        is_distributed=world_size > 1,
        device=device,
    )


def cleanup_distributed() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def wrap_model_fsdp(model: nn.Module, train_cfg: TrainConfig, ctx: DistributedContext) -> nn.Module:
    """Wrap TransformerBlocks in PyTorch FSDP when running distributed on CUDA."""
    model = model.to(ctx.device)
    if not ctx.is_distributed or not torch.cuda.is_available():
        return model

    from torch.distributed.fsdp import (
        BackwardPrefetch,
        MixedPrecision,
        ShardingStrategy,
    )
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
    from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy

    strategy_map = {
        "FULL_SHARD": ShardingStrategy.FULL_SHARD,
        "HYBRID_SHARD": ShardingStrategy.HYBRID_SHARD,
        "SHARD_GRAD_OP": ShardingStrategy.SHARD_GRAD_OP,
    }
    prefetch_map = {
        "BACKWARD_PRE": BackwardPrefetch.BACKWARD_PRE,
        "BACKWARD_POST": BackwardPrefetch.BACKWARD_POST,
    }

    if train_cfg.precision == "bf16":
        mp_dtype = torch.bfloat16
    elif train_cfg.precision == "fp16":
        mp_dtype = torch.float16
    else:
        mp_dtype = torch.float32

    mixed_precision = MixedPrecision(
        param_dtype=mp_dtype,
        reduce_dtype=mp_dtype,
        buffer_dtype=mp_dtype,
    )

    auto_wrap = functools.partial(
        transformer_auto_wrap_policy,
        transformer_layer_cls={TransformerBlock},
    )

    return FSDP(
        model,
        auto_wrap_policy=auto_wrap,
        mixed_precision=mixed_precision,
        sharding_strategy=strategy_map.get(
            train_cfg.fsdp_sharding_strategy, ShardingStrategy.FULL_SHARD
        ),
        backward_prefetch=prefetch_map.get(
            train_cfg.backward_prefetch, BackwardPrefetch.BACKWARD_PRE
        ),
        forward_prefetch=train_cfg.forward_prefetch,
        limit_all_gathers=train_cfg.limit_all_gathers,
        device_id=ctx.device,
        use_orig_params=True,
    )
