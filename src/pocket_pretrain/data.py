"""Zero-copy memory-mapped uint16 token shard loader and structured synthetic stream generator."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


class MemmapTokenDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Memory-mapped pre-tokenized uint16 binary shard dataset for streaming distributed workers."""

    def __init__(self, bin_path: str | Path, seq_len: int) -> None:
        self.bin_path = Path(bin_path)
        self.seq_len = seq_len
        self._tokens = np.memmap(self.bin_path, dtype=np.uint16, mode="r")
        self.num_samples = max(0, len(self._tokens) // seq_len)

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        start = idx * self.seq_len
        chunk = np.asarray(self._tokens[start : start + self.seq_len], dtype=np.int64)
        tokens = torch.from_numpy(chunk.copy())
        return tokens, tokens


class StructuredMarkovTokenDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Deterministic structured token corpus for reproducible convergence tests and AWQ calibration."""

    def __init__(
        self,
        vocab_size: int,
        seq_len: int,
        num_samples: int = 512,
        seed: int = 42,
    ) -> None:
        rng = np.random.default_rng(seed)
        # Construct repeatable motif transitions so cross-entropy measurably converges during smoke runs
        num_motifs = min(64, max(8, vocab_size // 16))
        motifs = rng.integers(0, vocab_size, size=(num_motifs, 16), dtype=np.int64)
        choices = rng.integers(0, num_motifs, size=(num_samples, (seq_len // 16) + 2))
        stream = motifs[choices].reshape(num_samples, -1)[:, :seq_len]
        self.data = torch.from_numpy(stream.copy())

    def __len__(self) -> int:
        return self.data.size(0)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        row = self.data[idx]
        return row, row


def write_memmap_shard(path: str | Path, tokens: np.ndarray) -> Path:
    """Serialize uint16 token IDs to a flat binary shard on disk."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(tokens, dtype=np.uint16)
    mm = np.memmap(out, dtype=np.uint16, mode="w+", shape=arr.shape)
    mm[:] = arr[:]
    mm.flush()
    return out
