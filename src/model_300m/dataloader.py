"""Zero-copy memmap shard dataloader for Model_300M (.bin shards from data/tokenize_parquet.py).

Supports:
  - Single dataset folder (e.g. `raw_data/` containing `train_*.bin` and `val_*.bin`)
  - Weighted multi-dataset mixing (e.g. FineWeb-Edu 40% / Cosmopedia 15% / Python 35% / FineMath 10%)
  - Deterministic intra-shard sequence shuffling with exact, lightweight checkpoint resume
  - Fixed deterministic validation passes for clean loss curves
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import torch

SHARD_MAGIC = 0x4D333030  # ASCII 'M300'
SHARD_VERSION = 1
HEADER_INTS = 256
HEADER_BYTES = HEADER_INTS * 4  # 1024 bytes


@dataclass(frozen=True)
class ShardInfo:
    path: Path
    num_tokens: int
    vocab_size: int
    eos_token_id: int
    itemsize: int


def inspect_shard(path: Path, max_vocab_size: int | None = None) -> ShardInfo:
    """Validate a .bin shard header and return its metadata."""
    header = np.fromfile(path, dtype="<i4", count=HEADER_INTS)
    if header.size != HEADER_INTS:
        raise ValueError(f"{path}: truncated shard header ({path.stat().st_size} bytes)")

    magic, version, num_tokens, vocab_size, eos_token_id, itemsize = (
        int(header[0]),
        int(header[1]),
        int(header[2]),
        int(header[3]),
        int(header[4]),
        int(header[5]),
    )
    if magic != SHARD_MAGIC:
        raise ValueError(f"{path}: invalid magic 0x{magic:08X} (expected 0x{SHARD_MAGIC:08X})")
    if version != SHARD_VERSION:
        raise ValueError(f"{path}: unsupported shard version {version}")
    if itemsize not in (2, 4):
        raise ValueError(f"{path}: invalid token itemsize {itemsize}")

    expected_bytes = HEADER_BYTES + num_tokens * itemsize
    actual_bytes = path.stat().st_size
    if actual_bytes != expected_bytes:
        raise ValueError(
            f"{path}: file size mismatch (actual={actual_bytes}, expected={expected_bytes})"
        )
    if max_vocab_size is not None and vocab_size > max_vocab_size:
        raise ValueError(
            f"{path}: shard vocab_size={vocab_size} exceeds model vocab_size={max_vocab_size}"
        )

    return ShardInfo(
        path=path,
        num_tokens=num_tokens,
        vocab_size=vocab_size,
        eos_token_id=eos_token_id,
        itemsize=itemsize,
    )


def open_shard_memmap(info: ShardInfo) -> np.memmap:
    dtype = np.dtype("<u2") if info.itemsize == 2 else np.dtype("<u4")
    return np.memmap(
        info.path,
        dtype=dtype,
        mode="r",
        offset=HEADER_BYTES,
        shape=(info.num_tokens,),
    )


def discover_shards(directory: Path, prefix: str, max_vocab_size: int | None = None) -> list[ShardInfo]:
    if not directory.exists():
        raise FileNotFoundError(f"Data directory not found: {directory}")
    paths = sorted(directory.glob(f"{prefix}_*.bin"))
    return [inspect_shard(p, max_vocab_size=max_vocab_size) for p in paths]


class TrainShardStream:
    """Single-dataset training stream with deterministic intra-shard shuffling and exact resume."""

    def __init__(
        self,
        name: str,
        shards: list[ShardInfo],
        seq_len: int,
        seed: int = 42,
    ):
        if not shards:
            raise ValueError(f"Dataset '{name}': no training shards found.")
        self.name = name
        self.shards = shards
        self.seq_len = int(seq_len)
        self.seed = int(seed)
        self.total_tokens = sum(s.num_tokens for s in shards)

        for s in shards:
            if s.num_tokens < self.seq_len + 1:
                raise ValueError(
                    f"{s.path}: too small ({s.num_tokens} tokens) for seq_len={self.seq_len}"
                )

        self.epoch = 0
        self.shard_pos = 0
        self.seq_cursor = 0

        self._shard_order: list[int] = []
        self._active_mmap: np.memmap | None = None
        self._active_perm: np.ndarray | None = None
        self._load_epoch_order()
        self._open_active_shard()

    def _load_epoch_order(self) -> None:
        rng = np.random.default_rng(self.seed + self.epoch * 1_000_003)
        self._shard_order = rng.permutation(len(self.shards)).tolist()

    def _open_active_shard(self) -> None:
        shard_idx = self._shard_order[self.shard_pos]
        info = self.shards[shard_idx]
        self._active_mmap = open_shard_memmap(info)
        num_seqs = (info.num_tokens - 1) // self.seq_len
        rng = np.random.default_rng(
            self.seed + self.epoch * 1_000_003 + shard_idx * 9_973 + 17
        )
        self._active_perm = rng.permutation(num_seqs)

    def _advance_shard(self) -> None:
        self.shard_pos += 1
        self.seq_cursor = 0
        if self.shard_pos >= len(self.shards):
            self.epoch += 1
            self.shard_pos = 0
            self._load_epoch_order()
        self._open_active_shard()

    def next_batch(self, batch_size: int, pin_memory: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (x, y) int64 tensors of shape (batch_size, seq_len)."""
        buf = np.empty((batch_size, self.seq_len + 1), dtype=np.int64)
        filled = 0

        while filled < batch_size:
            assert self._active_mmap is not None and self._active_perm is not None
            remaining_in_shard = len(self._active_perm) - self.seq_cursor
            if remaining_in_shard <= 0:
                self._advance_shard()
                continue

            take = min(batch_size - filled, remaining_in_shard)
            seq_ids = self._active_perm[self.seq_cursor : self.seq_cursor + take]
            self.seq_cursor += take

            starts = seq_ids * self.seq_len
            for i, start in enumerate(starts):
                buf[filled + i] = self._active_mmap[start : start + self.seq_len + 1]
            filled += take

        t = torch.from_numpy(buf)
        if pin_memory:
            t = t.pin_memory()
        return t[:, :-1], t[:, 1:]

    def state_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "epoch": self.epoch,
            "shard_pos": self.shard_pos,
            "seq_cursor": self.seq_cursor,
            "num_shards": len(self.shards),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.epoch = int(state["epoch"])
        self.shard_pos = int(state["shard_pos"]) % len(self.shards)
        self.seq_cursor = int(state["seq_cursor"])
        self._load_epoch_order()
        self._open_active_shard()


class MixedTrainLoader:
    """Weighted multi-dataset (or single-dataset) training loader with exact resume."""

    def __init__(
        self,
        streams: list[TrainShardStream],
        weights: list[float],
        batch_size: int,
        seed: int = 42,
        pin_memory: bool = False,
    ):
        if not streams or len(streams) != len(weights):
            raise ValueError("streams and weights must be non-empty and same length")
        w = np.asarray(weights, dtype=np.float64)
        if np.any(w <= 0):
            raise ValueError(f"All dataset weights must be > 0, got {weights}")
        self.streams = streams
        self.probs = w / w.sum()
        self.batch_size = int(batch_size)
        self.pin_memory = bool(pin_memory)
        self.rng = np.random.default_rng(seed + 777)
        self.total_tokens = sum(s.total_tokens for s in streams)

    def next_batch(self) -> tuple[torch.Tensor, torch.Tensor]:
        if len(self.streams) == 1:
            return self.streams[0].next_batch(self.batch_size, pin_memory=self.pin_memory)
        idx = int(self.rng.choice(len(self.streams), p=self.probs))
        return self.streams[idx].next_batch(self.batch_size, pin_memory=self.pin_memory)

    def state_dict(self) -> dict[str, Any]:
        return {
            "rng_state": self.rng.bit_generator.state,
            "streams": [s.state_dict() for s in self.streams],
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.rng.bit_generator.state = state["rng_state"]
        saved_streams = {s["name"]: s for s in state["streams"]}
        for stream in self.streams:
            if stream.name in saved_streams:
                stream.load_state_dict(saved_streams[stream.name])


class ValidationLoader:
    """Deterministic sequential validation loader over val_*.bin shards."""

    def __init__(
        self,
        name: str,
        shards: list[ShardInfo],
        seq_len: int,
        batch_size: int,
        pin_memory: bool = False,
    ):
        self.name = name
        self.shards = shards
        self.seq_len = int(seq_len)
        self.batch_size = int(batch_size)
        self.pin_memory = bool(pin_memory)
        self.total_tokens = sum(s.num_tokens for s in shards)
        self.max_batches = sum(
            (s.num_tokens - 1) // self.seq_len for s in shards
        ) // self.batch_size

    def iter_batches(self, max_steps: int) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        """Yield up to `max_steps` deterministic (x, y) validation batches from token 0."""
        yielded = 0
        for info in self.shards:
            if yielded >= max_steps:
                break
            mm = open_shard_memmap(info)
            num_seqs = (info.num_tokens - 1) // self.seq_len
            n_full_batches = num_seqs // self.batch_size
            for b in range(n_full_batches):
                if yielded >= max_steps:
                    break
                base = b * self.batch_size * self.seq_len
                # Contiguous slice of (B * seq_len + 1) tokens -> zero-loop reshape!
                chunk = np.empty((self.batch_size, self.seq_len + 1), dtype=np.int64)
                for i in range(self.batch_size):
                    s = base + i * self.seq_len
                    chunk[i] = mm[s : s + self.seq_len + 1]
                t = torch.from_numpy(chunk)
                if self.pin_memory:
                    t = t.pin_memory()
                yield t[:, :-1], t[:, 1:]
                yielded += 1


def build_dataloaders(
    data_dir: str,
    dataset_weights: dict[str, float],
    seq_len: int,
    batch_size: int,
    vocab_size: int,
    seed: int = 42,
    pin_memory: bool = False,
) -> tuple[MixedTrainLoader, dict[str, ValidationLoader]]:
    """Build training and validation loaders from either `dataset_weights` or `data_dir`."""
    sources = (
        [(Path(d), float(w)) for d, w in dataset_weights.items()]
        if dataset_weights
        else [(Path(data_dir), 1.0)]
    )

    train_streams: list[TrainShardStream] = []
    stream_weights: list[float] = []
    val_loaders: dict[str, ValidationLoader] = {}

    for idx, (folder, weight) in enumerate(sources):
        name = folder.name or f"dataset_{idx}"
        train_shards = discover_shards(folder, "train", max_vocab_size=vocab_size)
        if not train_shards:
            raise FileNotFoundError(f"No train_*.bin shards found in {folder}")
        train_streams.append(
            TrainShardStream(
                name=name,
                shards=train_shards,
                seq_len=seq_len,
                seed=seed + idx * 10_007,
            )
        )
        stream_weights.append(weight)

        val_shards = discover_shards(folder, "val", max_vocab_size=vocab_size)
        if val_shards:
            val_loaders[name] = ValidationLoader(
                name=name,
                shards=val_shards,
                seq_len=seq_len,
                batch_size=batch_size,
                pin_memory=pin_memory,
            )

    train_loader = MixedTrainLoader(
        streams=train_streams,
        weights=stream_weights,
        batch_size=batch_size,
        seed=seed,
        pin_memory=pin_memory,
    )
    return train_loader, val_loaders
