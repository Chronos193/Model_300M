"""Zero-copy memmap shard dataloader for Model_300M (.bin shards from data/tokenize_parquet.py).

Supports:
  - Exact per-dataset token budgets using ints or K/M/B strings (e.g. "500M", "1.5B", "4B")
  - Separate dataset mixtures for WSD-S warmup+stable phase and decay phase
  - Automatic local-SSD shard staging for Google Drive FUSE paths (eliminates random-seek stalls)
  - Remaining-token quota mixing so every dataset hits its requested token budget closely
  - Deterministic intra-shard sequence shuffling with exact checkpoint resume
  - Fixed deterministic validation passes across all unique dataset folders
"""

from __future__ import annotations

import os
import shutil
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import torch

SHARD_MAGIC = 0x4D333030  # ASCII 'M300'
SHARD_VERSION = 1
HEADER_INTS = 256
HEADER_BYTES = HEADER_INTS * 4  # 1024 bytes


def parse_token_count(value: int | float | str) -> int:
    """Parse a token budget given as int/float or K/M/B string (e.g. '4B', '1.5B', '500M')."""
    if isinstance(value, bool):
        raise ValueError(f"Invalid token count: {value!r}")
    if isinstance(value, (int, float)):
        count = int(value)
    elif isinstance(value, str):
        s = value.strip().replace("_", "").replace(",", "").upper()
        if not s:
            raise ValueError("Token count string cannot be empty.")
        multipliers = {"K": 1_000, "M": 1_000_000, "B": 1_000_000_000}
        if s[-1] in multipliers:
            count = int(round(float(s[:-1]) * multipliers[s[-1]]))
        else:
            count = int(round(float(s)))
    else:
        raise TypeError(f"Unsupported token count type: {type(value).__name__}")

    if count <= 0:
        raise ValueError(f"Token count must be positive, got {value!r} -> {count}")
    return count


def format_tokens(n: int) -> str:
    if n >= 1_000_000_000:
        return f"{n / 1e9:.2f}B"
    if n >= 1_000_000:
        return f"{n / 1e6:.1f}M"
    if n >= 1_000:
        return f"{n / 1e3:.1f}K"
    return str(n)


@dataclass(frozen=True)
class ShardInfo:
    path: Path
    num_tokens: int
    vocab_size: int
    eos_token_id: int
    itemsize: int

    @property
    def expected_bytes(self) -> int:
        return HEADER_BYTES + self.num_tokens * self.itemsize


class ShardStager:
    """Copies shards from slow filesystems (e.g. Google Drive FUSE) to fast local SSD once."""

    def __init__(
        self,
        stage_dir: str | Path | None = None,
        stage_to_local: bool | None = None,
    ):
        self.stage_to_local = stage_to_local
        if stage_dir is not None:
            self.stage_dir = Path(stage_dir)
        elif Path("/content").exists():
            self.stage_dir = Path("/content/tmp_shard_cache")
        else:
            self.stage_dir = Path(tempfile.gettempdir()) / "model_300m_shards"

    def should_stage(self, path: Path) -> bool:
        if self.stage_to_local is True:
            # Avoid copying a file onto itself.
            try:
                return path.resolve().parent != self.stage_dir.resolve()
            except OSError:
                return True
        if self.stage_to_local is False:
            return False
        return str(path).startswith("/content/drive")

    def stage(self, info: ShardInfo, namespace: str) -> tuple[Path, bool]:
        """Return (path_to_mmap, was_staged)."""
        if not self.should_stage(info.path):
            return info.path, False

        self.stage_dir.mkdir(parents=True, exist_ok=True)
        safe_ns = namespace.replace(os.sep, "_").replace("/", "_")
        local_path = self.stage_dir / f"{safe_ns}__{info.path.name}"

        if local_path.exists() and local_path.stat().st_size == info.expected_bytes:
            return local_path, True

        tmp_path = self.stage_dir / f".{local_path.name}.tmp"
        t0 = time.time()
        try:
            with open(info.path, "rb") as src, open(tmp_path, "wb") as dst:
                shutil.copyfileobj(src, dst, length=8 * 1024 * 1024)
                dst.flush()
            os.replace(tmp_path, local_path)
        finally:
            tmp_path.unlink(missing_ok=True)

        mb = info.expected_bytes / (1024 * 1024)
        print(
            f"[STAGE] {safe_ns}/{info.path.name} -> {local_path} ({mb:.1f} MB in {time.time() - t0:.1f}s)",
            flush=True,
        )
        return local_path, True

    @staticmethod
    def release(staged_path: Path | None, was_staged: bool) -> None:
        if was_staged and staged_path is not None:
            staged_path.unlink(missing_ok=True)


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


def open_shard_memmap(info: ShardInfo, local_path: Path | None = None) -> np.memmap:
    dtype = np.dtype("<u2") if info.itemsize == 2 else np.dtype("<u4")
    return np.memmap(
        local_path if local_path is not None else info.path,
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
    """Single-dataset training stream with deterministic intra-shard shuffling, staging & exact resume."""

    def __init__(
        self,
        name: str,
        shards: list[ShardInfo],
        seq_len: int,
        seed: int = 42,
        stager: ShardStager | None = None,
    ):
        if not shards:
            raise ValueError(f"Dataset '{name}': no training shards found.")
        self.name = name
        self.shards = shards
        self.seq_len = int(seq_len)
        self.seed = int(seed)
        self.stager = stager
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
        self._active_staged_path: Path | None = None
        self._active_was_staged: bool = False
        self._load_epoch_order()
        self._open_active_shard()

    def _load_epoch_order(self) -> None:
        rng = np.random.default_rng(self.seed + self.epoch * 1_000_003)
        self._shard_order = rng.permutation(len(self.shards)).tolist()

    def _release_active_shard(self) -> None:
        self._active_mmap = None
        if self._active_was_staged and self._active_staged_path is not None:
            ShardStager.release(self._active_staged_path, True)
        self._active_staged_path = None
        self._active_was_staged = False

    def _open_active_shard(self) -> None:
        prev_staged = self._active_staged_path
        prev_was_staged = self._active_was_staged
        self._active_mmap = None

        shard_idx = self._shard_order[self.shard_pos]
        info = self.shards[shard_idx]

        if self.stager is not None:
            local_path, was_staged = self.stager.stage(info, namespace=self.name)
        else:
            local_path, was_staged = info.path, False

        # Clean up the previous staged shard once we've moved to a new file.
        if prev_was_staged and prev_staged is not None and prev_staged != local_path:
            ShardStager.release(prev_staged, True)

        self._active_staged_path = local_path if was_staged else None
        self._active_was_staged = was_staged
        self._active_mmap = open_shard_memmap(info, local_path=local_path)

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
    """Multi-dataset training loader driven by per-dataset token budgets with exact quota mixing."""

    def __init__(
        self,
        streams: list[TrainShardStream],
        target_tokens: list[int],
        batch_size: int,
        seq_len: int,
        seed: int = 42,
        pin_memory: bool = False,
    ):
        if not streams or len(streams) != len(target_tokens):
            raise ValueError("streams and target_tokens must be non-empty and same length")
        targets = np.asarray(target_tokens, dtype=np.int64)
        if np.any(targets <= 0):
            raise ValueError(f"All dataset token budgets must be > 0, got {target_tokens}")

        self.streams = streams
        self.target_tokens = targets
        self.tokens_consumed = np.zeros(len(streams), dtype=np.int64)
        self.base_probs = targets.astype(np.float64) / targets.sum()
        self.batch_size = int(batch_size)
        self.seq_len = int(seq_len)
        self.tokens_per_batch = self.batch_size * self.seq_len
        self.pin_memory = bool(pin_memory)
        self.rng = np.random.default_rng(seed + 777)
        self.total_tokens = sum(s.total_tokens for s in streams)
        self.target_total_tokens = int(targets.sum())

    def next_batch(self) -> tuple[torch.Tensor, torch.Tensor]:
        if len(self.streams) == 1:
            self.tokens_consumed[0] += self.tokens_per_batch
            return self.streams[0].next_batch(self.batch_size, pin_memory=self.pin_memory)

        remaining = np.maximum(0, self.target_tokens - self.tokens_consumed)
        rem_sum = int(remaining.sum())
        if rem_sum > 0:
            probs = remaining.astype(np.float64) / rem_sum
        else:
            probs = self.base_probs

        idx = int(self.rng.choice(len(self.streams), p=probs))
        self.tokens_consumed[idx] += self.tokens_per_batch
        return self.streams[idx].next_batch(self.batch_size, pin_memory=self.pin_memory)

    def summary(self) -> str:
        parts = []
        for s, tgt in zip(self.streams, self.target_tokens):
            pct = 100.0 * int(tgt) / max(self.target_total_tokens, 1)
            parts.append(f"{s.name}={format_tokens(int(tgt))} ({pct:.1f}%)")
        return ", ".join(parts)

    def state_dict(self) -> dict[str, Any]:
        return {
            "rng_state": self.rng.bit_generator.state,
            "tokens_consumed": self.tokens_consumed.tolist(),
            "streams": [s.state_dict() for s in self.streams],
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.rng.bit_generator.state = state["rng_state"]
        saved_streams = {s["name"]: s for s in state["streams"]}
        for stream in self.streams:
            if stream.name in saved_streams:
                stream.load_state_dict(saved_streams[stream.name])
        if "tokens_consumed" in state and len(state["tokens_consumed"]) == len(self.streams):
            self.tokens_consumed = np.asarray(state["tokens_consumed"], dtype=np.int64)


class ValidationLoader:
    """Deterministic sequential validation loader over val_*.bin shards (cached locally when staged)."""

    def __init__(
        self,
        name: str,
        shards: list[ShardInfo],
        seq_len: int,
        batch_size: int,
        pin_memory: bool = False,
        stager: ShardStager | None = None,
    ):
        self.name = name
        self.shards = shards
        self.seq_len = int(seq_len)
        self.batch_size = int(batch_size)
        self.pin_memory = bool(pin_memory)
        self.stager = stager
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
            local_path = (
                self.stager.stage(info, namespace=f"val_{self.name}")[0]
                if self.stager is not None
                else info.path
            )
            mm = open_shard_memmap(info, local_path=local_path)
            num_seqs = (info.num_tokens - 1) // self.seq_len
            n_full_batches = num_seqs // self.batch_size
            for b in range(n_full_batches):
                if yielded >= max_steps:
                    break
                base = b * self.batch_size * self.seq_len
                chunk = np.empty((self.batch_size, self.seq_len + 1), dtype=np.int64)
                for i in range(self.batch_size):
                    s = base + i * self.seq_len
                    chunk[i] = mm[s : s + self.seq_len + 1]
                t = torch.from_numpy(chunk)
                if self.pin_memory:
                    t = t.pin_memory()
                yield t[:, :-1], t[:, 1:]
                yielded += 1


def _unique_dataset_name(folder: Path, used: set[str], fallback: str) -> str:
    base = folder.name or fallback
    name = base
    suffix = 2
    while name in used:
        name = f"{base}_{suffix}"
        suffix += 1
    used.add(name)
    return name


def _build_phase_loader(
    *,
    phase_name: str,
    dataset_tokens: dict[str, int | str],
    seq_len: int,
    batch_size: int,
    vocab_size: int,
    seed: int,
    pin_memory: bool,
    stager: ShardStager,
    val_loaders: dict[str, ValidationLoader],
    seen_val_dirs: dict[Path, str],
    used_names: set[str],
) -> MixedTrainLoader:
    streams: list[TrainShardStream] = []
    targets: list[int] = []

    for idx, (folder_str, raw_budget) in enumerate(dataset_tokens.items()):
        folder = Path(folder_str)
        target_tok = parse_token_count(raw_budget)
        key = folder.resolve()
        if key in seen_val_dirs:
            name = seen_val_dirs[key]
        else:
            name = _unique_dataset_name(folder, used_names, fallback=f"{phase_name}_{idx}")
            seen_val_dirs[key] = name

        train_shards = discover_shards(folder, "train", max_vocab_size=vocab_size)
        if not train_shards:
            raise FileNotFoundError(f"No train_*.bin shards found in {folder}")

        available = sum(s.num_tokens for s in train_shards)
        if target_tok > available:
            epochs_needed = target_tok / max(available, 1)
            print(
                f"[DATA NOTE] {phase_name}/{name}: target={format_tokens(target_tok)} > "
                f"available={format_tokens(available)} ({epochs_needed:.2f} epochs; will loop shards).",
                flush=True,
            )

        streams.append(
            TrainShardStream(
                name=name,
                shards=train_shards,
                seq_len=seq_len,
                seed=seed + idx * 10_007,
                stager=stager,
            )
        )
        targets.append(target_tok)

        if name not in val_loaders:
            val_shards = discover_shards(folder, "val", max_vocab_size=vocab_size)
            if val_shards:
                val_loaders[name] = ValidationLoader(
                    name=name,
                    shards=val_shards,
                    seq_len=seq_len,
                    batch_size=batch_size,
                    pin_memory=pin_memory,
                    stager=stager,
                )

    return MixedTrainLoader(
        streams=streams,
        target_tokens=targets,
        batch_size=batch_size,
        seq_len=seq_len,
        seed=seed,
        pin_memory=pin_memory,
    )


def build_dataloaders(
    *,
    stable_datasets: dict[str, int | str],
    decay_datasets: dict[str, int | str] | None = None,
    data_dir: str = "raw_data",
    seq_len: int,
    batch_size: int,
    vocab_size: int,
    seed: int = 42,
    pin_memory: bool = False,
    stage_to_local: bool | None = None,
    stage_dir: str | Path | None = None,
) -> tuple[MixedTrainLoader, MixedTrainLoader | None, dict[str, ValidationLoader]]:
    """Build warmup+stable loader, optional decay loader, and deduplicated val loaders."""
    stager = ShardStager(stage_dir=stage_dir, stage_to_local=stage_to_local)
    val_loaders: dict[str, ValidationLoader] = {}
    seen_val_dirs: dict[Path, str] = {}
    used_names: set[str] = set()

    if stable_datasets:
        stable_spec = stable_datasets
    else:
        fallback_dir = Path(data_dir)
        fallback_shards = discover_shards(fallback_dir, "train", max_vocab_size=vocab_size)
        if not fallback_shards:
            raise FileNotFoundError(f"No train_*.bin shards found in {fallback_dir}")
        stable_spec = {data_dir: sum(s.num_tokens for s in fallback_shards)}

    stable_loader = _build_phase_loader(
        phase_name="stable",
        dataset_tokens=stable_spec,
        seq_len=seq_len,
        batch_size=batch_size,
        vocab_size=vocab_size,
        seed=seed,
        pin_memory=pin_memory,
        stager=stager,
        val_loaders=val_loaders,
        seen_val_dirs=seen_val_dirs,
        used_names=used_names,
    )

    decay_loader: MixedTrainLoader | None = None
    if decay_datasets:
        decay_loader = _build_phase_loader(
            phase_name="decay",
            dataset_tokens=decay_datasets,
            seq_len=seq_len,
            batch_size=batch_size,
            vocab_size=vocab_size,
            seed=seed + 500_009,
            pin_memory=pin_memory,
            stager=stager,
            val_loaders=val_loaders,
            seen_val_dirs=seen_val_dirs,
            used_names=used_names,
        )

    return stable_loader, decay_loader, val_loaders
