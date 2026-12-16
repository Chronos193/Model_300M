#!/usr/bin/env python3
"""Standalone, resumable Parquet -> uint16 .bin tokenizer pipeline for Colab CPU + Google Drive.

Designed for Model_300M (vocab_size=49152) using the SmolLM2 tokenizer
(HuggingFaceTB/SmolLM2-135M, 49,152 tokens -> fits in uint16 = 2 bytes/token).

Why this architecture works reliably on Colab CPU + Google Drive:
  1. Downloads ONE parquet file at a time into local Colab SSD (--tmp-dir) and deletes
     it immediately after tokenizing -> never fills Colab's local disk.
  2. Streams parquet rows in small batches via PyArrow (no HF `datasets` Arrow cache).
  3. Tokenizes batches with Rust-backed `AutoTokenizer(..., use_fast=True)`.
  4. Buffers into fixed-size shards on local SSD (default 100M tokens = 200 MB), then
     copies atomically (.tmp -> rename) to Google Drive -> avoids Drive FUSE corruption.
  5. Saves token-exact resume state (`state.json`) on Drive after every committed shard
     so Colab disconnects lose zero progress and never duplicate tokens.
  6. Keeps each dataset in its own folder so you can adjust mixing ratios (e.g. 40/15/35/10)
     dynamically in your training dataloader without ever re-tokenizing.

Quick Colab setup:
    from google.colab import drive
    drive.mount('/content/drive')
    !pip install -q transformers pyarrow huggingface_hub requests tqdm

Example commands for a 10B-token mix (40% FineWeb-Edu, 15% Cosmopedia-v2, 35% Python, 10% FineMath):
    # 1. FineWeb-Edu (4B train + 10M val)
    !python data/tokenize_parquet.py --preset fineweb-edu-10bt \
        --output-dir /content/drive/MyDrive/model_300m_data \
        --max-tokens 4_000_000_000 --val-tokens 10_000_000

    # 2. Cosmopedia-v2 (1.5B train + 10M val)
    !python data/tokenize_parquet.py --preset cosmopedia-v2 \
        --output-dir /content/drive/MyDrive/model_300m_data \
        --max-tokens 1_500_000_000 --val-tokens 10_000_000

    # 3. Stack-Edu Python (3.5B train + 10M val; fetches code via public SWH S3)
    !python data/tokenize_parquet.py --preset stack-edu-python \
        --output-dir /content/drive/MyDrive/model_300m_data \
        --max-tokens 3_500_000_000 --val-tokens 10_000_000

    # 4. FineMath-4plus (1B train + 10M val)
    !python data/tokenize_parquet.py --preset finemath-4plus \
        --output-dir /content/drive/MyDrive/model_300m_data \
        --max-tokens 1_000_000_000 --val-tokens 10_000_000

    # Custom HF Parquet dataset:
    !python data/tokenize_parquet.py \
        --name my_dataset \
        --repo org/dataset-name \
        --glob "data/*.parquet" \
        --text-column text \
        --output-dir /content/drive/MyDrive/model_300m_data \
        --max-tokens 1_000_000_000

    # Verify shards written to Drive:
    !python data/tokenize_parquet.py --verify /content/drive/MyDrive/model_300m_data/fineweb_edu_10bt
"""

from __future__ import annotations

import os

# Must be set before importing `transformers` / `tokenizers` so Rust Rayon threads run cleanly.
os.environ.setdefault("TOKENIZERS_PARALLELISM", "true")

import argparse
import dataclasses
import fnmatch
import gzip
import itertools
import json
import random
import shutil
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Sequence

import numpy as np

# ---------------------------------------------------------------------------
# Binary shard format (1024-byte aligned header + raw uint16/uint32 token IDs)
# ---------------------------------------------------------------------------

SHARD_MAGIC = 0x4D333030  # ASCII 'M300'
SHARD_VERSION = 1
HEADER_INTS = 256
HEADER_BYTES = HEADER_INTS * 4  # 1024 bytes (sector/page-friendly for np.memmap)

DEFAULT_TOKENIZER = "HuggingFaceTB/SmolLM2-135M"
SWH_BASE_URL = "https://softwareheritage.s3.amazonaws.com/content"


@dataclass(frozen=True)
class DatasetPreset:
    name: str
    repo: str
    glob: str
    text_column: str = "text"
    swh_blob_column: str | None = None
    swh_encoding_column: str | None = None
    description: str = ""


PRESETS: dict[str, DatasetPreset] = {
    "fineweb-edu-10bt": DatasetPreset(
        name="fineweb_edu_10bt",
        repo="HuggingFaceFW/fineweb-edu",
        glob="sample/10BT/*.parquet",
        text_column="text",
        description="FineWeb-Edu 10B-token sample (educational web text).",
    ),
    "fineweb-edu-100bt": DatasetPreset(
        name="fineweb_edu_100bt",
        repo="HuggingFaceFW/fineweb-edu",
        glob="sample/100BT/*.parquet",
        text_column="text",
        description="FineWeb-Edu 100B-token sample (educational web text).",
    ),
    "cosmopedia-v2": DatasetPreset(
        name="cosmopedia_v2",
        repo="HuggingFaceTB/smollm-corpus",
        glob="cosmopedia-v2/*.parquet",
        text_column="text",
        description="Cosmopedia v2 synthetic textbooks, stories, and blogs.",
    ),
    "finemath-4plus": DatasetPreset(
        name="finemath_4plus",
        repo="HuggingFaceTB/finemath",
        glob="finemath-4plus/*.parquet",
        text_column="text",
        description="FineMath 4+ highest-quality mathematical web content (~10B tokens).",
    ),
    "finemath-3plus": DatasetPreset(
        name="finemath_3plus",
        repo="HuggingFaceTB/finemath",
        glob="finemath-3plus/*.parquet",
        text_column="text",
        description="FineMath 3+ mathematical web content (~34B tokens).",
    ),
    "stack-edu-python": DatasetPreset(
        name="stack_edu_python",
        repo="HuggingFaceTB/stack-edu",
        glob="Python/*.parquet",
        text_column="text",
        swh_blob_column="blob_id",
        swh_encoding_column="src_encoding",
        description="Stack-Edu Python (parquet metadata + anonymous Software Heritage S3 fetch).",
    ),
    "python-edu": DatasetPreset(
        name="python_edu",
        repo="HuggingFaceTB/smollm-corpus",
        glob="python-edu/*.parquet",
        text_column="text",
        swh_blob_column="blob_id",
        description="SmolLM Python-Edu (parquet metadata + anonymous Software Heritage S3 fetch).",
    ),
    "starcoder-python": DatasetPreset(
        name="starcoder_python",
        repo="bigcode/starcoderdata",
        glob="python/*.parquet",
        text_column="content",
        description="StarCoderData Python (raw code in parquet `content` column; gated -> requires HF_TOKEN).",
    ),
}


# ---------------------------------------------------------------------------
# Shard I/O and verification helpers (safe to reuse in your PyTorch dataloader)
# ---------------------------------------------------------------------------


def dtype_for_vocab(vocab_size: int) -> np.dtype:
    return np.dtype(np.uint16) if vocab_size <= 65535 else np.dtype(np.uint32)


def read_shard_header(path: str | Path) -> dict[str, int]:
    """Read and validate the 1024-byte header of a .bin token shard."""
    path = Path(path)
    header = np.fromfile(path, dtype="<i4", count=HEADER_INTS)
    if header.size != HEADER_INTS:
        raise ValueError(f"{path}: file too small ({path.stat().st_size} bytes)")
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
            f"{path}: size mismatch (actual={actual_bytes} bytes, expected={expected_bytes} bytes)"
        )
    return {
        "magic": magic,
        "version": version,
        "num_tokens": num_tokens,
        "vocab_size": vocab_size,
        "eos_token_id": eos_token_id,
        "itemsize": itemsize,
    }


def memmap_shard(path: str | Path) -> tuple[np.memmap, dict[str, int]]:
    """Zero-copy memory-map a token shard for training/validation."""
    meta = read_shard_header(path)
    dtype = np.dtype("<u2") if meta["itemsize"] == 2 else np.dtype("<u4")
    tokens = np.memmap(
        path,
        dtype=dtype,
        mode="r",
        offset=HEADER_BYTES,
        shape=(meta["num_tokens"],),
    )
    return tokens, meta


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write JSON via temp file + fsync + atomic replace (safe on Google Drive FUSE)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.parent / f".{path.name}.tmp"
    data = json.dumps(payload, indent=2, sort_keys=False)
    with open(tmp_path, "w", encoding="utf-8") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, path)


def commit_shard_to_drive(
    tokens: np.ndarray,
    staging_dir: Path,
    dest_path: Path,
    vocab_size: int,
    eos_token_id: int,
) -> int:
    """Write a complete shard to local SSD first, then copy atomically to destination."""
    if tokens.ndim != 1 or tokens.size == 0:
        raise ValueError("Cannot write an empty or multi-dimensional token shard.")

    itemsize = tokens.dtype.itemsize
    if itemsize not in (2, 4):
        raise ValueError(f"Unsupported token dtype: {tokens.dtype}")

    header = np.zeros(HEADER_INTS, dtype="<i4")
    header[0] = SHARD_MAGIC
    header[1] = SHARD_VERSION
    header[2] = int(tokens.size)
    header[3] = int(vocab_size)
    header[4] = int(eos_token_id)
    header[5] = int(itemsize)

    staging_dir.mkdir(parents=True, exist_ok=True)
    local_path = staging_dir / dest_path.name
    # Ensure little-endian binary layout regardless of host architecture.
    le_dtype = np.dtype("<u2") if itemsize == 2 else np.dtype("<u4")
    le_tokens = np.ascontiguousarray(tokens, dtype=le_dtype)

    try:
        with open(local_path, "wb") as f:
            header.tofile(f)
            le_tokens.tofile(f)
            f.flush()

        dest_path.parent.mkdir(parents=True, exist_ok=True)
        drive_tmp = dest_path.parent / f".{dest_path.name}.tmp"
        # Copy file bytes in 8 MB chunks (faster and steadier than small writes on Drive FUSE).
        with open(local_path, "rb") as src, open(drive_tmp, "wb") as dst:
            shutil.copyfileobj(src, dst, length=8 * 1024 * 1024)
            dst.flush()
            os.fsync(dst.fileno())
        os.replace(drive_tmp, dest_path)
    finally:
        if local_path.exists():
            local_path.unlink(missing_ok=True)

    return int(tokens.size)


# ---------------------------------------------------------------------------
# Resumable state tracking (`state.json`)
# ---------------------------------------------------------------------------


@dataclass
class PipelineState:
    dataset_name: str
    repo: str
    glob: str
    text_column: str
    swh_blob_column: str | None
    tokenizer: str
    vocab_size: int
    eos_token_id: int
    dtype_bytes: int
    shard_tokens: int
    val_tokens: int
    max_tokens: int | None
    parquet_files: list[str]
    resume_parquet_idx: int = 0
    resume_row_offset: int = 0
    resume_token_offset: int = 0
    val_tokens_written: int = 0
    train_tokens_written: int = 0
    val_shard_idx: int = 0
    train_shard_idx: int = 0
    total_docs: int = 0
    skipped_docs: int = 0
    shards: list[dict[str, Any]] = field(default_factory=list)
    finished: bool = False
    updated_at: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        self.updated_at = time.time()
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PipelineState":
        valid_fields = {f.name for f in dataclasses.fields(cls)}
        filtered = {k: v for k, v in data.items() if k in valid_fields}
        return cls(**filtered)


# ---------------------------------------------------------------------------
# Software Heritage S3 fetcher (for Stack-Edu / Python-Edu `blob_id` parquets)
# ---------------------------------------------------------------------------


class SWHFetcher:
    """Thread-pooled anonymous fetcher for Software Heritage public S3 blobs."""

    def __init__(self, max_workers: int = 32, timeout: float = 15.0, max_retries: int = 3):
        try:
            import requests
            from requests.adapters import HTTPAdapter
        except ImportError as exc:
            raise RuntimeError(
                "Software Heritage hydration requires `requests`. Install with: pip install requests"
            ) from exc

        self.timeout = timeout
        self.max_retries = max_retries
        self.session = requests.Session()
        adapter = HTTPAdapter(
            pool_connections=max_workers,
            pool_maxsize=max_workers,
            max_retries=0,
        )
        self.session.mount("https://", adapter)
        self.session.mount("http://", adapter)
        self.executor = ThreadPoolExecutor(max_workers=max_workers)

    def _fetch_one(self, item: tuple[str | None, str | None]) -> str | None:
        blob_id, encoding = item
        if not blob_id:
            return None
        url = f"{SWH_BASE_URL}/{blob_id}"
        enc = encoding or "utf-8"

        for attempt in range(self.max_retries):
            try:
                resp = self.session.get(url, timeout=self.timeout)
                if resp.status_code == 200:
                    raw = gzip.decompress(resp.content)
                    try:
                        return raw.decode(enc, errors="ignore")
                    except LookupError:
                        return raw.decode("utf-8", errors="ignore")
                if resp.status_code in (404, 403, 410):
                    return None
                # Transient error (429 / 5xx) -> backoff and retry.
                time.sleep(min(2.0**attempt * 0.25, 4.0))
            except Exception:
                if attempt + 1 == self.max_retries:
                    return None
                time.sleep(min(2.0**attempt * 0.25, 4.0))
        return None

    def fetch_batch(
        self,
        blob_ids: Sequence[str | None],
        encodings: Sequence[str | None] | None = None,
    ) -> list[str | None]:
        if encodings is None:
            items = [(b, None) for b in blob_ids]
        else:
            items = list(zip(blob_ids, encodings))
        return list(self.executor.map(self._fetch_one, items))

    def close(self) -> None:
        self.executor.shutdown(wait=True)
        self.session.close()


# ---------------------------------------------------------------------------
# Live progress bar (tqdm when installed, periodic status line fallback)
# ---------------------------------------------------------------------------


class ProgressTracker:
    """Shows live token progress, throughput, ETA, current parquet, and shard buffer fill."""

    def __init__(
        self,
        desc: str,
        initial_tokens: int,
        total_tokens: int | None,
        total_parquets: int,
        fallback_interval_sec: float = 5.0,
    ):
        self.desc = desc
        self.total_tokens = total_tokens
        self.total_parquets = total_parquets
        self.fallback_interval_sec = fallback_interval_sec
        self.current_tokens = initial_tokens
        self.session_tokens = 0
        self.start_time = time.time()
        self.last_fallback_log = self.start_time
        self._pq_str = f"0/{total_parquets}"
        self._shards = 0
        self._buf_pct = 0

        try:
            from tqdm import tqdm

            self._tqdm_cls = tqdm
            self._bar = tqdm(
                total=total_tokens,
                initial=initial_tokens,
                desc=desc,
                unit="tok",
                unit_scale=True,
                unit_divisor=1000,
                dynamic_ncols=True,
                smoothing=0.1,
            )
        except ImportError:
            self._tqdm_cls = None
            self._bar = None

    def set_context(self, parquet_num: int, shards: int, buf_len: int, target_len: int) -> None:
        self._pq_str = f"{parquet_num}/{self.total_parquets}"
        self._shards = shards
        self._buf_pct = int(100 * buf_len / target_len) if target_len > 0 else 100
        if self._bar is not None:
            self._bar.set_postfix(
                pq=self._pq_str,
                shards=self._shards,
                buf=f"{self._buf_pct}%",
                refresh=False,
            )

    def update(self, n_tokens: int, shards: int, buf_len: int, target_len: int) -> None:
        if n_tokens <= 0:
            return
        self.current_tokens += n_tokens
        self.session_tokens += n_tokens
        self._shards = shards
        self._buf_pct = int(100 * buf_len / target_len) if target_len > 0 else 100

        if self._bar is not None:
            self._bar.set_postfix(
                pq=self._pq_str,
                shards=self._shards,
                buf=f"{self._buf_pct}%",
                refresh=False,
            )
            self._bar.update(n_tokens)
        else:
            now = time.time()
            if now - self.last_fallback_log >= self.fallback_interval_sec:
                self.last_fallback_log = now
                elapsed = max(now - self.start_time, 1e-6)
                rate = self.session_tokens / elapsed / 1e6
                if self.total_tokens:
                    pct = 100.0 * self.current_tokens / self.total_tokens
                    prog = f"{self.current_tokens:,}/{self.total_tokens:,} ({pct:.1f}%)"
                else:
                    prog = f"{self.current_tokens:,}"
                print(
                    f"[PROGRESS] {self.desc}: {prog} tok | {rate:.2f}M tok/s | "
                    f"pq={self._pq_str} | shards={self._shards} | buf={self._buf_pct}%",
                    flush=True,
                )

    def write(self, msg: str) -> None:
        if self._tqdm_cls is not None and self._bar is not None:
            self._tqdm_cls.write(msg)
        else:
            print(msg, flush=True)

    def close(self) -> None:
        if self._bar is not None:
            self._bar.close()
            self._bar = None


# ---------------------------------------------------------------------------
# Shard buffer with fast batch-copy path + token-exact checkpointing
# ---------------------------------------------------------------------------


class ShardAccumulator:
    """Buffers tokenized documents on local RAM and commits full shards atomically."""

    def __init__(
        self,
        state: PipelineState,
        state_path: Path,
        output_dir: Path,
        staging_dir: Path,
        dtype: np.dtype,
        progress: ProgressTracker | None = None,
    ):
        self.state = state
        self.state_path = state_path
        self.output_dir = output_dir
        self.staging_dir = staging_dir
        self.dtype = dtype
        self.progress = progress

        self.buf = np.empty(state.shard_tokens, dtype=dtype)
        self.buf_len = 0
        self.current_split, self.target_len = self._next_shard_spec()
        self.start_time = time.time()
        self.session_tokens = 0

    def _next_shard_spec(self) -> tuple[str, int]:
        st = self.state
        if st.val_tokens_written < st.val_tokens:
            remaining_val = st.val_tokens - st.val_tokens_written
            return "val", min(st.shard_tokens, remaining_val)
        if st.max_tokens is not None:
            remaining_train = st.max_tokens - st.train_tokens_written
            if remaining_train <= 0:
                return "done", 0
            return "train", min(st.shard_tokens, remaining_train)
        return "train", st.shard_tokens

    @property
    def done(self) -> bool:
        return self.current_split == "done"

    def _commit_current_buffer(
        self,
        resume_parquet_idx: int,
        resume_row_offset: int,
        resume_token_offset: int,
    ) -> None:
        if self.buf_len == 0:
            return

        st = self.state
        split = self.current_split
        shard_idx = st.val_shard_idx if split == "val" else st.train_shard_idx
        filename = f"{split}_{shard_idx:06d}.bin"
        dest_path = self.output_dir / filename

        t0 = time.time()
        n_written = commit_shard_to_drive(
            tokens=self.buf[: self.buf_len],
            staging_dir=self.staging_dir,
            dest_path=dest_path,
            vocab_size=st.vocab_size,
            eos_token_id=st.eos_token_id,
        )
        copy_sec = time.time() - t0

        if split == "val":
            st.val_tokens_written += n_written
            st.val_shard_idx += 1
        else:
            st.train_tokens_written += n_written
            st.train_shard_idx += 1

        st.shards.append(
            {
                "filename": filename,
                "split": split,
                "num_tokens": n_written,
                "bytes": HEADER_BYTES + n_written * st.dtype_bytes,
            }
        )
        st.resume_parquet_idx = resume_parquet_idx
        st.resume_row_offset = resume_row_offset
        st.resume_token_offset = resume_token_offset

        self.buf_len = 0
        self.current_split, self.target_len = self._next_shard_spec()
        if self.done:
            st.finished = True

        atomic_write_json(self.state_path, st.to_dict())

        elapsed = max(time.time() - self.start_time, 1e-6)
        tok_per_sec = self.session_tokens / elapsed
        mb = (HEADER_BYTES + n_written * st.dtype_bytes) / (1024 * 1024)
        budget_str = (
            f"{st.train_tokens_written:,}/{st.max_tokens:,}"
            if st.max_tokens is not None
            else f"{st.train_tokens_written:,}"
        )
        msg = (
            f"[COMMIT] {filename} ({n_written:,} toks, {mb:.1f} MB in {copy_sec:.1f}s) | "
            f"val={st.val_tokens_written:,} train={budget_str} | "
            f"avg={tok_per_sec / 1e6:.2f}M tok/s"
        )
        if self.progress is not None:
            self.progress.write(msg)
        else:
            print(msg, flush=True)

    def add_batch(
        self,
        parquet_idx: int,
        row_indices: Sequence[int],
        encoded_docs: Sequence[list[int]],
        eos_token_id: int,
        resume_row_offset: int,
        resume_token_offset: int,
    ) -> bool:
        """Append a tokenized batch. Returns True if max_tokens target was reached."""
        if self.done or not encoded_docs:
            return self.done

        has_resume_in_batch = (
            resume_token_offset > 0
            and len(row_indices) > 0
            and row_indices[0] <= resume_row_offset <= row_indices[-1]
        )

        # Fast C-speed path: when the whole batch fits inside the current shard buffer
        # without crossing a shard boundary or mid-document resume point.
        if not has_resume_in_batch:
            total_batch_tokens = sum(len(ids) for ids in encoded_docs) + len(encoded_docs)
            if self.buf_len + total_batch_tokens < self.target_len:
                flat = np.fromiter(
                    itertools.chain.from_iterable(
                        itertools.chain(ids, (eos_token_id,)) for ids in encoded_docs
                    ),
                    dtype=self.dtype,
                    count=total_batch_tokens,
                )
                self.buf[self.buf_len : self.buf_len + total_batch_tokens] = flat
                self.buf_len += total_batch_tokens
                self.session_tokens += total_batch_tokens
                self.state.total_docs += len(encoded_docs)
                if self.progress is not None:
                    self.progress.update(
                        total_batch_tokens, len(self.state.shards), self.buf_len, self.target_len
                    )
                return False

        # Exact boundary path: tracks (parquet_idx, row_idx, token_offset) to the single token.
        pending_resume_tok = resume_token_offset
        batch_added_tokens = 0
        for row_idx, ids in zip(row_indices, encoded_docs):
            doc_len = len(ids) + 1  # +1 for trailing EOS
            if pending_resume_tok > 0 and row_idx == resume_row_offset:
                pos = pending_resume_tok
                pending_resume_tok = 0
                if pos >= doc_len:
                    continue
            else:
                pos = 0
                self.state.total_docs += 1

            doc_arr = np.empty(doc_len, dtype=self.dtype)
            if ids:
                doc_arr[:-1] = ids
            doc_arr[-1] = eos_token_id

            while pos < doc_len:
                space = self.target_len - self.buf_len
                take = min(space, doc_len - pos)
                self.buf[self.buf_len : self.buf_len + take] = doc_arr[pos : pos + take]
                self.buf_len += take
                self.session_tokens += take
                batch_added_tokens += take
                pos += take

                if self.buf_len == self.target_len:
                    if self.progress is not None and batch_added_tokens > 0:
                        self.progress.update(
                            batch_added_tokens,
                            len(self.state.shards),
                            self.buf_len,
                            self.target_len,
                        )
                        batch_added_tokens = 0
                    if pos < doc_len:
                        next_row, next_tok = row_idx, pos
                    else:
                        next_row, next_tok = row_idx + 1, 0
                    self._commit_current_buffer(parquet_idx, next_row, next_tok)
                    if self.done:
                        return True
        if self.progress is not None and batch_added_tokens > 0:
            self.progress.update(
                batch_added_tokens, len(self.state.shards), self.buf_len, self.target_len
            )
        return False

    def flush_final(self, total_parquets: int) -> None:
        """Flush any remaining partial shard at end of dataset and mark finished."""
        if not self.done and self.buf_len > 0:
            self._commit_current_buffer(total_parquets, 0, 0)
        self.state.finished = True
        self.state.resume_parquet_idx = total_parquets
        self.state.resume_row_offset = 0
        self.state.resume_token_offset = 0
        atomic_write_json(self.state_path, self.state.to_dict())


# ---------------------------------------------------------------------------
# Parquet discovery & streaming reader
# ---------------------------------------------------------------------------


def discover_hf_parquets(repo: str, pattern: str, token: str | None = None) -> list[str]:
    try:
        from huggingface_hub import HfApi
    except ImportError as exc:
        raise RuntimeError(
            "Missing `huggingface_hub`. Install with: pip install huggingface_hub"
        ) from exc

    api = HfApi(token=token)
    all_files = api.list_repo_files(repo_id=repo, repo_type="dataset")
    matched = sorted(
        f for f in all_files if f.endswith(".parquet") and fnmatch.fnmatch(f, pattern)
    )
    if not matched:
        sample_parquets = [f for f in all_files if f.endswith(".parquet")][:15]
        hint = "\n  ".join(sample_parquets) if sample_parquets else "(no .parquet files found)"
        raise FileNotFoundError(
            f"No parquet files matched glob '{pattern}' in dataset repo '{repo}'.\n"
            f"Sample parquet paths in this repo:\n  {hint}"
        )
    return matched


def discover_local_parquets(local_dir: Path, pattern: str) -> list[str]:
    if not local_dir.exists():
        raise FileNotFoundError(f"Local directory does not exist: {local_dir}")
    all_files = sorted(
        str(p.relative_to(local_dir)) for p in local_dir.rglob("*.parquet") if p.is_file()
    )
    matched = [f for f in all_files if fnmatch.fnmatch(f, pattern)]
    if not matched:
        raise FileNotFoundError(
            f"No local parquet files matched '{pattern}' under '{local_dir}'."
        )
    return matched


def load_fast_tokenizer(tokenizer_id: str, token: str | None = None):
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise RuntimeError(
            "Missing `transformers`. Install with: pip install transformers"
        ) from exc

    tok = AutoTokenizer.from_pretrained(tokenizer_id, use_fast=True, token=token)
    if not tok.is_fast:
        raise RuntimeError(
            f"Tokenizer '{tokenizer_id}' did not load a Rust-backed fast tokenizer."
        )
    if tok.eos_token_id is None:
        raise ValueError(f"Tokenizer '{tokenizer_id}' has no eos_token_id defined.")
    # Avoid spurious warnings when tokenizing long documents before chunking.
    tok.model_max_length = int(1e9)
    return tok


def iter_parquet_text_batches(
    parquet_path: Path,
    text_column: str,
    batch_size: int,
    skip_rows: int = 0,
    score_column: str | None = None,
    min_score: float | None = None,
    swh_blob_column: str | None = None,
    swh_encoding_column: str | None = None,
    swh_fetcher: SWHFetcher | None = None,
    max_doc_chars: int = 2_000_000,
) -> Iterator[tuple[list[int], list[str], int]]:
    """Stream (row_indices, texts, skipped_count) batches from a single parquet file."""
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise RuntimeError("Missing `pyarrow`. Install with: pip install pyarrow") from exc

    pf = pq.ParquetFile(parquet_path)
    available_cols = set(pf.schema_arrow.names)

    needed_cols: list[str] = []
    if swh_blob_column:
        if swh_blob_column not in available_cols:
            raise KeyError(
                f"{parquet_path.name}: SWH blob column '{swh_blob_column}' not found. "
                f"Available columns: {sorted(available_cols)}"
            )
        needed_cols.append(swh_blob_column)
        if swh_encoding_column and swh_encoding_column in available_cols:
            needed_cols.append(swh_encoding_column)
        else:
            swh_encoding_column = None
    else:
        if text_column not in available_cols:
            extra_hint = ""
            if "blob_id" in available_cols:
                extra_hint = (
                    " (This dataset stores Software Heritage `blob_id` pointers instead of raw text. "
                    "Pass `--swh-blob-column blob_id` or use `--preset stack-edu-python` / `python-edu`.)"
                )
            raise KeyError(
                f"{parquet_path.name}: text column '{text_column}' not found. "
                f"Available columns: {sorted(available_cols)}{extra_hint}"
            )
        needed_cols.append(text_column)

    if score_column:
        if score_column not in available_cols:
            raise KeyError(
                f"{parquet_path.name}: score column '{score_column}' not found. "
                f"Available columns: {sorted(available_cols)}"
            )
        if score_column not in needed_cols:
            needed_cols.append(score_column)

    row_cursor = 0
    for rb in pf.iter_batches(batch_size=batch_size, columns=needed_cols):
        n_rows = rb.num_rows
        batch_start = row_cursor
        row_cursor += n_rows

        if row_cursor <= skip_rows:
            continue

        local_start = max(0, skip_rows - batch_start)
        if local_start > 0:
            rb = rb.slice(local_start)
            batch_start += local_start
            n_rows = rb.num_rows

        scores = (
            rb.column(score_column).to_pylist()
            if (score_column is not None and min_score is not None)
            else None
        )

        if swh_blob_column:
            assert swh_fetcher is not None
            blobs = rb.column(swh_blob_column).to_pylist()
            encs = rb.column(swh_encoding_column).to_pylist() if swh_encoding_column else None

            # Pre-filter by score before hitting S3 so we don't download rejected blobs.
            candidate_idx: list[int] = []
            candidate_blobs: list[str | None] = []
            candidate_encs: list[str | None] = []
            skipped = 0
            for i in range(n_rows):
                if scores is not None and (scores[i] is None or scores[i] < min_score):
                    skipped += 1
                    continue
                candidate_idx.append(batch_start + i)
                candidate_blobs.append(blobs[i])
                if encs is not None:
                    candidate_encs.append(encs[i])

            fetched = swh_fetcher.fetch_batch(
                candidate_blobs, candidate_encs if encs is not None else None
            )
            row_indices: list[int] = []
            texts: list[str] = []
            for r_idx, text in zip(candidate_idx, fetched):
                if not text or not text.strip():
                    skipped += 1
                    continue
                if max_doc_chars > 0 and len(text) > max_doc_chars:
                    skipped += 1
                    continue
                row_indices.append(r_idx)
                texts.append(text)
            yield row_indices, texts, skipped
        else:
            raw_texts = rb.column(text_column).to_pylist()
            row_indices = []
            texts = []
            skipped = 0
            for i, text in enumerate(raw_texts):
                if scores is not None and (scores[i] is None or scores[i] < min_score):
                    skipped += 1
                    continue
                if not isinstance(text, str) or not text.strip():
                    skipped += 1
                    continue
                if max_doc_chars > 0 and len(text) > max_doc_chars:
                    skipped += 1
                    continue
                row_indices.append(batch_start + i)
                texts.append(text)
            yield row_indices, texts, skipped


# ---------------------------------------------------------------------------
# Main pipeline execution
# ---------------------------------------------------------------------------


def run_pipeline(
    *,
    dataset_name: str,
    repo: str,
    glob_pattern: str,
    text_column: str,
    output_root: Path,
    tmp_dir: Path,
    tokenizer_id: str = DEFAULT_TOKENIZER,
    shard_tokens: int = 100_000_000,
    val_tokens: int = 10_000_000,
    max_tokens: int | None = None,
    batch_size: int | None = None,
    score_column: str | None = None,
    min_score: float | None = None,
    swh_blob_column: str | None = None,
    swh_encoding_column: str | None = None,
    swh_workers: int = 32,
    shuffle_files: bool = False,
    seed: int = 42,
    hf_token: str | None = None,
    local_parquet_dir: Path | None = None,
    max_doc_chars: int = 2_000_000,
    tokenizer_override: Any = None,
) -> PipelineState:
    """Run (or resume) the parquet -> uint16 .bin tokenization pipeline."""
    # Guard against unmounted Google Drive on Colab.
    out_str = str(output_root)
    if out_str.startswith("/content/drive") and not Path("/content/drive/MyDrive").exists():
        raise RuntimeError(
            "Google Drive does not appear to be mounted at /content/drive/MyDrive.\n"
            "Run this in a Colab cell first:\n"
            "  from google.colab import drive; drive.mount('/content/drive')"
        )

    dataset_dir = output_root / dataset_name
    dataset_dir.mkdir(parents=True, exist_ok=True)
    state_path = dataset_dir / "state.json"

    staging_dir = tmp_dir / "staging" / dataset_name
    dl_dir = tmp_dir / "dl" / dataset_name
    staging_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = (
        tokenizer_override
        if tokenizer_override is not None
        else load_fast_tokenizer(tokenizer_id, token=hf_token)
    )
    vocab_size = int(len(tokenizer))
    eos_token_id = int(tokenizer.eos_token_id)
    dtype = dtype_for_vocab(vocab_size)

    print(
        f"[INIT] dataset={dataset_name} | cpus={os.cpu_count()} | tokenizer={tokenizer_id} "
        f"(vocab={vocab_size}, eos={eos_token_id}, dtype={dtype})",
        flush=True,
    )
    if vocab_size == 49152:
        print("[INIT] Verified: vocab_size=49152 matches ModelConfig & uint16 packing.", flush=True)

    # Load existing state or initialize a fresh run.
    if state_path.exists():
        state = PipelineState.from_dict(json.loads(state_path.read_text(encoding="utf-8")))
        mismatches = []
        if state.tokenizer != tokenizer_id:
            mismatches.append(f"tokenizer ({state.tokenizer} vs {tokenizer_id})")
        if state.vocab_size != vocab_size:
            mismatches.append(f"vocab_size ({state.vocab_size} vs {vocab_size})")
        if state.eos_token_id != eos_token_id:
            mismatches.append(f"eos_token_id ({state.eos_token_id} vs {eos_token_id})")
        if state.repo != repo or state.glob != glob_pattern:
            mismatches.append(f"source ({state.repo}:{state.glob} vs {repo}:{glob_pattern})")
        if mismatches:
            raise ValueError(
                f"Existing checkpoint at {state_path} does not match current arguments: "
                + ", ".join(mismatches)
                + ". Use a different --name or remove the folder to start fresh."
            )

        # Allow raising --max-tokens on resume to continue an already-finished run.
        if max_tokens is not None and (state.max_tokens is None or max_tokens > state.max_tokens):
            state.max_tokens = max_tokens
            if state.train_tokens_written < max_tokens and state.resume_parquet_idx < len(
                state.parquet_files
            ):
                state.finished = False

        if state.finished:
            print(
                f"[DONE] Already finished ({len(state.shards)} shards | "
                f"val={state.val_tokens_written:,} | train={state.train_tokens_written:,}).",
                flush=True,
            )
            return state

        print(
            f"[RESUME] Starting at parquet {state.resume_parquet_idx}/{len(state.parquet_files)} "
            f"(row={state.resume_row_offset}, tok_offset={state.resume_token_offset}) | "
            f"val={state.val_tokens_written:,} train={state.train_tokens_written:,}",
            flush=True,
        )
    else:
        if local_parquet_dir is not None:
            parquet_files = discover_local_parquets(local_parquet_dir, glob_pattern)
        else:
            parquet_files = discover_hf_parquets(repo, glob_pattern, token=hf_token)

        if shuffle_files:
            rng = random.Random(seed)
            rng.shuffle(parquet_files)

        state = PipelineState(
            dataset_name=dataset_name,
            repo=repo,
            glob=glob_pattern,
            text_column=text_column,
            swh_blob_column=swh_blob_column,
            tokenizer=tokenizer_id,
            vocab_size=vocab_size,
            eos_token_id=eos_token_id,
            dtype_bytes=dtype.itemsize,
            shard_tokens=shard_tokens,
            val_tokens=val_tokens,
            max_tokens=max_tokens,
            parquet_files=parquet_files,
        )
        atomic_write_json(state_path, state.to_dict())
        print(
            f"[NEW] Found {len(parquet_files)} parquet files | "
            f"shard_size={shard_tokens:,} ({shard_tokens * dtype.itemsize / 1e6:.0f} MB) | "
            f"val_tokens={val_tokens:,} | max_train_tokens={max_tokens}",
            flush=True,
        )

    eff_batch_size = batch_size if batch_size is not None else (512 if swh_blob_column else 4096)
    total_target_tokens = (
        state.val_tokens + state.max_tokens if state.max_tokens is not None else None
    )
    progress = ProgressTracker(
        desc=dataset_name,
        initial_tokens=state.val_tokens_written + state.train_tokens_written,
        total_tokens=total_target_tokens,
        total_parquets=len(state.parquet_files),
    )
    acc = ShardAccumulator(
        state=state,
        state_path=state_path,
        output_dir=dataset_dir,
        staging_dir=staging_dir,
        dtype=dtype,
        progress=progress,
    )

    swh_fetcher = SWHFetcher(max_workers=swh_workers) if swh_blob_column else None

    if local_parquet_dir is None:
        try:
            from huggingface_hub import hf_hub_download
        except ImportError as exc:
            raise RuntimeError(
                "Missing `huggingface_hub`. Install with: pip install huggingface_hub"
            ) from exc
    else:
        hf_hub_download = None  # type: ignore[assignment]

    try:
        total_parquets = len(state.parquet_files)
        initial_resume_pq = state.resume_parquet_idx
        initial_resume_row = state.resume_row_offset
        initial_resume_tok = state.resume_token_offset

        for pq_idx in range(initial_resume_pq, total_parquets):
            if acc.done:
                break

            rel_path = state.parquet_files[pq_idx]
            is_resume_file = pq_idx == initial_resume_pq
            skip_rows = initial_resume_row if is_resume_file else 0
            resume_tok = initial_resume_tok if is_resume_file else 0
            progress.set_context(pq_idx + 1, len(state.shards), acc.buf_len, acc.target_len)

            # Acquire parquet file onto local SSD (or read directly if local_parquet_dir).
            if local_parquet_dir is not None:
                local_pq = local_parquet_dir / rel_path
                cleanup_dl = False
            else:
                shutil.rmtree(dl_dir, ignore_errors=True)
                dl_dir.mkdir(parents=True, exist_ok=True)
                t_dl = time.time()
                progress.write(
                    f"[PARQUET {pq_idx + 1}/{total_parquets}] Downloading {rel_path} ..."
                )
                downloaded = hf_hub_download(
                    repo_id=repo,
                    repo_type="dataset",
                    filename=rel_path,
                    local_dir=str(dl_dir),
                    token=hf_token,
                )
                local_pq = Path(downloaded)
                dl_mb = local_pq.stat().st_size / (1024 * 1024)
                progress.write(
                    f"[PARQUET {pq_idx + 1}/{total_parquets}] Downloaded {dl_mb:.1f} MB "
                    f"in {time.time() - t_dl:.1f}s (skip_rows={skip_rows})"
                )
                cleanup_dl = True

            try:
                for row_indices, texts, skipped in iter_parquet_text_batches(
                    parquet_path=local_pq,
                    text_column=text_column,
                    batch_size=eff_batch_size,
                    skip_rows=skip_rows,
                    score_column=score_column,
                    min_score=min_score,
                    swh_blob_column=swh_blob_column,
                    swh_encoding_column=swh_encoding_column,
                    swh_fetcher=swh_fetcher,
                    max_doc_chars=max_doc_chars,
                ):
                    state.skipped_docs += skipped
                    if not texts:
                        continue

                    encoded = tokenizer(
                        texts,
                        add_special_tokens=False,
                        truncation=False,
                        verbose=False,
                    )["input_ids"]

                    reached_cap = acc.add_batch(
                        parquet_idx=pq_idx,
                        row_indices=row_indices,
                        encoded_docs=encoded,
                        eos_token_id=eos_token_id,
                        resume_row_offset=skip_rows,
                        resume_token_offset=resume_tok,
                    )
                    # Only apply mid-doc resume offset on the very first matching batch.
                    resume_tok = 0
                    if reached_cap:
                        break
            finally:
                if cleanup_dl:
                    shutil.rmtree(dl_dir, ignore_errors=True)

        if not acc.done:
            acc.flush_final(total_parquets)

        progress.write(
            f"[COMPLETE] {dataset_name}: {len(state.shards)} shards | "
            f"val={state.val_tokens_written:,} | train={state.train_tokens_written:,} | "
            f"docs={state.total_docs:,} (skipped={state.skipped_docs:,})"
        )
        return state

    except KeyboardInterrupt:
        progress.write(
            f"\n[INTERRUPTED] Safe checkpoint preserved at {state_path}.\n"
            f"  Last committed state: parquet={state.resume_parquet_idx}, "
            f"row={state.resume_row_offset}, val={state.val_tokens_written:,}, "
            f"train={state.train_tokens_written:,}.\n"
            f"  Re-run the exact same command to resume seamlessly."
        )
        raise
    finally:
        progress.close()
        if swh_fetcher is not None:
            swh_fetcher.close()
        shutil.rmtree(dl_dir, ignore_errors=True)
        shutil.rmtree(staging_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# Verification command
# ---------------------------------------------------------------------------


def verify_shards(target: Path, tokenizer_id: str | None = None, sample_tokens: int = 80) -> None:
    """Validate headers, file sizes, token ID ranges, and optionally decode a snippet."""
    if target.is_file():
        files = [target]
    elif target.is_dir():
        files = sorted(target.glob("*.bin"))
    else:
        raise FileNotFoundError(f"Path not found: {target}")

    if not files:
        raise FileNotFoundError(f"No .bin shards found in {target}")

    total_val = 0
    total_train = 0
    first_meta: dict[str, int] | None = None
    first_sample: list[int] | None = None

    for f in files:
        tokens, meta = memmap_shard(f)
        max_id = int(tokens.max()) if tokens.size > 0 else -1
        if max_id >= meta["vocab_size"]:
            raise ValueError(
                f"{f}: found token ID {max_id} >= vocab_size {meta['vocab_size']}"
            )
        eos_count = int(np.count_nonzero(tokens == meta["eos_token_id"]))
        if f.name.startswith("val_"):
            total_val += meta["num_tokens"]
        else:
            total_train += meta["num_tokens"]

        if first_meta is None:
            first_meta = meta
            first_sample = tokens[:sample_tokens].tolist()

        print(
            f"  OK  {f.name:18s} | tokens={meta['num_tokens']:12,} | "
            f"eos_docs={eos_count:8,} | max_id={max_id:5d}/{meta['vocab_size']} | "
            f"dtype=uint{meta['itemsize'] * 8}"
        )

    print(
        f"\nVerified {len(files)} shard(s): "
        f"val={total_val:,} tokens | train={total_train:,} tokens | "
        f"total={(total_val + total_train):,} tokens"
    )

    if tokenizer_id and first_sample:
        tok = load_fast_tokenizer(tokenizer_id)
        print(f"\n--- Sample decode ({len(first_sample)} tokens from {files[0].name}) ---")
        print(tok.decode(first_sample))
        print("--- End sample ---")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_int(value: str) -> int:
    """Allow underscores and K/M/B suffixes (e.g. '4_000_000_000' or '4B' or '100M')."""
    s = value.strip().replace("_", "").upper()
    multipliers = {"K": 1_000, "M": 1_000_000, "B": 1_000_000_000}
    if s and s[-1] in multipliers:
        return int(float(s[:-1]) * multipliers[s[-1]])
    return int(s)


def default_tmp_dir() -> str:
    if Path("/content").exists():
        return "/content/tmp_tokenize"
    return str(Path(tempfile.gettempdir()) / "model_300m_tokenize")


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Resumable HF Parquet -> uint16 .bin tokenizer pipeline for Colab CPU + Google Drive.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--list-presets", action="store_true", help="List built-in dataset presets and exit.")
    p.add_argument(
        "--verify",
        type=str,
        default=None,
        help="Verify a .bin shard or directory of shards and exit.",
    )
    p.add_argument(
        "--decode-sample",
        action="store_true",
        help="With --verify, also decode the first 80 tokens using --tokenizer.",
    )

    # Dataset source
    p.add_argument(
        "--preset",
        choices=sorted(PRESETS.keys()),
        default=None,
        help="Use a built-in Hugging Face dataset preset (can still override any flag).",
    )
    p.add_argument("--name", type=str, default=None, help="Output subfolder name under --output-dir.")
    p.add_argument("--repo", type=str, default=None, help="Hugging Face dataset repo ID (e.g. HuggingFaceFW/fineweb-edu).")
    p.add_argument("--glob", type=str, default="*.parquet", help="Glob pattern for parquet files inside --repo or --local-dir.")
    p.add_argument("--local-dir", type=str, default=None, help="Read parquet files from a local directory instead of HF Hub.")
    p.add_argument("--text-column", type=str, default=None, help="Parquet column containing document text (default: 'text').")
    p.add_argument("--score-column", type=str, default=None, help="Optional numeric quality score column to filter on.")
    p.add_argument("--min-score", type=float, default=None, help="Minimum score threshold (requires --score-column).")

    # Software Heritage S3 hydration (for Stack-Edu / Python-Edu)
    p.add_argument(
        "--swh-blob-column",
        type=str,
        default=None,
        help="Fetch raw code from Software Heritage public S3 using this blob_id column.",
    )
    p.add_argument(
        "--swh-encoding-column",
        type=str,
        default=None,
        help="Optional column specifying source file encoding for SWH blobs.",
    )
    p.add_argument("--swh-workers", type=int, default=32, help="Concurrent HTTP workers for SWH S3 fetches (default: 32).")

    # Output & sharding
    p.add_argument(
        "--output-dir",
        type=str,
        default="/content/drive/MyDrive/model_300m_data",
        help="Google Drive (or local) root output directory.",
    )
    p.add_argument(
        "--tmp-dir",
        type=str,
        default=default_tmp_dir(),
        help="Local fast SSD scratch directory for single-parquet downloads & shard staging.",
    )
    p.add_argument(
        "--tokenizer",
        type=str,
        default=DEFAULT_TOKENIZER,
        help=f"Hugging Face tokenizer ID (default: {DEFAULT_TOKENIZER}, vocab=49152).",
    )
    p.add_argument(
        "--shard-tokens",
        type=parse_int,
        default=100_000_000,
        help="Tokens per shard (default: 100M = 200 MB in uint16). Supports K/M/B suffixes.",
    )
    p.add_argument(
        "--val-tokens",
        type=parse_int,
        default=10_000_000,
        help="Validation tokens reserved at the start (default: 10M = 20 MB). Set 0 to disable.",
    )
    p.add_argument(
        "--max-tokens",
        type=parse_int,
        default=None,
        help="Stop after this many TRAIN tokens (e.g. 4B, 1.5B, 3500M). Default: process all parquets.",
    )
    p.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Parquet rows per tokenization batch (default: 4096 for text, 512 for SWH S3).",
    )
    p.add_argument(
        "--max-doc-chars",
        type=int,
        default=2_000_000,
        help="Skip pathological single documents larger than this many characters (0 disables).",
    )
    p.add_argument(
        "--shuffle-files",
        action="store_true",
        help="Deterministically shuffle parquet file order before starting (persisted in state.json).",
    )
    p.add_argument("--seed", type=int, default=42, help="Random seed used with --shuffle-files.")
    p.add_argument(
        "--hf-token",
        type=str,
        default=None,
        help="Optional Hugging Face token (or set HF_TOKEN env var for gated repos like starcoderdata).",
    )
    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.list_presets:
        print("Built-in dataset presets:\n")
        for key, pr in PRESETS.items():
            mode = f"SWH S3 ({pr.swh_blob_column})" if pr.swh_blob_column else f"column='{pr.text_column}'"
            print(f"  {key:20s} -> {pr.repo} [{pr.glob}] ({mode})")
            print(f"  {'':20s}    {pr.description}\n")
        return 0

    if args.verify is not None:
        verify_shards(
            Path(args.verify),
            tokenizer_id=args.tokenizer if args.decode_sample else None,
        )
        return 0

    preset = PRESETS[args.preset] if args.preset else None
    repo = args.repo or (preset.repo if preset else None)
    glob_pattern = (
        args.glob if (args.glob != "*.parquet" or preset is None) else preset.glob
    )
    text_column = args.text_column or (preset.text_column if preset else "text")
    swh_blob_column = args.swh_blob_column or (preset.swh_blob_column if preset else None)
    swh_encoding_column = args.swh_encoding_column or (
        preset.swh_encoding_column if preset else None
    )
    dataset_name = args.name or (
        preset.name
        if preset
        else (repo.split("/")[-1].replace("-", "_") if repo else "local_dataset")
    )

    if args.local_dir is None and not repo:
        parser.error("Provide --preset, --repo, or --local-dir (or use --list-presets).")

    if args.min_score is not None and not args.score_column:
        parser.error("--min-score requires --score-column.")

    hf_token = args.hf_token or os.environ.get("HF_TOKEN")

    run_pipeline(
        dataset_name=dataset_name,
        repo=repo or f"local:{args.local_dir}",
        glob_pattern=glob_pattern,
        text_column=text_column,
        output_root=Path(args.output_dir),
        tmp_dir=Path(args.tmp_dir),
        tokenizer_id=args.tokenizer,
        shard_tokens=args.shard_tokens,
        val_tokens=args.val_tokens,
        max_tokens=args.max_tokens,
        batch_size=args.batch_size,
        score_column=args.score_column,
        min_score=args.min_score,
        swh_blob_column=swh_blob_column,
        swh_encoding_column=swh_encoding_column,
        swh_workers=args.swh_workers,
        shuffle_files=args.shuffle_files,
        seed=args.seed,
        hf_token=hf_token,
        local_parquet_dir=Path(args.local_dir) if args.local_dir else None,
        max_doc_chars=args.max_doc_chars,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
