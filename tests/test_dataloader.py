from pathlib import Path

import numpy as np
import pytest
import torch

from model_300m.dataloader import (
    HEADER_INTS,
    SHARD_MAGIC,
    SHARD_VERSION,
    build_dataloaders,
    parse_token_count,
)
from model_300m.scheduler import WSDSScheduler
from model_300m.training_config import TrainingConfig


def _write_fake_shard(path: Path, tokens: np.ndarray, vocab_size: int = 256, eos_id: int = 0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    header = np.zeros(HEADER_INTS, dtype="<i4")
    header[0] = SHARD_MAGIC
    header[1] = SHARD_VERSION
    header[2] = int(tokens.size)
    header[3] = int(vocab_size)
    header[4] = int(eos_id)
    header[5] = 2  # uint16
    with open(path, "wb") as f:
        header.tofile(f)
        np.asarray(tokens, dtype="<u2").tofile(f)


def test_parse_token_count():
    assert parse_token_count("4B") == 4_000_000_000
    assert parse_token_count("1.5b") == 1_500_000_000
    assert parse_token_count("500M") == 500_000_000
    assert parse_token_count("250k") == 250_000
    assert parse_token_count("10_000") == 10_000
    assert parse_token_count(2048) == 2048
    with pytest.raises(ValueError):
        parse_token_count("0")
    with pytest.raises(ValueError):
        parse_token_count("-5M")
    with pytest.raises(ValueError):
        parse_token_count(True)


def test_training_config_has_phase_dicts():
    tcfg = TrainingConfig()
    assert isinstance(tcfg.stable_datasets, dict) and len(tcfg.stable_datasets) == 4
    assert isinstance(tcfg.decay_datasets, dict) and len(tcfg.decay_datasets) == 0
    assert tcfg.data_dir == "raw_data"
    assert tcfg.batch_size == 2 and tcfg.grad_accum_steps == 32


def test_stable_and_decay_quota_mixing_and_resume(tmp_path: Path):
    ds_a = tmp_path / "ds_a"
    ds_b = tmp_path / "ds_b"
    ds_hq = tmp_path / "ds_hq"
    stage_dir = tmp_path / "stage"

    seq_len = 16
    batch_size = 2  # 32 tokens per batch
    _write_fake_shard(ds_a / "train_000000.bin", np.full(1024, 1, dtype=np.uint16))
    _write_fake_shard(ds_a / "val_000000.bin", np.full(256, 2, dtype=np.uint16))
    _write_fake_shard(ds_b / "train_000000.bin", np.full(1024, 3, dtype=np.uint16))
    _write_fake_shard(ds_hq / "train_000000.bin", np.full(1024, 9, dtype=np.uint16))
    _write_fake_shard(ds_hq / "val_000000.bin", np.full(256, 8, dtype=np.uint16))

    stable_loader, decay_loader, val_loaders = build_dataloaders(
        stable_datasets={str(ds_a): 320, str(ds_b): 160},
        decay_datasets={str(ds_hq): 160},
        seq_len=seq_len,
        batch_size=batch_size,
        vocab_size=256,
        seed=42,
        stage_to_local=True,
        stage_dir=stage_dir,
    )

    assert decay_loader is not None
    assert stable_loader.target_total_tokens == 480
    assert decay_loader.target_total_tokens == 160
    assert set(val_loaders.keys()) == {"ds_a", "ds_hq"}

    # Exact remaining-token quota mixing hits 320 and 160 exactly (15 batches = 480 tokens)
    for _ in range(15):
        x, y = stable_loader.next_batch()
        assert x.shape == (batch_size, seq_len)
        assert y.shape == (batch_size, seq_len)
    assert stable_loader.tokens_consumed.tolist() == [320, 160]

    # Checkpoint resume matches next batches identically
    snap_s = stable_loader.state_dict()
    snap_d = decay_loader.state_dict()
    xs1, ys1 = stable_loader.next_batch()
    xd1, yd1 = decay_loader.next_batch()
    assert bool((xd1 == 9).all())

    stable_loader.load_state_dict(snap_s)
    decay_loader.load_state_dict(snap_d)
    xs2, ys2 = stable_loader.next_batch()
    xd2, yd2 = decay_loader.next_batch()
    assert torch.equal(xs1, xs2) and torch.equal(ys1, ys2)
    assert torch.equal(xd1, xd2) and torch.equal(yd1, yd2)

    # Automatic WSD-S window derived from stable_steps + decay_steps
    tokens_per_step = batch_size * seq_len  # 32
    stable_steps = stable_loader.target_total_tokens // tokens_per_step  # 15
    decay_steps = decay_loader.target_total_tokens // tokens_per_step  # 5
    sched = WSDSScheduler(
        total_steps=stable_steps + decay_steps,
        warmup_steps=2,
        min_lr_ratio=0.1,
        decay_windows=((stable_steps, stable_steps + decay_steps),),
    )
    assert sched.get_multiplier(15)[1] == "stable"
    assert sched.get_multiplier(16)[1] == "decay"
    assert sched.get_multiplier(20)[1] == "decay"


def test_shard_staging_copies_and_releases_old_shard(tmp_path: Path):
    ds = tmp_path / "ds_stage"
    stage_dir = tmp_path / "local_stage"
    _write_fake_shard(ds / "train_000000.bin", np.full(100, 11, dtype=np.uint16))
    _write_fake_shard(ds / "train_000001.bin", np.full(100, 22, dtype=np.uint16))
    _write_fake_shard(ds / "val_000000.bin", np.full(100, 33, dtype=np.uint16))

    stable_loader, decay_loader, val_loaders = build_dataloaders(
        stable_datasets={str(ds): 200},
        seq_len=16,
        batch_size=1,
        vocab_size=256,
        seed=1,
        stage_to_local=True,
        stage_dir=stage_dir,
    )
    assert decay_loader is None

    # One train shard is staged immediately
    staged_train = list(stage_dir.glob("ds_stage__train_*.bin"))
    assert len(staged_train) == 1

    # Advancing past the entire first shard (6 seqs of len 16) releases old shard & stages next
    for _ in range(7):
        stable_loader.next_batch()
    staged_train_after = list(stage_dir.glob("ds_stage__train_*.bin"))
    assert len(staged_train_after) == 1
    assert staged_train_after[0].name != staged_train[0].name

    # Val shard gets staged and stays cached locally
    val_batch = list(val_loaders["ds_stage"].iter_batches(1))
    assert len(val_batch) == 1
    assert (stage_dir / "val_ds_stage__val_000000.bin").exists()
