"""Real pretraining loop for Model_300M.

All hyperparameters, paths, WSD-S schedule settings, and checkpoint options live in
`src/model_300m/training_config.py` — this script takes NO command-line arguments.

Features:
  - WSD-S learning rate schedule (Wen et al., 2024; inverse-proportional decay Eq. 8,
    supports both single-budget runs and multi-stage continual pretraining)
  - Gradient accumulation (reduces Muon Newton-Schulz step frequency & VRAM)
  - Muon (2D hidden weights, eager) + AdamW (embeddings/1D/norms)
  - LigerFusedLinearCrossEntropyLoss + bfloat16 autocast
  - Colab / Google Drive crash-safe atomic checkpointing (step-based, time-based,
    WSD-S decay-endpoint milestones, best-val tracking, and SIGINT/SIGTERM emergency saves)
  - Structured `metrics.jsonl` logging for plotting train/val loss curves

Run from workspace root:
    uv run python -m model_300m.train
"""

from __future__ import annotations

import json
import math
import os

import random
import shutil
import signal
import tarfile
import tempfile
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

# Keep torch.compile / Triton caches on fast local SSD (never directly on Drive FUSE, which
# stalls in uninterruptible D-state on tiny metadata/flock ops), and sync a single .tar archive
# to/from Google Drive once per VM session.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
LOCAL_TORCH_CACHE: Path | None = None
DRIVE_TORCH_CACHE_TAR: Path | None = None


def _cache_fingerprint(root: Path) -> tuple[int, int]:
    """Return (file_count, total_bytes) under `root` to detect newly compiled cache entries."""
    count = 0
    total_bytes = 0
    if not root.exists():
        return (0, 0)
    for dirpath, _dirnames, filenames in os.walk(root):
        for fname in filenames:
            try:
                total_bytes += os.path.getsize(os.path.join(dirpath, fname))
                count += 1
            except OSError:
                continue
    return (count, total_bytes)


def _restore_torch_cache_tar(tar_path: Path, local_root: Path) -> None:
    if not tar_path.exists():
        return
    if _cache_fingerprint(local_root)[0] > 0:
        return  # already populated on this VM
    local_root.mkdir(parents=True, exist_ok=True)
    local_tmp_tar = local_root.parent / f".{tar_path.name}.in"
    t0 = time.time()
    try:
        with open(tar_path, "rb") as src, open(local_tmp_tar, "wb") as dst:
            shutil.copyfileobj(src, dst, length=8 * 1024 * 1024)
        with tarfile.open(local_tmp_tar, "r") as tf:
            tf.extractall(path=local_root, filter="data")
        mb = local_tmp_tar.stat().st_size / (1024 * 1024)
        print(
            f"[CACHE] Restored torch_cache.tar ({mb:.1f} MB) -> {local_root} in {time.time() - t0:.1f}s",
            flush=True,
        )
    except Exception as exc:
        print(
            f"[CACHE] Warning: could not restore {tar_path} ({exc}); will compile fresh.",
            flush=True,
        )
    finally:
        local_tmp_tar.unlink(missing_ok=True)


def _save_torch_cache_tar(
    local_root: Path | None,
    tar_path: Path | None,
    last_fingerprint: tuple[int, int],
) -> tuple[int, int]:
    """Pack local_root into a single uncompressed .tar on Drive if new cache files were written."""
    if local_root is None or tar_path is None:
        return last_fingerprint
    cur = _cache_fingerprint(local_root)
    if cur[0] == 0 or cur == last_fingerprint:
        return last_fingerprint

    tar_path.parent.mkdir(parents=True, exist_ok=True)
    local_tmp_tar = local_root.parent / f".{tar_path.name}.out"
    drive_tmp_tar = tar_path.parent / f".{tar_path.name}.tmp"
    t0 = time.time()
    try:
        with tarfile.open(local_tmp_tar, "w") as tf:
            tf.add(local_root, arcname=".")
        with open(local_tmp_tar, "rb") as src, open(drive_tmp_tar, "wb") as dst:
            shutil.copyfileobj(src, dst, length=8 * 1024 * 1024)
            dst.flush()
            os.fsync(dst.fileno())
        os.replace(drive_tmp_tar, tar_path)
        mb = local_tmp_tar.stat().st_size / (1024 * 1024)
        print(
            f"[CACHE] Saved torch_cache.tar ({mb:.1f} MB, {cur[0]} files) -> {tar_path} in {time.time() - t0:.1f}s",
            flush=True,
        )
        return cur
    except Exception as exc:
        print(f"[CACHE] Warning: failed to save {tar_path}: {exc}", flush=True)
        return last_fingerprint
    finally:
        local_tmp_tar.unlink(missing_ok=True)
        drive_tmp_tar.unlink(missing_ok=True)


if Path("/content/drive/MyDrive").exists():
    LOCAL_TORCH_CACHE = Path("/content/torch_cache")
    DRIVE_TORCH_CACHE_TAR = Path("/content/drive/MyDrive/model_160m_ckpts/torch_cache.tar")
    (LOCAL_TORCH_CACHE / "inductor").mkdir(parents=True, exist_ok=True)
    (LOCAL_TORCH_CACHE / "triton").mkdir(parents=True, exist_ok=True)
    _restore_torch_cache_tar(DRIVE_TORCH_CACHE_TAR, LOCAL_TORCH_CACHE)
    os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(LOCAL_TORCH_CACHE / "inductor"))
    os.environ.setdefault("TRITON_CACHE_DIR", str(LOCAL_TORCH_CACHE / "triton"))
    os.environ.setdefault("TORCHINDUCTOR_FX_GRAPH_CACHE", "1")

import numpy as np
import torch
from liger_kernel.transformers import LigerFusedLinearCrossEntropyLoss

from .config import ModelConfig, medium_config, medium_high_config, small_config
from .dataloader import MixedTrainLoader, ValidationLoader, build_dataloaders, format_tokens
from .model import Model
from .scheduler import WSDSScheduler
from .training_config import TrainingConfig

# ---------------------------------------------------------------------------
# Helpers: seeding, model selection, atomic Colab-safe I/O
# ---------------------------------------------------------------------------


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_model_config(tcfg: TrainingConfig) -> ModelConfig:
    preset = tcfg.model_preset.lower()
    if preset == "small":
        return small_config(loss_fused_lm=tcfg.loss_fused_lm)
    if preset == "medium":
        return medium_config(loss_fused_lm=tcfg.loss_fused_lm)
    if preset == "medium_high":
        return medium_high_config(loss_fused_lm=tcfg.loss_fused_lm)
    if preset == "full":
        return ModelConfig(loss_fused_lm=tcfg.loss_fused_lm)
    raise ValueError(
        f"Unknown model_preset='{tcfg.model_preset}'. "
        "Expected one of: 'small', 'medium', 'medium_high', 'full'."
    )


def atomic_save_checkpoint(payload: dict[str, Any], dest_path: Path) -> None:
    """Crash-safe checkpoint save (stages on local SSD if saving to Google Drive FUSE)."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    is_drive = str(dest_path).startswith("/content/drive")

    if is_drive:
        # Write locally first, then stream in 8 MB chunks to Drive .tmp + atomic replace.
        fd, local_tmp_str = tempfile.mkstemp(prefix=".ckpt_", suffix=".pt", dir="/tmp")
        os.close(fd)
        local_tmp = Path(local_tmp_str)
        drive_tmp = dest_path.parent / f".{dest_path.name}.tmp"
        try:
            torch.save(payload, local_tmp)
            with open(local_tmp, "rb") as src, open(drive_tmp, "wb") as dst:
                shutil.copyfileobj(src, dst, length=8 * 1024 * 1024)
                dst.flush()
                os.fsync(dst.fileno())
            os.replace(drive_tmp, dest_path)
        finally:
            local_tmp.unlink(missing_ok=True)
            drive_tmp.unlink(missing_ok=True)
    else:
        tmp_path = dest_path.parent / f".{dest_path.name}.tmp"
        try:
            with open(tmp_path, "wb") as f:
                torch.save(payload, f)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_path, dest_path)
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise


def append_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
        f.flush()


def prune_periodic_checkpoints(ckpt_dir: Path, keep_last_k: int) -> None:
    if keep_last_k <= 0:
        return
    periodic = sorted(ckpt_dir.glob("step_*.pt"))
    for old in periodic[:-keep_last_k]:
        old.unlink(missing_ok=True)


def capture_rng_state() -> dict[str, Any]:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def restore_rng_state(rng_state: dict[str, Any]) -> None:
    if "python" in rng_state:
        random.setstate(rng_state["python"])
    if "numpy" in rng_state:
        np.random.set_state(rng_state["numpy"])
    if "torch" in rng_state:
        torch.set_rng_state(rng_state["torch"].cpu())
    if torch.cuda.is_available() and rng_state.get("cuda") is not None:
        cuda_states = [s.cpu() for s in rng_state["cuda"]]
        if len(cuda_states) == torch.cuda.device_count():
            torch.cuda.set_rng_state_all(cuda_states)


def format_eta(seconds: float) -> str:
    if not math.isfinite(seconds) or seconds < 0:
        return "--:--"
    s = int(seconds)
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    return f"{h:d}h{m:02d}m" if h > 0 else f"{m:02d}m{sec:02d}s"


# ---------------------------------------------------------------------------
# Optimizer construction & loss / evaluation helpers
# ---------------------------------------------------------------------------


def build_optimizers(
    raw_model: Model,
    tcfg: TrainingConfig,
    device: torch.device,
) -> tuple[torch.optim.Optimizer, torch.optim.Optimizer]:
    muon_params: list[torch.nn.Parameter] = []
    adamw_params: list[torch.nn.Parameter] = []

    for name, p in raw_model.named_parameters():
        if not p.requires_grad:
            continue
        if (
            p.ndim == 2
            and "embed_tokens" not in name
            and "lm_head" not in name
            and "dt_bias" not in name
        ):
            muon_params.append(p)
        else:
            adamw_params.append(p)

    optim_muon = torch.optim.Muon(
        muon_params,
        lr=tcfg.muon_lr,
        weight_decay=tcfg.weight_decay,
        momentum=tcfg.muon_momentum,
        adjust_lr_fn="match_rms_adamw",
    )
    optim_adamw = torch.optim.AdamW(
        adamw_params,
        lr=tcfg.learning_rate,
        betas=tcfg.adamw_betas,
        eps=tcfg.adamw_eps,
        weight_decay=tcfg.adamw_weight_decay,
        fused=(device.type == "cuda"),
    )
    WSDSScheduler.init_optimizer_base_lrs((optim_muon, optim_adamw))
    return optim_muon, optim_adamw


def compute_loss(
    model: torch.nn.Module,
    raw_model: Model,
    loss_fn: LigerFusedLinearCrossEntropyLoss | None,
    x: torch.Tensor,
    y: torch.Tensor,
    fused_lm: bool,
    eval_mode: bool = False,
) -> torch.Tensor:
    if fused_lm:
        assert loss_fn is not None
        h = model(x)
        # Detach lm_head.weight in eval so Liger FLCE skips gradient buffers completely.
        lm_weight = (
            raw_model.lm_head.weight.detach() if eval_mode else raw_model.lm_head.weight
        )
        return loss_fn(lm_weight, h.reshape(-1, h.size(-1)), y.reshape(-1))
    _, loss = model(x, y)
    return loss


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    raw_model: Model,
    loss_fn: LigerFusedLinearCrossEntropyLoss | None,
    val_loaders: dict[str, ValidationLoader],
    tcfg: TrainingConfig,
    device: torch.device,
    use_bf16: bool,
) -> dict[str, float]:
    """Run deterministic validation across all validation datasets."""
    if not val_loaders:
        return {}

    raw_model.eval()
    results: dict[str, float] = {}
    total_loss_sum = 0.0
    total_batches = 0

    try:
        for name, loader in val_loaders.items():
            ds_loss_sum = 0.0
            ds_batches = 0
            for x, y in loader.iter_batches(tcfg.eval_steps):
                x = x.to(device, non_blocking=(device.type == "cuda"))
                y = y.to(device, non_blocking=(device.type == "cuda"))
                with torch.amp.autocast(
                    device_type=device.type,
                    dtype=torch.bfloat16,
                    enabled=use_bf16,
                ):
                    loss = compute_loss(
                        model=model,
                        raw_model=raw_model,
                        loss_fn=loss_fn,
                        x=x,
                        y=y,
                        fused_lm=raw_model.config.loss_fused_lm,
                        eval_mode=True,
                    )
                ds_loss_sum += float(loss.detach().float().item())
                ds_batches += 1

            if ds_batches > 0:
                results[name] = ds_loss_sum / ds_batches
                total_loss_sum += ds_loss_sum
                total_batches += ds_batches
    finally:
        raw_model.train()

    if total_batches > 0:
        results["overall"] = total_loss_sum / total_batches
    return results


# ---------------------------------------------------------------------------
# Checkpoint save / load
# ---------------------------------------------------------------------------


def clean_state_dict(module: torch.nn.Module) -> dict[str, torch.Tensor]:
    """Return a clean state_dict with any `_orig_mod.` wrappers stripped (works with per-layer compile)."""
    cleaned: dict[str, torch.Tensor] = {}
    for k, v in module.state_dict().items():
        new_k = k.replace("._orig_mod.", ".")
        if new_k.startswith("_orig_mod."):
            new_k = new_k[len("_orig_mod.") :]
        cleaned[new_k] = v
    return cleaned


def build_checkpoint_payload(
    *,
    step: int,
    tokens_seen: int,
    best_val_loss: float,
    raw_model: Model,
    optim_muon: torch.optim.Optimizer,
    optim_adamw: torch.optim.Optimizer,
    stable_loader: MixedTrainLoader,
    decay_loader: MixedTrainLoader | None,
    cfg: ModelConfig,
    tcfg: TrainingConfig,
) -> dict[str, Any]:
    return {
        "step": step,
        "tokens_seen": tokens_seen,
        "best_val_loss": best_val_loss,
        "model": clean_state_dict(raw_model),
        "optim_muon": optim_muon.state_dict(),
        "optim_adamw": optim_adamw.state_dict(),
        "stable_loader_state": stable_loader.state_dict(),
        "decay_loader_state": decay_loader.state_dict() if decay_loader is not None else None,
        "rng_state": capture_rng_state(),
        "model_config": asdict(cfg),
        "training_config": asdict(tcfg),
    }


def save_checkpoints(
    *,
    ckpt_dir: Path,
    payload: dict[str, Any],
    keep_last_k: int,
    save_periodic: bool = False,
    save_best: bool = False,
    save_milestone: bool = False,
) -> None:
    step = int(payload["step"])
    t0 = time.time()

    atomic_save_checkpoint(payload, ckpt_dir / "latest.pt")
    tags = ["latest.pt"]

    if save_periodic:
        name = f"step_{step:07d}.pt"
        atomic_save_checkpoint(payload, ckpt_dir / name)
        prune_periodic_checkpoints(ckpt_dir, keep_last_k)
        tags.append(name)

    if save_milestone:
        name = f"milestone_step_{step:07d}.pt"
        atomic_save_checkpoint(payload, ckpt_dir / name)
        tags.append(name)

    if save_best:
        atomic_save_checkpoint(payload, ckpt_dir / "best.pt")
        tags.append("best.pt")

    print(
        f"[CKPT] step={step} | saved {', '.join(tags)} to {ckpt_dir} ({time.time() - t0:.1f}s)",
        flush=True,
    )


def try_resume(
    *,
    ckpt_dir: Path,
    raw_model: Model,
    optim_muon: torch.optim.Optimizer,
    optim_adamw: torch.optim.Optimizer,
    stable_loader: MixedTrainLoader,
    decay_loader: MixedTrainLoader | None,
    tcfg: TrainingConfig,
    device: torch.device,
) -> tuple[int, int, float]:
    """Load latest.pt if present. Returns (start_step, tokens_seen, best_val_loss)."""
    latest_path = ckpt_dir / "latest.pt"
    if not tcfg.resume_from_checkpoint or not latest_path.exists():
        return 0, 0, float("inf")

    print(f"[RESUME] Loading checkpoint from {latest_path} ...", flush=True)
    ckpt = torch.load(latest_path, map_location=device, weights_only=False)

    raw_model.load_state_dict(ckpt["model"])
    optim_muon.load_state_dict(ckpt["optim_muon"])
    optim_adamw.load_state_dict(ckpt["optim_adamw"])

    # Ensure peak `initial_lr` reflects current TrainingConfig (allows clean WSD-S continuation).
    for g in optim_muon.param_groups:
        g["initial_lr"] = float(tcfg.muon_lr)
    for g in optim_adamw.param_groups:
        g["initial_lr"] = float(tcfg.learning_rate)

    if "stable_loader_state" in ckpt:
        stable_loader.load_state_dict(ckpt["stable_loader_state"])
    elif "loader_state" in ckpt:
        stable_loader.load_state_dict(ckpt["loader_state"])

    if decay_loader is not None and ckpt.get("decay_loader_state") is not None:
        decay_loader.load_state_dict(ckpt["decay_loader_state"])

    if "rng_state" in ckpt:
        restore_rng_state(ckpt["rng_state"])

    start_step = int(ckpt["step"])
    tokens_seen = int(ckpt["tokens_seen"])
    best_val_loss = float(ckpt.get("best_val_loss", float("inf")))
    print(
        f"[RESUME] Restored step={start_step:,} | tokens_seen={tokens_seen:,} | "
        f"best_val_loss={best_val_loss:.4f}",
        flush=True,
    )
    return start_step, tokens_seen, best_val_loss


# ---------------------------------------------------------------------------
# Main training loop
# ---------------------------------------------------------------------------


def train() -> None:
    tcfg = TrainingConfig()
    cfg = build_model_config(tcfg)

    use_cuda = torch.cuda.is_available() and (tcfg.device == "cuda")
    device = torch.device("cuda" if use_cuda else "cpu")
    use_bf16 = tcfg.use_bf16 and (device.type == "cuda")

    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")

    seed_everything(tcfg.seed)

    # Guard against unmounted Google Drive when saving checkpoints on Colab.
    ckpt_dir = Path(tcfg.checkpoint_dir)
    if (
        str(ckpt_dir).startswith("/content/drive")
        and not Path("/content/drive/MyDrive").exists()
    ):
        raise RuntimeError(
            "checkpoint_dir points to /content/drive, but Google Drive is not mounted.\n"
            "Mount Drive first: from google.colab import drive; drive.mount('/content/drive')"
        )
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = ckpt_dir / tcfg.metrics_filename

    # 1. Build memmap dataloaders (seq_len = cfg.max_context -> exact multiple of chunk_size_delta).
    stable_loader, decay_loader, val_loaders = build_dataloaders(
        stable_datasets=tcfg.stable_datasets,
        decay_datasets=tcfg.decay_datasets,
        data_dir=tcfg.data_dir,
        seq_len=cfg.max_context,
        batch_size=tcfg.batch_size,
        vocab_size=cfg.vocab_size,
        seed=tcfg.seed,
        pin_memory=(device.type == "cuda"),
        stage_to_local=tcfg.stage_shards_to_local,
        stage_dir=tcfg.shard_stage_dir,
    )

    tokens_per_micro = tcfg.batch_size * cfg.max_context
    tokens_per_step = tokens_per_micro * tcfg.grad_accum_steps

    decay_windows = tcfg.wsd_decay_windows
    if decay_loader is not None:
        stable_steps = max(1, stable_loader.target_total_tokens // tokens_per_step)
        decay_steps = max(1, decay_loader.target_total_tokens // tokens_per_step)
        total_steps = (
            int(tcfg.max_steps)
            if tcfg.max_steps is not None
            else (stable_steps + decay_steps)
        )
        if not decay_windows and total_steps > stable_steps:
            decay_windows = ((stable_steps, total_steps),)
    elif tcfg.max_steps is not None:
        total_steps = int(tcfg.max_steps)
    elif tcfg.stable_datasets:
        total_steps = max(1, stable_loader.target_total_tokens // tokens_per_step)
    elif tcfg.total_tokens is not None:
        total_steps = max(1, tcfg.total_tokens // tokens_per_step)
    else:
        target_tokens = int(round(stable_loader.total_tokens * tcfg.num_epochs))
        total_steps = max(1, target_tokens // tokens_per_step)

    warmup_steps = (
        int(tcfg.warmup_steps)
        if tcfg.warmup_steps is not None
        else int(round(total_steps * tcfg.warmup_frac))
    )

    scheduler = WSDSScheduler(
        total_steps=total_steps,
        warmup_steps=warmup_steps,
        min_lr_ratio=tcfg.min_lr_ratio,
        decay_frac=tcfg.decay_frac,
        decay_windows=decay_windows,
    )

    # 2. Build model & optimizers (resume BEFORE torch.compile to avoid recompilation).
    raw_model = Model(cfg).to(device)
    optim_muon, optim_adamw = build_optimizers(raw_model, tcfg, device)
    optimizers = (optim_muon, optim_adamw)
    loss_fn = (
        LigerFusedLinearCrossEntropyLoss(ignore_index=-100)
        if cfg.loss_fused_lm
        else None
    )

    if tcfg.list_params:
        trainable_params = sum(
            p.numel() for p in raw_model.parameters() if p.requires_grad
        )
        non_embed_params = trainable_params - raw_model.embed_tokens.weight.numel()
        muon_count = sum(
            p.numel() for g in optim_muon.param_groups for p in g["params"]
        )
        adamw_count = sum(
            p.numel() for g in optim_adamw.param_groups for p in g["params"]
        )
        print(f"Unique Trainable: {trainable_params / 1e6:.2f}M", flush=True)
        print(f"Non-Embedding:    {non_embed_params / 1e6:.2f}M", flush=True)
        print(
            f"Optimizer Split:  Muon={muon_count / 1e6:.2f}M | AdamW={adamw_count / 1e6:.2f}M",
            flush=True,
        )

    start_step, tokens_seen, best_val_loss = try_resume(
        ckpt_dir=ckpt_dir,
        raw_model=raw_model,
        optim_muon=optim_muon,
        optim_adamw=optim_adamw,
        stable_loader=stable_loader,
        decay_loader=decay_loader,
        tcfg=tcfg,
        device=device,
    )

    # Snapshot configs to checkpoint directory for reproducibility.
    (ckpt_dir / "config.json").write_text(
        json.dumps(
            {
                "model_config": asdict(cfg),
                "training_config": asdict(tcfg),
                "wsd_s": asdict(scheduler.spec),
                "tokens_per_step": tokens_per_step,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # 3. Compile model AFTER resume (Muon stays eager — compiling it triggers LR-guard recompiles).
    model: torch.nn.Module = raw_model
    if tcfg.compile_model and device.type == "cuda":
        if tcfg.compile_per_layer:
            # All Layer blocks share Layer.forward.__code__, but receive different
            # len(blocks) = 1..num_blocks (x2 for train & no_grad eval). Raise Dynamo's
            # default limit of 8 so num_blocks > 8 never hits FailOnRecompileLimitHit.
            needed_limit = max(64, len(raw_model.layers) * 4 + 16)
            torch._dynamo.config.recompile_limit = max(
                torch._dynamo.config.recompile_limit, needed_limit
            )
            if hasattr(torch._dynamo.config, "cache_size_limit"):
                torch._dynamo.config.cache_size_limit = max(
                    torch._dynamo.config.cache_size_limit, needed_limit
                )
            print(
                f"[COMPILE] Compiling {len(raw_model.layers)} blocks per-layer "
                f"(fullgraph={tcfg.compile_model_fullgraph}, mode='{tcfg.compile_model_mode}', "
                f"recompile_limit={torch._dynamo.config.recompile_limit}) ...",
                flush=True,
            )
            for idx in range(len(raw_model.layers)):
                raw_model.layers[idx] = torch.compile(
                    raw_model.layers[idx],
                    fullgraph=tcfg.compile_model_fullgraph,
                    mode=tcfg.compile_model_mode,
                )
        else:
            print(
                f"[COMPILE] Compiling full model (fullgraph={tcfg.compile_model_fullgraph}, "
                f"mode='{tcfg.compile_model_mode}') ...",
                flush=True,
            )
            model = torch.compile(
                raw_model,
                fullgraph=tcfg.compile_model_fullgraph,
                mode=tcfg.compile_model_mode,
            )

    # Print run summary banner.
    val_summary = (
        ", ".join(f"{k}={v.total_tokens / 1e6:.1f}M" for k, v in val_loaders.items())
        if val_loaders
        else "none"
    )
    decay_line = (
        f"Decay data ({format_tokens(decay_loader.target_total_tokens)}): [{decay_loader.summary()}]\n"
        if decay_loader is not None
        else "Decay data: (reusing stable_datasets)\n"
    )
    print(
        "\n" + "=" * 78 + "\n"
        f"Run: {tcfg.run_name} | preset={tcfg.model_preset} | device={device} | bf16={use_bf16}\n"
        f"Stable data ({format_tokens(stable_loader.target_total_tokens)}): [{stable_loader.summary()}]\n"
        f"{decay_line}"
        f"Val data: [{val_summary}]\n"
        f"Batch: micro={tcfg.batch_size} x accum={tcfg.grad_accum_steps} x ctx={cfg.max_context} "
        f"= {tokens_per_step:,} tok/step\n"
        f"Horizon: step {start_step:,} -> {total_steps:,} ({total_steps * tokens_per_step / 1e6:.1f}M tok)\n"
        f"WSD-S: warmup={scheduler.warmup_steps} | decay_windows={scheduler.decay_windows} | "
        f"min_lr_ratio={scheduler.min_lr_ratio}\n"
        f"Peak LR: muon={tcfg.muon_lr:.2e} | adamw={tcfg.learning_rate:.2e} | "
        f"wd={tcfg.weight_decay} | grad_clip={tcfg.grad_clip}\n"
        f"Checkpoints: {ckpt_dir} (every {tcfg.checkpoint_interval} steps or {tcfg.checkpoint_minutes:.0f} min)\n"
        + "=" * 78
        + "\n",
        flush=True,
    )

    if start_step >= total_steps:
        print(
            f"[DONE] Checkpoint is already at step {start_step} >= total_steps ({total_steps}). "
            "Increase `total_tokens`, `max_steps`, or add a new WSD-S window in training_config.py to continue.",
            flush=True,
        )
        return

    # 4. Graceful SIGTERM handler (Colab often sends SIGTERM shortly before VM shutdown).
    stop_requested = False

    def _handle_sigterm(signum: int, _frame: Any) -> None:
        nonlocal stop_requested
        stop_requested = True
        print(
            f"\n[SIGNAL] Received signal {signum}; will checkpoint after current step and exit.",
            flush=True,
        )

    prev_sigterm = signal.signal(signal.SIGTERM, _handle_sigterm)

    # 5. Optional baseline evaluation at step 0 before training starts.
    if start_step == 0 and tcfg.eval_at_step_zero and val_loaders:
        val_losses = evaluate(
            model, raw_model, loss_fn, val_loaders, tcfg, device, use_bf16
        )
        overall_val = val_losses.get("overall", float("inf"))
        ppl = math.exp(min(overall_val, 20.0))
        print(f"[VAL] step=0 | val_loss={overall_val:.4f} | ppl={ppl:.2f}", flush=True)
        append_jsonl(
            metrics_path,
            {
                "type": "val",
                "step": 0,
                "tokens": 0,
                "val_loss": overall_val,
                "ppl": ppl,
                "per_dataset": {k: v for k, v in val_losses.items() if k != "overall"},
                "time": time.time(),
            },
        )

    # 6. Training loop
    cache_fp = _cache_fingerprint(LOCAL_TORCH_CACHE) if LOCAL_TORCH_CACHE is not None else (0, 0)
    raw_model.train()
    for opt in optimizers:
        opt.zero_grad(set_to_none=True)

    last_ckpt_time = time.time()
    last_log_time = time.time()
    log_tokens = 0
    step = start_step

    try:
        for next_step in range(start_step + 1, total_steps + 1):
            mult, phase = scheduler.step_optimizers(optimizers, next_step)

            accum_loss = torch.zeros((), device=device, dtype=torch.float32)

            active_loader = (
                decay_loader
                if (decay_loader is not None and phase == "decay")
                else stable_loader
            )

            for _ in range(tcfg.grad_accum_steps):
                x, y = active_loader.next_batch()
                x = x.to(device, non_blocking=(device.type == "cuda"))
                y = y.to(device, non_blocking=(device.type == "cuda"))

                with torch.amp.autocast(
                    device_type=device.type,
                    dtype=torch.bfloat16,
                    enabled=use_bf16,
                ):
                    loss = compute_loss(
                        model=model,
                        raw_model=raw_model,
                        loss_fn=loss_fn,
                        x=x,
                        y=y,
                        fused_lm=cfg.loss_fused_lm,
                        eval_mode=False,
                    )
                    scaled_loss = loss / tcfg.grad_accum_steps

                scaled_loss.backward()
                accum_loss += loss.detach().float()

            if tcfg.grad_clip > 0.0:
                grad_norm = float(
                    torch.nn.utils.clip_grad_norm_(
                        raw_model.parameters(), tcfg.grad_clip
                    ).item()
                )
            else:
                grad_norm = 0.0

            for opt in optimizers:
                opt.step()
            for opt in optimizers:
                opt.zero_grad(set_to_none=True)

            step = next_step
            tokens_seen += tokens_per_step
            log_tokens += tokens_per_step

            # --- Logging ---
            is_final = step == total_steps
            is_boundary = tcfg.eval_at_decay_boundaries and (
                scheduler.is_decay_start(step) or scheduler.is_decay_end(step)
            )
            if (
                step % tcfg.log_interval == 0
                or step == start_step + 1
                or is_final
                or is_boundary
            ):
                now = time.time()
                dt = max(now - last_log_time, 1e-6)
                tok_per_sec = log_tokens / dt
                remaining_tokens = max(0, (total_steps - step) * tokens_per_step)
                eta_sec = remaining_tokens / max(tok_per_sec, 1e-6)
                train_loss = float((accum_loss / tcfg.grad_accum_steps).item())
                lr_muon = optim_muon.param_groups[0]["lr"]
                lr_adamw = optim_adamw.param_groups[0]["lr"]

                print(
                    f"step {step:6d}/{total_steps} | tok {tokens_seen / 1e6:7.2f}M | "
                    f"{phase:6s} | loss {train_loss:.4f} | gnorm {grad_norm:.3f} | "
                    f"lr {lr_muon:.2e} | {tok_per_sec / 1e3:6.1f}k tok/s | eta {format_eta(eta_sec)}",
                    flush=True,
                )
                append_jsonl(
                    metrics_path,
                    {
                        "type": "train",
                        "step": step,
                        "tokens": tokens_seen,
                        "phase": phase,
                        "lr_mult": mult,
                        "lr_muon": lr_muon,
                        "lr_adamw": lr_adamw,
                        "train_loss": train_loss,
                        "grad_norm": grad_norm,
                        "tok_per_sec": tok_per_sec,
                        "time": now,
                    },
                )
                last_log_time = now
                log_tokens = 0

            # Sync newly compiled Inductor/Triton kernels back to Drive as one .tar once after step 1.
            if step == start_step + 1 and LOCAL_TORCH_CACHE is not None:
                cache_fp = _save_torch_cache_tar(
                    LOCAL_TORCH_CACHE, DRIVE_TORCH_CACHE_TAR, cache_fp
                )
                last_log_time = time.time()

            # --- Validation ---
            need_eval = bool(val_loaders) and (
                step % tcfg.eval_interval == 0 or is_final or is_boundary
            )
            is_new_best = False
            if need_eval:
                val_losses = evaluate(
                    model, raw_model, loss_fn, val_loaders, tcfg, device, use_bf16
                )
                overall_val = val_losses.get("overall", float("inf"))
                ppl = math.exp(min(overall_val, 20.0))
                if overall_val < best_val_loss:
                    best_val_loss = overall_val
                    is_new_best = True
                marker = " *BEST*" if is_new_best else ""
                boundary_tag = (
                    " [DECAY_START]"
                    if scheduler.is_decay_start(step)
                    else (" [DECAY_END]" if scheduler.is_decay_end(step) else "")
                )
                print(
                    f"[VAL] step={step:6d} | tok={tokens_seen / 1e6:7.2f}M | "
                    f"val_loss={overall_val:.4f} | ppl={ppl:.2f} | "
                    f"best={best_val_loss:.4f}{marker}{boundary_tag}",
                    flush=True,
                )
                append_jsonl(
                    metrics_path,
                    {
                        "type": "val",
                        "step": step,
                        "tokens": tokens_seen,
                        "phase": phase,
                        "val_loss": overall_val,
                        "best_val_loss": best_val_loss,
                        "ppl": ppl,
                        "per_dataset": {
                            k: v for k, v in val_losses.items() if k != "overall"
                        },
                        "time": time.time(),
                    },
                )
                # Reset throughput window so eval time doesn't skew tok/s.
                if LOCAL_TORCH_CACHE is not None:
                    cache_fp = _save_torch_cache_tar(
                        LOCAL_TORCH_CACHE, DRIVE_TORCH_CACHE_TAR, cache_fp
                    )
                last_log_time = time.time()
                log_tokens = 0

            # --- Checkpointing ---
            elapsed_min = (time.time() - last_ckpt_time) / 60.0
            is_periodic = step % tcfg.checkpoint_interval == 0
            is_time_ckpt = (
                tcfg.checkpoint_minutes > 0 and elapsed_min >= tcfg.checkpoint_minutes
            )
            is_milestone = tcfg.save_milestone_at_decay_end and scheduler.is_decay_end(
                step
            )

            if (
                is_periodic
                or is_time_ckpt
                or is_milestone
                or is_new_best
                or is_final
                or stop_requested
            ):
                payload = build_checkpoint_payload(
                    step=step,
                    tokens_seen=tokens_seen,
                    best_val_loss=best_val_loss,
                    raw_model=raw_model,
                    optim_muon=optim_muon,
                    optim_adamw=optim_adamw,
                    stable_loader=stable_loader,
                    decay_loader=decay_loader,
                    cfg=cfg,
                    tcfg=tcfg,
                )
                save_checkpoints(
                    ckpt_dir=ckpt_dir,
                    payload=payload,
                    keep_last_k=tcfg.keep_last_k_checkpoints,
                    save_periodic=is_periodic,
                    save_best=is_new_best,
                    save_milestone=is_milestone,
                )
                last_ckpt_time = time.time()
                last_log_time = time.time()
                log_tokens = 0

            if stop_requested:
                print(
                    f"[EXIT] Cleanly stopped after checkpointing step={step}.",
                    flush=True,
                )
                return

        print(
            f"\n[COMPLETE] Finished step={step:,} | tokens={tokens_seen:,} | "
            f"best_val_loss={best_val_loss:.4f} | metrics={metrics_path}",
            flush=True,
        )

    except KeyboardInterrupt:
        print(
            f"\n[INTERRUPTED] Saving emergency checkpoint at step={step} before exit ...",
            flush=True,
        )
        if step > start_step:
            payload = build_checkpoint_payload(
                step=step,
                tokens_seen=tokens_seen,
                best_val_loss=best_val_loss,
                raw_model=raw_model,
                optim_muon=optim_muon,
                optim_adamw=optim_adamw,
                stable_loader=stable_loader,
                decay_loader=decay_loader,
                cfg=cfg,
                tcfg=tcfg,
            )
            save_checkpoints(
                ckpt_dir=ckpt_dir,
                payload=payload,
                keep_last_k=tcfg.keep_last_k_checkpoints,
            )
        raise
    finally:
        signal.signal(signal.SIGTERM, prev_sigterm)


if __name__ == "__main__":
    train()
