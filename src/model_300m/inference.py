#!/usr/bin/env python3
"""Inference and text generation script for pretrained Model_300M checkpoints.

Loads `config.json` and a `.pt` checkpoint (e.g. `best.pt` / `latest.pt` / `milestone_*.pt`),
initializes the hybrid Attention KV + Gated DeltaNet cache, and generates text with
streaming output.

Examples:
    # Single prompt
    uv run python -m model_300m.inference \
        --config checkpoints/medium_test/config.json \
        --checkpoint checkpoints/medium_test/best.pt \
        --prompt "The meaning of science is" \
        --max-new-tokens 120

    # Interactive REPL mode (omit --prompt)
    uv run python -m model_300m.inference \
        --config checkpoints/medium_test/config.json \
        --checkpoint checkpoints/medium_test/best.pt
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path
from typing import Any, Callable

import torch

from .cache import ModelCache
from .config import ModelConfig
from .model import Model

DEFAULT_TOKENIZER = "HuggingFaceTB/SmolLM2-135M"


def load_model_config(config_path: str | Path) -> ModelConfig:
    """Load ModelConfig from a checkpoint `config.json` (sets loss_fused_lm=False for logits)."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    raw = json.loads(path.read_text(encoding="utf-8"))
    cfg_dict = raw["model_config"] if "model_config" in raw else raw

    valid_fields = {f.name for f in dataclasses.fields(ModelConfig)}
    filtered = {k: v for k, v in cfg_dict.items() if k in valid_fields}
    filtered["loss_fused_lm"] = False
    return ModelConfig(**filtered)


def resolve_dtype(dtype_name: str, device: torch.device) -> torch.dtype:
    name = dtype_name.lower()
    if name == "auto":
        return torch.bfloat16 if device.type == "cuda" else torch.float32
    mapping = {
        "bf16": torch.bfloat16,
        "bfloat16": torch.bfloat16,
        "fp16": torch.float16,
        "float16": torch.float16,
        "fp32": torch.float32,
        "float32": torch.float32,
    }
    if name not in mapping:
        raise ValueError(f"Unsupported dtype '{dtype_name}'. Choose from: auto, bf16, fp16, fp32.")
    return mapping[name]


def _extract_state_dict(ckpt: dict[str, Any]) -> dict[str, torch.Tensor]:
    sd = ckpt["model"] if "model" in ckpt and isinstance(ckpt["model"], dict) else ckpt
    # Strip `_orig_mod.` prefix in case a torch.compile-wrapped model was saved directly.
    cleaned: dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        new_k = k[len("_orig_mod.") :] if k.startswith("_orig_mod.") else k
        cleaned[new_k] = v
    return cleaned


def load_model_from_checkpoint(
    config_path: str | Path,
    checkpoint_path: str | Path,
    device: str | torch.device = "cuda",
    dtype: str | torch.dtype = "auto",
) -> tuple[Model, ModelConfig, dict[str, Any]]:
    """Build Model from `config.json`, load weights from `checkpoint.pt`, and prepare for eval."""
    ckpt_path = Path(checkpoint_path)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint file not found: {ckpt_path}")

    req_dev = torch.device(device)
    if req_dev.type == "cuda" and not torch.cuda.is_available():
        req_dev = torch.device("cpu")
    torch_dtype = resolve_dtype(dtype, req_dev) if isinstance(dtype, str) else dtype

    cfg = load_model_config(config_path)
    model = Model(cfg)

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state_dict = _extract_state_dict(ckpt)
    model.load_state_dict(state_dict, strict=True)

    model = model.to(device=req_dev, dtype=torch_dtype).eval()

    meta: dict[str, Any] = {
        "step": ckpt.get("step") if isinstance(ckpt, dict) else None,
        "tokens_seen": ckpt.get("tokens_seen") if isinstance(ckpt, dict) else None,
        "best_val_loss": ckpt.get("best_val_loss") if isinstance(ckpt, dict) else None,
        "device": str(req_dev),
        "dtype": str(torch_dtype),
    }
    return model, cfg, meta


def sample_next_token(
    logits: torch.Tensor,
    temperature: float = 0.8,
    top_k: int = 50,
    top_p: float = 0.9,
    generated_ids: torch.Tensor | None = None,
    repetition_penalty: float = 1.0,
) -> torch.Tensor:
    """Sample next token IDs of shape (B, 1) from (B, V) logits."""
    logits = logits.float()

    if repetition_penalty != 1.0 and generated_ids is not None and generated_ids.numel() > 0:
        for b in range(logits.shape[0]):
            seen = torch.unique(generated_ids[b])
            scores = logits[b, seen]
            logits[b, seen] = torch.where(
                scores > 0, scores / repetition_penalty, scores * repetition_penalty
            )

    if temperature <= 0.0:
        return torch.argmax(logits, dim=-1, keepdim=True)

    logits = logits / temperature

    if top_k > 0 and top_k < logits.shape[-1]:
        kth = torch.topk(logits, top_k, dim=-1).values[..., -1, None]
        logits = logits.masked_fill(logits < kth, float("-inf"))

    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
        cumulative_probs = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)
        # Keep the first token that pushes cumulative prob above top_p.
        remove_mask = cumulative_probs > top_p
        remove_mask[..., 1:] = remove_mask[..., :-1].clone()
        remove_mask[..., 0] = False
        sorted_logits = sorted_logits.masked_fill(remove_mask, float("-inf"))
        logits = torch.full_like(logits, float("-inf")).scatter(-1, sorted_indices, sorted_logits)

    probs = torch.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1)


def _forward_logits(
    model: Model,
    input_ids: torch.Tensor,
    cache: ModelCache | None = None,
) -> torch.Tensor:
    out = model(input_ids, cache=cache)
    if model.config.loss_fused_lm:
        return model.lm_head(out)
    logits, _ = out
    return logits


@torch.no_grad()
def generate(
    model: Model,
    input_ids: torch.Tensor,
    *,
    max_new_tokens: int = 128,
    temperature: float = 0.8,
    top_k: int = 50,
    top_p: float = 0.9,
    repetition_penalty: float = 1.0,
    eos_token_id: int | None = 0,
    use_cache: bool = True,
    on_token: Callable[[int], None] | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Autoregressively generate tokens from `input_ids` (B, T) using the hybrid cache.

    Returns (full_sequence_ids, timing_stats).
    """
    if input_ids.ndim != 2 or input_ids.shape[1] == 0:
        raise ValueError(f"input_ids must have shape (B, T>=1), got {tuple(input_ids.shape)}")

    device = model.embed_tokens.weight.device
    max_ctx = model.config.max_context
    input_ids = input_ids.to(device=device, dtype=torch.long)

    # Trim oldest prompt tokens if prompt alone would fill or exceed max_context.
    if input_ids.shape[1] >= max_ctx:
        input_ids = input_ids[:, -(max_ctx - 1) :].contiguous()

    B, prompt_len = input_ids.shape
    allowed_new = min(max_new_tokens, max_ctx - prompt_len)
    if allowed_new <= 0:
        return input_ids, {
            "prompt_tokens": float(prompt_len),
            "generated_tokens": 0.0,
            "prefill_sec": 0.0,
            "decode_sec": 0.0,
            "prefill_tok_s": 0.0,
            "decode_tok_s": 0.0,
        }

    cache = (
        model.allocate_cache(batch_size=B, max_seq_len=prompt_len + allowed_new)
        if use_cache
        else None
    )

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    t_pre = time.perf_counter()

    # 1. Prefill
    logits = _forward_logits(model, input_ids, cache=cache)
    next_logits = logits[:, -1, :]

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    prefill_sec = max(time.perf_counter() - t_pre, 1e-9)

    seq = input_ids
    generated_count = 0
    finished = torch.zeros(B, dtype=torch.bool, device=device)

    t_dec = time.perf_counter()
    for step_idx in range(allowed_new):
        next_tok = sample_next_token(
            next_logits,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            generated_ids=seq if repetition_penalty != 1.0 else None,
            repetition_penalty=repetition_penalty,
        )
        seq = torch.cat([seq, next_tok], dim=1)
        generated_count += 1

        if on_token is not None and B == 1:
            on_token(int(next_tok[0, 0].item()))

        if eos_token_id is not None:
            finished |= next_tok.squeeze(-1) == eos_token_id
            if bool(finished.all()):
                break

        if step_idx + 1 >= allowed_new:
            break

        # 2. Cached single-token decode (or full recompute if use_cache=False)
        if use_cache:
            logits = _forward_logits(model, next_tok, cache=cache)
        else:
            logits = _forward_logits(model, seq, cache=None)
        next_logits = logits[:, -1, :]

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    decode_sec = max(time.perf_counter() - t_dec, 1e-9)

    stats = {
        "prompt_tokens": float(prompt_len),
        "generated_tokens": float(generated_count),
        "prefill_sec": prefill_sec,
        "decode_sec": decode_sec,
        "prefill_tok_s": prompt_len / prefill_sec,
        "decode_tok_s": generated_count / decode_sec,
    }
    return seq, stats


def load_tokenizer(tokenizer_id: str):
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise RuntimeError(
            "Missing `transformers`. Install with: uv add transformers (or pip install transformers)"
        ) from exc

    tok = AutoTokenizer.from_pretrained(tokenizer_id, use_fast=True)
    return tok


def run_single_prompt(
    model: Model,
    tokenizer: Any,
    prompt: str,
    args: argparse.Namespace,
) -> None:
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
    if not prompt_ids:
        eos_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0
        prompt_ids = [eos_id]

    input_ids = torch.tensor([prompt_ids], dtype=torch.long)

    print(prompt, end="", flush=True)
    generated_ids: list[int] = []
    prev_text = ""

    def _stream_token(tok_id: int) -> None:
        nonlocal prev_text
        if not args.ignore_eos and tok_id == tokenizer.eos_token_id:
            return
        generated_ids.append(tok_id)
        decoded = tokenizer.decode(generated_ids, skip_special_tokens=False)
        delta = decoded[len(prev_text) :]
        if delta:
            print(delta, end="", flush=True)
            prev_text = decoded

    _, stats = generate(
        model,
        input_ids,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        repetition_penalty=args.repetition_penalty,
        eos_token_id=None if args.ignore_eos else tokenizer.eos_token_id,
        use_cache=not args.no_cache,
        on_token=_stream_token,
    )
    print(
        f"\n\n[STATS] prompt={int(stats['prompt_tokens'])} tok ({stats['prefill_tok_s']:.0f} tok/s) | "
        f"gen={int(stats['generated_tokens'])} tok ({stats['decode_tok_s']:.1f} tok/s) | "
        f"cache={'off' if args.no_cache else 'on'}",
        flush=True,
    )


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run cached inference with a pretrained Model_300M checkpoint.")
    p.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to checkpoint .pt file (e.g. checkpoints/medium_test/best.pt).",
    )
    p.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to config.json (defaults to config.json in the checkpoint directory).",
    )
    p.add_argument(
        "--prompt",
        type=str,
        default=None,
        help="Input prompt text. Omit to enter interactive prompt mode.",
    )
    p.add_argument(
        "--tokenizer",
        type=str,
        default=DEFAULT_TOKENIZER,
        help=f"Hugging Face tokenizer ID or local path (default: {DEFAULT_TOKENIZER}).",
    )
    p.add_argument("--max-new-tokens", type=int, default=128, help="Maximum tokens to generate.")
    p.add_argument("--temperature", type=float, default=0.8, help="Sampling temperature (0 = greedy).")
    p.add_argument("--top-k", type=int, default=50, help="Top-k filtering (0 disables).")
    p.add_argument("--top-p", type=float, default=0.9, help="Nucleus top-p filtering (1.0 disables).")
    p.add_argument("--repetition-penalty", type=float, default=1.0, help="Repetition penalty (1.0 disables).")
    p.add_argument("--ignore-eos", action="store_true", help="Do not stop generation on EOS token.")
    p.add_argument("--device", type=str, default="cuda", help="Device: cuda or cpu (auto-falls back to cpu).")
    p.add_argument("--dtype", type=str, default="auto", help="Model dtype: auto, bf16, fp16, fp32.")
    p.add_argument("--seed", type=int, default=None, help="Optional random seed for reproducible sampling.")
    p.add_argument("--no-cache", action="store_true", help="Disable KV/DeltaNet cache (full recompute per step).")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)

    if args.seed is not None:
        torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)

    ckpt_path = Path(args.checkpoint)
    config_path = Path(args.config) if args.config else ckpt_path.parent / "config.json"

    model, cfg, meta = load_model_from_checkpoint(
        config_path=config_path,
        checkpoint_path=ckpt_path,
        device=args.device,
        dtype=args.dtype,
    )
    n_params = sum(p.numel() for p in model.parameters())
    sample_cache = model.allocate_cache(batch_size=1)
    cache_mb = sample_cache.memory_bytes() / (1024 * 1024)
    del sample_cache

    print(
        f"[MODEL] {ckpt_path} | params={n_params / 1e6:.2f}M | step={meta['step']} | "
        f"val_loss={meta['best_val_loss']} | device={meta['device']} | dtype={meta['dtype']} | "
        f"max_ctx={cfg.max_context} | cache(B=1)={cache_mb:.2f} MB",
        flush=True,
    )

    tokenizer = load_tokenizer(args.tokenizer)

    if args.prompt is not None:
        run_single_prompt(model, tokenizer, args.prompt, args)
        return 0

    print("\nInteractive mode — enter a prompt (or type 'quit' / Ctrl-D to exit).\n")
    while True:
        try:
            prompt = input(">>> ")
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if prompt.strip().lower() in {"quit", "exit"}:
            break
        run_single_prompt(model, tokenizer, prompt, args)
        print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
