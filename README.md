# Model_300M — Training & Config Guide

Run training from the project root:
```bash
uv run python -m model_300m.train
```
`train.py` takes **no command-line arguments** — everything is controlled in [src/model_300m/training_config.py](src/model_300m/training_config.py).

---

## `training_config.py` Cheat Sheet

### 1. Run & Model
- **`run_name`**: Label printed in logs and saved in `config.json`.
- **`model_preset`**: Which model size to build from [config.py](src/model_300m/config.py): `"small"`, `"medium"` (16M test), `"medium_high"`, or `"full"` (300M).
- **`loss_fused_lm`**: `True` uses Liger's memory-saving fused cross-entropy loss; `False` computes full logits.
- **`device`**: `"cuda"` (falls back to CPU if no GPU) or `"cpu"`.
- **`seed`**: Random seed for weights and data shuffling.
- **`list_params`**: Prints parameter counts at startup.

### 2. Data Paths
- **`data_dir`**: Folder with `train_*.bin` and `val_*.bin` shards (e.g. `"raw_data"`).
- **`dataset_weights`**: Dictionary of `{folder: weight}` for mixing multiple datasets (for example: FineWeb-Edu `0.40`, Cosmopedia `0.15`, Stack-Edu `0.35`, FineMath `0.10`). When non-empty, it overrides `data_dir`.

### 3. Batch Size & How Many Steps It Runs
- **`batch_size`**: Micro-batch size per forward/backward pass.
- **`grad_accum_steps`**: Number of micro-batches before one optimizer step.
  - *Tokens per step* = `batch_size * max_context * grad_accum_steps`.
  - Higher `grad_accum_steps` saves VRAM and runs Muon less often.
- **How `total_steps` is chosen (in priority order):**
  1. **`max_steps`**: If set (e.g. `5000`), trains for that exact number of steps.
  2. **`total_tokens`**: Else if set (e.g. `6_000_000_000`), runs `total_tokens // tokens_per_step` steps.
  3. **`num_epochs`**: If both above are `None`, trains for `num_epochs` passes over all `train_*.bin` tokens (default `1.0`).
- **`training_steps`**: Only used by `profile.py` (ignored by `train.py`).

### 4. Optimizers (Muon + AdamW)
- **`muon_lr`** / **`learning_rate`**: Peak learning rates for Muon (2D hidden matrices) and AdamW (embeddings, norms, 1D params).
- **`weight_decay`** / **`adamw_weight_decay`**: Weight decay for Muon (`0.1`) and AdamW (`0.0`).
- **`muon_momentum`**: Momentum for Muon (`0.95`).
- **`adamw_betas`** / **`adamw_eps`**: Standard AdamW hyperparameters.
- **`grad_clip`**: Clips total gradient norm (`1.0`). Set `0.0` to turn off.

### 5. WSD-S Learning Rate Schedule
Warmup → Stable (constant peak LR) → Decay (fast inverse-proportional drop at the end).
- **`warmup_steps`** / **`warmup_frac`**: Warmup length. If `warmup_steps` is `None`, uses `warmup_frac * total_steps` (default `3%`).
- **`decay_frac`**: Fraction of steps spent decaying at the end (default `0.10` = last 10%).
- **`min_lr_ratio`**: Final LR as a fraction of peak LR (default `0.1`, so `1e-3` decays to `1e-4`).
- **`wsd_decay_windows`**: Leave empty `()` for normal runs. If you want to continue a finished run, just increase `max_steps` (or `total_tokens` / `num_epochs`) and rerun — LR automatically jumps back to peak and decays over the new final 10%.

### 6. Precision & `torch.compile`
- **`use_bf16`**: Uses `bfloat16` autocast on CUDA.
- **`compile_model`** / **`compile_model_fullgraph`** / **`compile_model_mode`**: Compiles the model (`"default"` mode works cleanly with grad accumulation and eval).
- **`compile_muon`** / **`compile_muon_mode`**: Compiles Muon's step. Keep `compile_muon_mode = "default"` (never `"reduce-overhead"`, which is unstable with Muon).

### 7. Logging & Validation
- **`log_interval`**: Prints train loss and writes `metrics.jsonl` every N steps.
- **`eval_interval`**: Runs validation every N steps.
- **`eval_steps`**: Number of validation micro-batches per eval pass.
- **`eval_at_step_zero`**: Evaluates once before step 1 as a baseline.
- **`eval_at_decay_boundaries`**: Automatically evaluates right before decay starts and right at decay end.
- **`metrics_filename`**: File inside `checkpoint_dir` storing all train/val points for plotting (`"metrics.jsonl"`).

### 8. Crash-Safe Checkpointing
- **`checkpoint_dir`**: Where checkpoints and `metrics.jsonl` are saved (point this to Google Drive on Colab, e.g. `"/content/drive/MyDrive/model_300m_ckpts/run1"`).
- **`resume_from_checkpoint`**: `True` automatically resumes from `latest.pt` if it exists.
- **`checkpoint_interval`**: Saves `latest.pt` + `step_XXXXXXX.pt` every N steps.
- **`checkpoint_minutes`**: Also saves `latest.pt` if N minutes passed since the last save (protects against Colab timeouts).
- **`save_milestone_at_decay_end`**: Permanently saves `milestone_step_XXXXXXX.pt` at the end of a decay phase.
- **`keep_last_k_checkpoints`**: How many rolling `step_*.pt` files to keep (`latest.pt`, `best.pt`, and `milestone_step_*.pt` are never deleted).
