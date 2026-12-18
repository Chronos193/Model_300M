from dataclasses import dataclass, field


@dataclass
class TrainingConfig:
    """All training hyperparameters, paths, WSD-S schedule, and checkpoint settings.

    Edit values here directly — train.py takes NO command-line arguments.
    """

    # ------------------------------------------------------------------
    # Run & Model Selection
    # ------------------------------------------------------------------
    run_name: str = "full_run"
    model_preset: str = "full"  # "small" | "medium" | "medium_high" | "full"
    loss_fused_lm: bool = True
    device: str = "cuda"  # "cuda" (auto-falls back to cpu if unavailable) | "cpu"
    seed: int = 42
    list_params: bool = True

    # ------------------------------------------------------------------
    # Data Paths
    # ------------------------------------------------------------------
    # Single dataset directory containing train_*.bin and val_*.bin shards.
    # data_dir: str = "raw_data"
    # Optional weighted multi-dataset mix for full 300M pretraining on Colab/Drive:
    dataset_weights = {
        "/content/drive/MyDrive/model_300m_data/fineweb_edu_10bt": 0.40,
        "/content/drive/MyDrive/model_300m_data/cosmopedia_v2": 0.15,
        "/content/drive/MyDrive/model_300m_data/stack_edu_python": 0.35,
        "/content/drive/MyDrive/model_300m_data/finemath_4plus": 0.10,
    }
    # When non-empty, overrides `data_dir`.
    dataset_weights: dict[str, float] = field(default_factory=dict)

    # ------------------------------------------------------------------
    # Batch Size, Gradient Accumulation & Training Horizon
    # ------------------------------------------------------------------
    # Effective tokens per optimizer step = batch_size * grad_accum_steps * max_context.
    # For medium_config (max_context=256): 32 * 8 * 256 = 65,536 tokens/step.
    # Gradient accumulation runs Muon 8x less often while keeping VRAM small.
    batch_size: int = 16
    grad_accum_steps: int = 8

    # Training horizon:
    # - If `max_steps` is set, trains for exactly `max_steps` optimizer steps.
    # - Else if `total_tokens` is set (e.g. 200_000_000), derives steps from `total_tokens`.
    # - Else (`None`), trains for `num_epochs` full passes over all train_*.bin shards in `data_dir`
    #   (on raw_data = 200M tokens -> ~3,051 optimizer steps at 65,536 tok/step).
    total_tokens: int | None = None
    num_epochs: float = 1.0
    max_steps: int | None = None
    training_steps: int = 20  # kept for src/model_300m/profile.py compatibility

    # ------------------------------------------------------------------
    # Optimizers (Muon for 2D hidden matrices + AdamW for embeddings/norms/1D)
    # ------------------------------------------------------------------
    # With Muon `adjust_lr_fn="match_rms_adamw"`, Muon and AdamW share the same LR scale.
    learning_rate: float = 1e-3  # AdamW peak LR (also used by profile.py)
    muon_lr: float = 1e-3  # Muon peak LR
    weight_decay: float = 0.1  # Muon weight decay
    adamw_weight_decay: float = (
        0.0  # keeps 1D norms, router queries, A_log, dt_bias, embeddings undecayed
    )
    muon_momentum: float = 0.95
    adamw_betas: tuple[float, float] = (0.9, 0.95)
    adamw_eps: float = 1e-8
    grad_clip: float = 1.0  # global L2 gradient norm clipping (0.0 disables)

    # ------------------------------------------------------------------
    # WSD-S LR Schedule (Wen et al., 2024 - arXiv:2410.05192)
    # ------------------------------------------------------------------
    # Linear warmup -> Stable constant peak LR -> Inverse-proportional decay (Eq. 8).
    # In multi-stage continual pretraining, WSD-S resumes at peak LR directly after each T_i.
    warmup_frac: float = 0.03  # used when warmup_steps is None
    warmup_steps: int | None = None  # explicit warmup steps (overrides warmup_frac)
    decay_frac: float = 0.10  # paper Section 5.2.2 recommends 8%..12% (default 10%)
    min_lr_ratio: float = 0.1  # eta_min / eta_max (paper Section 5.2.1 uses 0.1)
    # Optional explicit WSD-S decay windows: tuple of (D_i, T_i) step pairs (1-indexed).
    # On D_i < step <= T_i, LR decays from peak -> min via 1/lr linear interpolation.
    # Leave empty () to automatically place one decay window over the final `decay_frac`.
    wsd_decay_windows: tuple[tuple[int, int], ...] = ()

    # ------------------------------------------------------------------
    # Precision & Compilation
    # ------------------------------------------------------------------
    use_bf16: bool = True
    compile_model: bool = True
    compile_per_layer: bool = (
        True  # compiles each block separately (dramatically faster compile & lower RAM)
    )
    compile_model_fullgraph: bool = True
    compile_model_mode: str = "default"  # safe with grad accumulation and eval
    compile_muon: bool = True
    compile_muon_mode: str = "default"  # NEVER use "reduce-overhead" on Muon (unstable)

    # ------------------------------------------------------------------
    # Evaluation & Loss Curve Logging
    # ------------------------------------------------------------------
    log_interval: int = 10  # log train metrics every N optimizer steps
    eval_interval: int = 100  # evaluate validation loss every N optimizer steps
    eval_steps: int = (
        40  # micro-batches per validation pass (40 * 32 * 256 = 327K val tokens)
    )
    eval_at_step_zero: bool = True  # baseline val loss before step 1
    eval_at_decay_boundaries: bool = (
        True  # auto-eval right at decay start D_i and end T_i
    )
    metrics_filename: str = "metrics.jsonl"

    # ------------------------------------------------------------------
    # Crash-Safe Checkpointing (Colab / Google Drive Ready)
    # ------------------------------------------------------------------
    # Point to Drive on Colab, e.g. "/content/drive/MyDrive/model_300m_ckpts/medium_test".
    checkpoint_dir: str = "/content/drive/MyDrive/model_160m_ckpts/full_model"
    # checkpoint_dir: str = "model_160m_ckpts/full_model"
    resume_from_checkpoint: bool = (
        True  # automatically resumes from <checkpoint_dir>/latest.pt
    )
    checkpoint_interval: int = 200  # save checkpoint every N optimizer steps
    checkpoint_minutes: float = (
        30.0  # also save if N minutes passed since last save (Colab protection)
    )
    save_milestone_at_decay_end: bool = (
        True  # permanently keep checkpoint at every WSD-S endpoint T_i
    )
    keep_last_k_checkpoints: int = (
        3  # rolling count of periodic step_*.pt files to keep
    )

    def __post_init__(self) -> None:
        assert self.batch_size >= 1, "batch_size must be >= 1"
        assert self.grad_accum_steps >= 1, "grad_accum_steps must be >= 1"
        assert 0.0 < self.min_lr_ratio <= 1.0, (
            f"WSD-S inverse-proportional decay requires 0 < min_lr_ratio <= 1.0, got {self.min_lr_ratio}"
        )
        assert 0.0 <= self.decay_frac < 1.0, "decay_frac must be in [0, 1)"
        assert 0.0 <= self.warmup_frac < 1.0, "warmup_frac must be in [0, 1)"
        assert self.compile_muon_mode != "reduce-overhead", (
            "compile_muon_mode='reduce-overhead' is disabled because it is unstable with Muon."
        )
