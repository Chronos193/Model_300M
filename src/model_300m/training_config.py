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
    # Data Paths (Warmup+Stable Phase & Optional Decay Phase)
    # ------------------------------------------------------------------
    # Token budget per folder: accepts ints (e.g. 200_000_000) or strings like "500K", "10M", "1.5B", "4B".
    # Example for a 10B-token Colab run:
    stable_datasets: dict[str, int | str] = field(
        default_factory=lambda: {
            "/content/drive/MyDrive/model_300m_data/fineweb_edu_10bt": "4B",
            "/content/drive/MyDrive/model_300m_data/cosmopedia_v2": "1.5B",
            "/content/drive/MyDrive/model_300m_data/stack_edu_python": "3.5B",
            "/content/drive/MyDrive/model_300m_data/finemath_4plus": "2B",
        }
    )
    # Optional high-quality datasets used ONLY during the WSD-S decay phase.
    # When non-empty, total_steps = stable_steps + decay_steps and the decay window is placed
    # automatically over the final `decay_steps` (unless `wsd_decay_windows` is set explicitly).
    # Leave empty {} to reuse `stable_datasets` during decay as well.
    decay_datasets: dict[str, int | str] = field(
        default_factory=lambda: {
            "/content/drive/MyDrive/model_300m_data/fineweb_edu_10bt": "100M",
            "/content/drive/MyDrive/model_300m_data/cosmopedia_v2": "200M",
            "/content/drive/MyDrive/model_300m_data/stack_edu_python": "300M",
            "/content/drive/MyDrive/model_300m_data/finemath_4plus": "500M",
        }
    )

    # Fallback single folder (only used when `stable_datasets` is empty {}).
    # data_dir: str = "raw_data"

    # Stage Google Drive shards to local SSD before memmapping (eliminates Drive FUSE random-seek stalls).
    # None = auto-enable only for `/content/drive` paths | True = always stage | False = never stage.
    stage_shards_to_local: bool | None = None
    shard_stage_dir: str | None = (
        None  # default: /content/tmp_shard_cache on Colab, else /tmp/model_300m_shards
    )

    # ------------------------------------------------------------------
    # Batch Size, Gradient Accumulation & Training Horizon
    # ------------------------------------------------------------------
    # Effective tokens per optimizer step = batch_size * grad_accum_steps * max_context.
    # For full config (max_context=4096): 2 * 32 * 4096 = 262,144 tokens/step.
    batch_size: int = 2
    grad_accum_steps: int = 32

    # Training horizon priority:
    # 1. If `max_steps` is set, trains for exactly `max_steps` optimizer steps.
    # 2. Else if `stable_datasets` is non-empty, derives steps from the sum of token budgets
    #    in `stable_datasets` (+ `decay_datasets` if non-empty).
    # 3. Else if `total_tokens` is set, derives steps from `total_tokens`.
    # 4. Else uses `num_epochs` passes over `data_dir`.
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

    # ------------------------------------------------------------------
    # Evaluation & Loss Curve Logging
    # ------------------------------------------------------------------
    log_interval: int = 10  # log train metrics every N optimizer steps
    eval_interval: int = 200  # evaluate validation loss every N optimizer steps
    eval_steps: int = 12  # micro-batches per dataset per eval (12 * 2 * 4096 = ~98K tok/ds -> ~393K across 4 datasets)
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
