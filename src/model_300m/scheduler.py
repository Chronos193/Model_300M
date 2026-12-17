"""WSD-S (Warmup-Stable-Decay-Simplified) learning rate scheduler.

Implements Equations (7) and (8) from:
  "Understanding Warmup-Stable-Decay Learning Rates: A River Valley Loss Landscape Perspective"
  Kaiyue Wen, Zhiyuan Li, Jason Wang, David Hall, Percy Liang, Tengyu Ma (2024)
  https://arxiv.org/abs/2410.05192

Schedule structure (1-indexed optimizer step t in 1..total_steps):
  1. Warmup:  1 <= t <= warmup_steps
       mult(t) = t / warmup_steps
  2. Stable:  constant peak LR (mult = 1.0), including immediately after any previous
              decay window T_i ends (WSD-S resumes directly from the decayed checkpoint
              at peak LR without rolling back to a pre-decay branch).
  3. Decay:   for each window (D_i, T_i) with D_i < t <= T_i, inverse-proportional decay
              (linearly interpolating 1 / lr from 1 / lr_max to 1 / lr_min):
       1 / mult(t) = (k / L) * (1 / min_lr_ratio) + (1 - k / L) * 1.0
       where k = t - D_i in {1, ..., L} and L = T_i - D_i.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import torch


@dataclass(frozen=True)
class WSDScheduleSpec:
    total_steps: int
    warmup_steps: int
    min_lr_ratio: float
    decay_windows: tuple[tuple[int, int], ...]


class WSDSScheduler:
    """Stateless-by-step WSD-S scheduler supporting multiple optimizers & continual stages."""

    def __init__(
        self,
        total_steps: int,
        warmup_steps: int,
        min_lr_ratio: float = 0.1,
        decay_frac: float = 0.10,
        decay_windows: tuple[tuple[int, int], ...] = (),
    ):
        if total_steps <= 0:
            raise ValueError(f"total_steps must be positive, got {total_steps}")
        if not (0.0 < min_lr_ratio <= 1.0):
            raise ValueError(f"min_lr_ratio must be in (0, 1], got {min_lr_ratio}")

        self.total_steps = int(total_steps)
        self.warmup_steps = max(0, min(int(warmup_steps), self.total_steps))
        self.min_lr_ratio = float(min_lr_ratio)

        if decay_windows:
            windows = tuple(sorted((int(d), int(t)) for d, t in decay_windows))
            prev_t = self.warmup_steps
            for d_i, t_i in windows:
                if d_i < prev_t:
                    raise ValueError(
                        f"WSD-S decay window ({d_i}, {t_i}) overlaps warmup or previous window (prev_end={prev_t})."
                    )
                if t_i <= d_i:
                    raise ValueError(f"WSD-S decay window ({d_i}, {t_i}) must have D_i < T_i.")
                prev_t = t_i
            self.decay_windows = windows
        elif decay_frac > 0.0:
            decay_len = max(1, int(round(self.total_steps * decay_frac)))
            decay_start = max(self.warmup_steps, self.total_steps - decay_len)
            if decay_start < self.total_steps:
                self.decay_windows = ((decay_start, self.total_steps),)
            else:
                self.decay_windows = ()
        else:
            self.decay_windows = ()

        self._decay_starts = frozenset(d_i for d_i, _ in self.decay_windows)
        self._decay_ends = frozenset(t_i for _, t_i in self.decay_windows)

    @property
    def spec(self) -> WSDScheduleSpec:
        return WSDScheduleSpec(
            total_steps=self.total_steps,
            warmup_steps=self.warmup_steps,
            min_lr_ratio=self.min_lr_ratio,
            decay_windows=self.decay_windows,
        )

    def is_decay_start(self, step: int) -> bool:
        """True on the last stable step D_i right before decay begins at D_i + 1."""
        return step in self._decay_starts

    def is_decay_end(self, step: int) -> bool:
        """True on any WSD-S decay endpoint T_i (ideal checkpoint/eval step)."""
        return step in self._decay_ends

    def get_multiplier(self, step: int) -> tuple[float, str]:
        """Return (lr_multiplier, phase_name) for 1-indexed optimizer step `step`."""
        if step <= 0:
            return (1.0 / self.warmup_steps if self.warmup_steps > 0 else 1.0), "warmup"

        if self.warmup_steps > 0 and step <= self.warmup_steps:
            return step / self.warmup_steps, "warmup"

        for d_i, t_i in self.decay_windows:
            if d_i < step <= t_i:
                k = step - d_i
                length = t_i - d_i
                frac = k / length
                # Equation (8): 1/eta(k) = (k/T)*(1/eta_min) + (1 - k/T)*(1/eta_max)
                inv_mult = frac * (1.0 / self.min_lr_ratio) + (1.0 - frac)
                return 1.0 / inv_mult, "decay"

        return 1.0, "stable"

    @staticmethod
    def init_optimizer_base_lrs(optimizers: Iterable[torch.optim.Optimizer]) -> None:
        """Record each param group's peak LR as `initial_lr` before training starts."""
        for opt in optimizers:
            for group in opt.param_groups:
                group.setdefault("initial_lr", float(group["lr"]))

    def step_optimizers(
        self,
        optimizers: Iterable[torch.optim.Optimizer],
        step: int,
    ) -> tuple[float, str]:
        """Set learning rates for 1-indexed `step` on all optimizers. Returns (mult, phase)."""
        mult, phase = self.get_multiplier(step)
        for opt in optimizers:
            for group in opt.param_groups:
                group["lr"] = group["initial_lr"] * mult
        return mult, phase
