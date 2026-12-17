#!/usr/bin/env python3
"""Plot train/val loss, WSD-S learning rate, grad norm, and perplexity from metrics.jsonl.

Usage:
    uv run python scripts/plot_metrics.py
    uv run python scripts/plot_metrics.py checkpoints/medium_test/metrics.jsonl
    uv run python scripts/plot_metrics.py checkpoints/medium_test/metrics.jsonl --x tokens
"""

from __future__ import annotations

import argparse
import html
import json
import math
from pathlib import Path
from typing import Any


def load_metrics(path: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load and deduplicate (keeping latest per step) train and val records."""
    train_by_step: dict[int, dict[str, Any]] = {}
    val_by_step: dict[int, dict[str, Any]] = {}

    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            rtype = rec.get("type")
            step = int(rec["step"])
            if rtype == "train":
                train_by_step[step] = rec
            elif rtype == "val":
                val_by_step[step] = rec

    train = [train_by_step[s] for s in sorted(train_by_step)]
    val = [val_by_step[s] for s in sorted(val_by_step)]
    return train, val


def ema(values: list[float], alpha: float = 0.08) -> list[float]:
    if not values:
        return []
    out = [values[0]]
    for v in values[1:]:
        out.append(alpha * v + (1.0 - alpha) * out[-1])
    return out


def find_decay_spans(
    train: list[dict[str, Any]], x_key: str, x_scale: float
) -> list[tuple[float, float]]:
    spans: list[tuple[float, float]] = []
    in_decay = False
    start_x = 0.0
    prev_x = 0.0
    for r in train:
        x = float(r[x_key]) * x_scale
        is_decay = r.get("phase") == "decay"
        if is_decay and not in_decay:
            start_x = x
            in_decay = True
        elif not is_decay and in_decay:
            spans.append((start_x, prev_x))
            in_decay = False
        prev_x = x
    if in_decay:
        spans.append((start_x, prev_x))
    return spans


def print_summary(train: list[dict[str, Any]], val: list[dict[str, Any]]) -> None:
    print(f"Loaded {len(train)} train points, {len(val)} val points.")
    if train:
        last = train[-1]
        avg_tps = sum(r.get("tok_per_sec", 0.0) for r in train) / len(train)
        print(
            f"  Train: step {train[0]['step']} -> {last['step']} "
            f"({last['tokens'] / 1e6:.2f}M tok) | "
            f"last_loss={last['train_loss']:.4f} | avg_speed={avg_tps / 1e3:.1f}k tok/s"
        )
    if val:
        best_rec = min(val, key=lambda r: r["val_loss"])
        last_val = val[-1]
        print(
            f"  Val:   best_loss={best_rec['val_loss']:.4f} (ppl={best_rec['ppl']:.2f} @ step {best_rec['step']}) | "
            f"last_loss={last_val['val_loss']:.4f} (ppl={last_val['ppl']:.2f} @ step {last_val['step']})"
        )


def plot_matplotlib(
    train: list[dict[str, Any]],
    val: list[dict[str, Any]],
    out_png: Path,
    x_key: str,
    x_scale: float,
    x_label: str,
    ema_alpha: float,
    show: bool,
) -> None:
    import matplotlib.pyplot as plt

    tx = [r[x_key] * x_scale for r in train]
    tloss = [r["train_loss"] for r in train]
    tloss_s = ema(tloss, alpha=ema_alpha)
    lr = [r["lr_muon"] for r in train]
    gnorm = [r["grad_norm"] for r in train]

    vx = [r[x_key] * x_scale for r in val]
    vloss = [r["val_loss"] for r in val]
    vppl = [r["ppl"] for r in val]

    decay_spans = find_decay_spans(train, x_key, x_scale)

    fig, axes = plt.subplots(3, 1, figsize=(11, 10), sharex=True, gridspec_kw={"height_ratios": [2.2, 1.0, 1.0]})

    # Panel 1: Train & Val Loss
    ax = axes[0]
    for s, e in decay_spans:
        ax.axvspan(s, e, color="#f59e0b", alpha=0.14, label="WSD-S decay" if s == decay_spans[0][0] else None)
    if tx:
        ax.plot(tx, tloss, color="#93c5fd", alpha=0.45, linewidth=1.0, label="Train loss (raw)")
        ax.plot(tx, tloss_s, color="#2563eb", linewidth=1.8, label=f"Train loss (EMA α={ema_alpha})")
    if vx:
        ax.plot(vx, vloss, color="#dc2626", marker="o", markersize=3.5, linewidth=1.8, label="Val loss")
    ax.set_ylabel("Cross-Entropy Loss")
    ax.set_title(f"Training & Validation Loss ({out_png.parent.name})")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper right")

    # Panel 2: Learning Rate & Grad Norm
    ax2 = axes[1]
    for s, e in decay_spans:
        ax2.axvspan(s, e, color="#f59e0b", alpha=0.14)
    if tx:
        l1 = ax2.plot(tx, lr, color="#059669", linewidth=1.6, label="Muon LR")
        ax2.set_ylabel("Learning Rate", color="#059669")
        ax2_r = ax2.twinx()
        l2 = ax2_r.plot(tx, gnorm, color="#7c3aed", alpha=0.55, linewidth=1.0, label="Grad norm")
        ax2_r.set_ylabel("Grad Norm", color="#7c3aed")
        lines = l1 + l2
        ax2.legend(lines, [l.get_label() for l in lines], loc="upper right")
    ax2.grid(True, alpha=0.25)

    # Panel 3: Validation Perplexity
    ax3 = axes[2]
    for s, e in decay_spans:
        ax3.axvspan(s, e, color="#f59e0b", alpha=0.14)
    if vx:
        ax3.plot(vx, vppl, color="#ea580c", marker="o", markersize=3.5, linewidth=1.8, label="Val perplexity")
        ax3.set_yscale("log")
    ax3.set_ylabel("Perplexity (log)")
    ax3.set_xlabel(x_label)
    ax3.grid(True, alpha=0.25)
    ax3.legend(loc="upper right")

    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    print(f"Saved PNG plot -> {out_png}")
    if show:
        plt.show()
    plt.close(fig)


def _svg_polyline(
    xs: list[float],
    ys: list[float],
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
    w: float,
    h: float,
    pad_l: float,
    pad_t: float,
) -> str:
    dx = max(x_max - x_min, 1e-12)
    dy = max(y_max - y_min, 1e-12)
    pts = []
    for x, y in zip(xs, ys):
        px = pad_l + (x - x_min) / dx * w
        py = pad_t + (1.0 - (y - y_min) / dy) * h
        pts.append(f"{px:.1f},{py:.1f}")
    return " ".join(pts)


def _render_svg_panel(
    title: str,
    y_label: str,
    x_label: str,
    series: list[tuple[str, str, list[float], list[float], float, bool]],
    decay_spans: list[tuple[float, float]],
    x_min: float,
    x_max: float,
    y_min: float | None = None,
    y_max: float | None = None,
    width: int = 980,
    height: int = 290,
) -> str:
    pad_l, pad_r, pad_t, pad_b = 70, 25, 34, 42
    pw = width - pad_l - pad_r
    ph = height - pad_t - pad_b

    all_y = [y for _, _, _, ys, _, _ in series for y in ys if math.isfinite(y)]
    ymin = min(all_y) if y_min is None and all_y else (y_min if y_min is not None else 0.0)
    ymax = max(all_y) if y_max is None and all_y else (y_max if y_max is not None else 1.0)
    if ymax <= ymin:
        ymax = ymin + 1.0
    else:
        margin = (ymax - ymin) * 0.05
        if y_min is None:
            ymin -= margin
        if y_max is None:
            ymax += margin

    parts = [
        f'<svg viewBox="0 0 {width} {height}" width="100%" style="background:#fff;border:1px solid #e5e7eb;border-radius:8px;margin-bottom:14px;">',
        f'<text x="{pad_l}" y="22" font-size="14" font-weight="600" fill="#111827">{html.escape(title)}</text>',
    ]

    # Grid & Y ticks
    for i in range(5):
        frac = i / 4.0
        yv = ymin + (1.0 - frac) * (ymax - ymin)
        py = pad_t + frac * ph
        parts.append(f'<line x1="{pad_l}" y1="{py:.1f}" x2="{pad_l + pw}" y2="{py:.1f}" stroke="#f3f4f6" />')
        lbl = f"{yv:.2e}" if abs(ymax) < 0.05 else f"{yv:.2f}"
        parts.append(
            f'<text x="{pad_l - 8}" y="{py + 4:.1f}" text-anchor="end" font-size="11" fill="#6b7280">{lbl}</text>'
        )

    # X ticks
    dx = max(x_max - x_min, 1e-12)
    for i in range(6):
        frac = i / 5.0
        xv = x_min + frac * (x_max - x_min)
        px = pad_l + frac * pw
        parts.append(f'<line x1="{px:.1f}" y1="{pad_t}" x2="{px:.1f}" y2="{pad_t + ph}" stroke="#f3f4f6" />')
        parts.append(
            f'<text x="{px:.1f}" y="{pad_t + ph + 16}" text-anchor="middle" font-size="11" fill="#6b7280">{xv:.0f}</text>'
        )

    # Shaded WSD-S decay regions
    for s, e in decay_spans:
        sx = pad_l + (s - x_min) / dx * pw
        ex = pad_l + (e - x_min) / dx * pw
        parts.append(
            f'<rect x="{sx:.1f}" y="{pad_t}" width="{max(ex - sx, 1.0):.1f}" height="{ph}" fill="#f59e0b" fill-opacity="0.14" />'
        )

    # Series
    for name, color, xs, ys, lw, markers in series:
        if not xs:
            continue
        pts = _svg_polyline(xs, ys, x_min, x_max, ymin, ymax, pw, ph, pad_l, pad_t)
        parts.append(f'<polyline fill="none" stroke="{color}" stroke-width="{lw}" points="{pts}" />')
        if markers:
            for x, y in zip(xs, ys):
                px = pad_l + (x - x_min) / dx * pw
                py = pad_t + (1.0 - (y - ymin) / max(ymax - ymin, 1e-12)) * ph
                parts.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="3" fill="{color}" />')

    # Axes border & labels
    parts.append(f'<rect x="{pad_l}" y="{pad_t}" width="{pw}" height="{ph}" fill="none" stroke="#d1d5db" />')
    parts.append(
        f'<text x="{pad_l + pw / 2}" y="{height - 6}" text-anchor="middle" font-size="11" fill="#374151">{html.escape(x_label)}</text>'
    )
    parts.append(
        f'<text x="16" y="{pad_t + ph / 2}" text-anchor="middle" font-size="11" fill="#374151" transform="rotate(-90 16 {pad_t + ph / 2})">{html.escape(y_label)}</text>'
    )

    # Legend
    lx = pad_l + 12
    ly = pad_t + 16
    for name, color, *_ in series:
        parts.append(f'<rect x="{lx}" y="{ly - 8}" width="12" height="3" fill="{color}" />')
        parts.append(f'<text x="{lx + 16}" y="{ly - 4}" font-size="11" fill="#111827">{html.escape(name)}</text>')
        lx += 16 + len(name) * 7 + 16

    parts.append("</svg>")
    return "\n".join(parts)


def plot_html(
    train: list[dict[str, Any]],
    val: list[dict[str, Any]],
    out_html: Path,
    x_key: str,
    x_scale: float,
    x_label: str,
    ema_alpha: float,
) -> None:
    tx = [r[x_key] * x_scale for r in train]
    tloss = [r["train_loss"] for r in train]
    tloss_s = ema(tloss, alpha=ema_alpha)
    lr = [r["lr_muon"] for r in train]
    gnorm = [r["grad_norm"] for r in train]

    vx = [r[x_key] * x_scale for r in val]
    vloss = [r["val_loss"] for r in val]

    all_x = tx + vx
    x_min, x_max = (min(all_x), max(all_x)) if all_x else (0.0, 1.0)
    decay_spans = find_decay_spans(train, x_key, x_scale)

    # Clip initial extreme step-0 spike on zoom-free view? Keep full + zoomed loss panels.
    p_loss = _render_svg_panel(
        "Train & Validation Loss (shaded = WSD-S decay)",
        "Loss",
        x_label,
        [
            ("Train (raw)", "#93c5fd", tx, tloss, 1.2, False),
            (f"Train (EMA {ema_alpha})", "#2563eb", tx, tloss_s, 2.0, False),
            ("Val loss", "#dc2626", vx, vloss, 2.0, True),
        ],
        decay_spans,
        x_min,
        x_max,
    )

    # Zoomed panel focusing on post-warmup region (last 90% of loss range)
    post_t = [y for r, y in zip(train, tloss) if r["step"] > 50]
    post_v = [y for r, y in zip(val, vloss) if r["step"] > 50]
    zoom_vals = post_t + post_v
    p_zoom = ""
    if zoom_vals:
        z_min = min(zoom_vals) * 0.98
        z_max = max(zoom_vals) * 1.02
        p_zoom = _render_svg_panel(
            "Train & Validation Loss (Zoomed post-step-50)",
            "Loss",
            x_label,
            [
                ("Train (raw)", "#93c5fd", tx, [min(max(y, z_min), z_max) for y in tloss], 1.1, False),
                (f"Train (EMA {ema_alpha})", "#2563eb", tx, [min(max(y, z_min), z_max) for y in tloss_s], 2.0, False),
                ("Val loss", "#dc2626", vx, [min(max(y, z_min), z_max) for y in vloss], 2.0, True),
            ],
            decay_spans,
            x_min,
            x_max,
            y_min=z_min,
            y_max=z_max,
        )

    p_lr = _render_svg_panel(
        "WSD-S Learning Rate (Muon)",
        "LR",
        x_label,
        [("Muon LR", "#059669", tx, lr, 2.0, False)],
        decay_spans,
        x_min,
        x_max,
    )
    p_gn = _render_svg_panel(
        "Global Gradient Norm",
        "Grad Norm",
        x_label,
        [("Grad norm", "#7c3aed", tx, gnorm, 1.4, False)],
        decay_spans,
        x_min,
        x_max,
    )

    doc = f"""<!doctype html>
<html>
<head>
  <meta charset="utf-8" />
  <title>Loss Curves — {html.escape(out_html.parent.name)}</title>
  <style>body {{ font-family: system-ui, sans-serif; max-width: 1020px; margin: 24px auto; padding: 0 16px; background: #f9fafb; }}</style>
</head>
<body>
  <h2>Run: {html.escape(out_html.parent.name)}</h2>
  {p_loss}
  {p_zoom}
  {p_lr}
  {p_gn}
</body>
</html>"""
    out_html.write_text(doc, encoding="utf-8")
    print(f"Saved HTML plot -> {out_html} (open in browser; install `matplotlib` for PNG export)")


def main() -> None:
    p = argparse.ArgumentParser(description="Plot train/val loss curves from metrics.jsonl.")
    p.add_argument(
        "metrics_path",
        nargs="?",
        default="checkpoints/medium_test/metrics.jsonl",
        help="Path to metrics.jsonl (default: checkpoints/medium_test/metrics.jsonl)",
    )
    p.add_argument("--x", choices=["step", "tokens"], default="step", help="X-axis: step or tokens (millions).")
    p.add_argument("--ema", type=float, default=0.08, help="EMA smoothing factor for train loss (default: 0.08).")
    p.add_argument("--show", action="store_true", help="Display interactive matplotlib window.")
    args = p.parse_args()

    path = Path(args.metrics_path)
    if not path.exists():
        raise FileNotFoundError(f"Metrics file not found: {path}")

    train, val = load_metrics(path)
    print_summary(train, val)

    x_key = "step" if args.x == "step" else "tokens"
    x_scale = 1.0 if args.x == "step" else 1e-6
    x_label = "Optimizer Step" if args.x == "step" else "Tokens Seen (M)"

    try:
        import matplotlib  # noqa: F401

        plot_matplotlib(
            train, val, path.parent / "loss_curves.png", x_key, x_scale, x_label, args.ema, args.show
        )
    except ImportError:
        plot_html(train, val, path.parent / "loss_curves.html", x_key, x_scale, x_label, args.ema)


if __name__ == "__main__":
    main()
