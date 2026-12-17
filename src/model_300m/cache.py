"""Inference cache for Model_300M (Attention KV cache + Gated DeltaNet recurrent/conv state)."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .config import ModelConfig


@dataclass
class AttentionKVState:
    """Pre-allocated KV cache for a single GatedFullAttention sublayer."""

    k: torch.Tensor  # (B, num_kv_heads, max_seq_len, head_dim)
    v: torch.Tensor  # (B, num_kv_heads, max_seq_len, head_dim)
    seq_len: int = 0

    @property
    def max_seq_len(self) -> int:
        return int(self.k.shape[2])

    def reset(self) -> None:
        self.k.zero_()
        self.v.zero_()
        self.seq_len = 0


@dataclass
class DeltaNetState:
    """Recurrent memory matrix S (fp32) and causal Conv1d rolling buffers for one GatedDeltaNet."""

    S: torch.Tensor  # (B, num_heads_delta, head_dim_delta, head_dim_delta), float32
    conv_q: torch.Tensor | None  # (B, d_model, conv_kernel - 1) or None when conv_kernel == 1
    conv_k: torch.Tensor | None
    conv_v: torch.Tensor | None

    def reset(self) -> None:
        self.S.zero_()
        if self.conv_q is not None:
            self.conv_q.zero_()
        if self.conv_k is not None:
            self.conv_k.zero_()
        if self.conv_v is not None:
            self.conv_v.zero_()


@dataclass
class LayerCache:
    """All temporal states for one hybrid block (2x GatedDeltaNet + 1x GatedFullAttention)."""

    delta1: DeltaNetState
    delta2: DeltaNetState
    attn: AttentionKVState

    def reset(self) -> None:
        self.delta1.reset()
        self.delta2.reset()
        self.attn.reset()


class ModelCache:
    """Full inference cache across all blocks of Model_300M."""

    def __init__(
        self,
        layers: list[LayerCache],
        batch_size: int,
        max_seq_len: int,
    ):
        self.layers = layers
        self.batch_size = batch_size
        self.max_seq_len = max_seq_len

    @classmethod
    def allocate(
        cls,
        config: ModelConfig,
        batch_size: int = 1,
        max_seq_len: int | None = None,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> "ModelCache":
        max_len = config.max_context if max_seq_len is None else int(max_seq_len)
        if max_len <= 0 or max_len > config.max_context:
            raise ValueError(
                f"max_seq_len must be in [1, {config.max_context}], got {max_len}"
            )

        attn_head_dim = config.d_model // config.num_q_heads
        delta_head_dim = config.d_model // config.num_heads_delta
        conv_state_len = max(0, config.conv_kernel_delta - 1)

        def _make_delta() -> DeltaNetState:
            # DeltaNet recurrent matrix S is always accumulated in float32 for numerical stability.
            S = torch.zeros(
                (batch_size, config.num_heads_delta, delta_head_dim, delta_head_dim),
                device=device,
                dtype=torch.float32,
            )
            if conv_state_len > 0:
                cq = torch.zeros((batch_size, config.d_model, conv_state_len), device=device, dtype=dtype)
                ck = torch.zeros((batch_size, config.d_model, conv_state_len), device=device, dtype=dtype)
                cv = torch.zeros((batch_size, config.d_model, conv_state_len), device=device, dtype=dtype)
            else:
                cq = ck = cv = None
            return DeltaNetState(S=S, conv_q=cq, conv_k=ck, conv_v=cv)

        layers: list[LayerCache] = []
        for _ in range(config.num_blocks):
            k_buf = torch.zeros(
                (batch_size, config.num_kv_heads, max_len, attn_head_dim),
                device=device,
                dtype=dtype,
            )
            v_buf = torch.zeros(
                (batch_size, config.num_kv_heads, max_len, attn_head_dim),
                device=device,
                dtype=dtype,
            )
            layers.append(
                LayerCache(
                    delta1=_make_delta(),
                    delta2=_make_delta(),
                    attn=AttentionKVState(k=k_buf, v=v_buf, seq_len=0),
                )
            )
        return cls(layers=layers, batch_size=batch_size, max_seq_len=max_len)

    @property
    def seq_len(self) -> int:
        return self.layers[0].attn.seq_len if self.layers else 0

    def reset(self) -> None:
        for layer_cache in self.layers:
            layer_cache.reset()

    def memory_bytes(self) -> int:
        total = 0
        for lc in self.layers:
            total += lc.attn.k.numel() * lc.attn.k.element_size()
            total += lc.attn.v.numel() * lc.attn.v.element_size()
            for ds in (lc.delta1, lc.delta2):
                total += ds.S.numel() * ds.S.element_size()
                for c in (ds.conv_q, ds.conv_k, ds.conv_v):
                    if c is not None:
                        total += c.numel() * c.element_size()
        return total


# Convenient alias
KVCache = ModelCache
