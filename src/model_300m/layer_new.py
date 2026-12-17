from typing import TYPE_CHECKING

import torch
import torch.nn as nn
import torch.nn.functional as F
from .attention import GatedFullAttention
from .deltanet import GatedDeltaNet
from .mlp import SwiGLU, ReLU_SQ
from .norm import ZeroCenteredRMSNorm

if TYPE_CHECKING:
    from .cache import LayerCache


class MultiHeadAttenResRouter(nn.Module):
    def __init__(self, d_model, nheads):
        super().__init__()
        self.nheads = nheads
        self.head_dim = d_model // nheads
        self.norm = ZeroCenteredRMSNorm(normalized_shape=self.head_dim)
        self.query = nn.Parameter(torch.zeros(d_model,))

    def forward(
        self,
        sources: list[torch.Tensor],
        cached_keys: list[torch.Tensor] | None = None,
    ) -> torch.Tensor:
        original_dtype = sources[0].dtype
        B, T, D = sources[0].shape
        H, d = self.nheads, self.head_dim

        # Fold per-dim RMSNorm weight (1 + w) into query so we never materialize a 5D K tensor
        q_eff = (1.0 + self.norm.weight.float()) * self.query.float().view(H, d)

        if cached_keys is None:
            logits_list = [
                (self.norm.rms_norm(s.view(B, T, H, d).float()) * q_eff).sum(dim=-1)
                for s in sources
            ]
        else:
            logits_list = [(k * q_eff).sum(dim=-1) for k in cached_keys]
            for s in sources[len(cached_keys):]:
                k = self.norm.rms_norm(s.view(B, T, H, d).float())
                logits_list.append((k * q_eff).sum(dim=-1))

        logits = torch.stack(logits_list, dim=-1)  # B, T, H, S
        alpha = F.softmax(logits, dim=-1)          # B, T, H, S

        # Weighted sum directly over source tensors without allocating a stacked 5D V tensor
        out = alpha[..., 0:1] * sources[0].view(B, T, H, d).float()
        for i in range(1, len(sources)):
            out = out + alpha[..., i:i + 1] * sources[i].view(B, T, H, d).float()

        return out.reshape(B, T, D).to(original_dtype)


class Layer(nn.Module):
    def __init__(self, d_model:int, num_q_heads:int, num_kv_heads:int, max_context: int, max_orig_context: int, RoPE_frac: float, num_heads_delta:int, gate_rank_delta:int, chunk_size_delta:int, ff_frac:float, mlp_type:str, nheads_router:int, conv_kernel_delta:int = 4):
        super().__init__()

        self.router1 = MultiHeadAttenResRouter(d_model, nheads_router)
        self.router2 = MultiHeadAttenResRouter(d_model, nheads_router)
        self.router3 = MultiHeadAttenResRouter(d_model, nheads_router)
        self.router4 = MultiHeadAttenResRouter(d_model, nheads_router)
        self.router5 = MultiHeadAttenResRouter(d_model, nheads_router)
        self.router6 = MultiHeadAttenResRouter(d_model, nheads_router)

        self.pre_norm1 = ZeroCenteredRMSNorm(normalized_shape=d_model)
        self.delta_net1 = GatedDeltaNet(d_model, num_heads_delta, gate_rank_delta, chunk_size_delta, conv_kernel_delta)
        self.pre_norm2 = ZeroCenteredRMSNorm(normalized_shape=d_model)
        self.delta_net2 = GatedDeltaNet(d_model, num_heads_delta, gate_rank_delta, chunk_size_delta, conv_kernel_delta)
        self.pre_norm3 = ZeroCenteredRMSNorm(normalized_shape=d_model)
        self.atten = GatedFullAttention(d_model, num_q_heads, num_kv_heads, max_context, max_orig_context, RoPE_frac)

        if mlp_type == "relu_sq":
            self.mlp1 = ReLU_SQ(d_model, ff_frac, enable_pre_norm=True)
            self.mlp2 = ReLU_SQ(d_model, ff_frac, enable_pre_norm=True)
            self.mlp3 = ReLU_SQ(d_model, ff_frac, enable_pre_norm=True)
        else:
            self.mlp1 = SwiGLU(d_model, ff_frac, enable_pre_norm=True)
            self.mlp2 = SwiGLU(d_model, ff_frac, enable_pre_norm=True)
            self.mlp3 = SwiGLU(d_model, ff_frac, enable_pre_norm=True)

    def forward(
        self,
        blocks: list[torch.Tensor],
        cached_block_keys: list[torch.Tensor] | None = None,
        cache: "LayerCache | None" = None,
    ) -> torch.Tensor:
        if cached_block_keys is None:
            B, T, _ = blocks[0].shape
            H, d = self.router1.nheads, self.router1.head_dim
            rms_norm = self.router1.norm.rms_norm
            cached_block_keys = [rms_norm(b.view(B, T, H, d).float()) for b in blocks]

        # Sublayer 1 (GDN-2 #1): no partial exists yet, so route over past blocks only
        h = self.router1(blocks, cached_keys=cached_block_keys)
        partial = self.delta_net1(
            self.pre_norm1(h), delta_cache=cache.delta1 if cache is not None else None
        )

        # Sublayer 2 (MLP #1): route over past blocks + current partial sum
        h = self.router2(blocks + [partial], cached_keys=cached_block_keys)
        partial = partial + self.mlp1(h)  # mlp1 already applies its own pre-norm

        # Sublayer 3 (GDN-2 #2)
        h = self.router3(blocks + [partial], cached_keys=cached_block_keys)
        partial = partial + self.delta_net2(
            self.pre_norm2(h), delta_cache=cache.delta2 if cache is not None else None
        )

        # Sublayer 4 (MLP #2)
        h = self.router4(blocks + [partial], cached_keys=cached_block_keys)
        partial = partial + self.mlp2(h)

        # Sublayer 5 (Full Attention)
        h = self.router5(blocks + [partial], cached_keys=cached_block_keys)
        partial = partial + self.atten(
            self.pre_norm3(h), kv_cache=cache.attn if cache is not None else None
        )

        # Sublayer 6 (MLP #3)
        h = self.router6(blocks + [partial], cached_keys=cached_block_keys)
        partial = partial + self.mlp3(h)

        # Return this block's completed sum b_n
        return partial
