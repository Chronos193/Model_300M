import math

import torch
import torch.nn.functional as F
from torch import nn

from .norm import ZeroCenteredRMSNorm
from .prope import apply_rope, precompute_angles


# BTD -> BTD
class GatedFullAttention(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_q_heads: int,
        num_kv_heads: int,
        max_context: int,
        max_orig_context: int,
        RoPE_frac: float,
    ):
        super().__init__()

        assert d_model % num_q_heads == 0, "Model Dim not divisible by q_heads"
        assert num_q_heads % num_kv_heads == 0, "q_heads not divisble by kv_heads"
        self.head_dim = d_model // num_q_heads
        d_kv = self.head_dim * num_kv_heads
        self.num_q_heads = num_q_heads
        self.num_kv_heads = num_kv_heads

        self.enable_gqa = self.num_q_heads != self.num_kv_heads

        self.RoPE_frac = RoPE_frac

        self.W_q = nn.Linear(d_model, d_model, bias=False)
        self.W_k = nn.Linear(d_model, d_kv, bias=False)
        self.W_v = nn.Linear(d_model, d_kv, bias=False)
        self.W_gate = nn.Linear(d_model, d_model, bias=False)
        self.W_o = nn.Linear(d_model, d_model, bias=False)

        self.norm = ZeroCenteredRMSNorm(normalized_shape=self.head_dim)

        cos, sin, self.mscale = precompute_angles(
            max_context, max_orig_context, self.head_dim
        )
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        self.cos: torch.Tensor
        self.sin: torch.Tensor

    def forward(self, x: torch.Tensor):

        # Step 1
        q = self.W_q(x)
        k = self.W_k(x)
        v = self.W_v(x)
        gate = F.sigmoid(self.W_gate(x))

        (B, T, D) = q.shape

        # Step 2
        q_unnormalized = torch.transpose(
            q.view(B, T, self.num_q_heads, self.head_dim), dim0=1, dim1=2
        )
        k_unnormalized = torch.transpose(
            k.view(B, T, self.num_kv_heads, self.head_dim), dim0=1, dim1=2
        )
        v_unnormalized = torch.transpose(
            v.view(B, T, self.num_kv_heads, self.head_dim), dim0=1, dim1=2
        )
        q_pre_rope = self.norm(q_unnormalized)
        k_pre_rope = self.norm(k_unnormalized)

        # Step 3
        q_rope = apply_rope(
            q_pre_rope, self.cos, self.sin, 0, T, fraction=self.RoPE_frac
        )
        k_rope = apply_rope(
            k_pre_rope, self.cos, self.sin, 0, T, fraction=self.RoPE_frac
        )

        # Step 4
        temp = F.scaled_dot_product_attention(
            q_rope,
            k_rope,
            v_unnormalized,
            is_causal=True,
            enable_gqa=self.enable_gqa,
            scale=(self.mscale**2 / math.sqrt(self.head_dim)),
        )
        temp = temp.transpose(1, 2).contiguous().view(B, T, D)

        # Step 5
        gated_temp = gate * temp

        # Step 6
        out = self.W_o(gated_temp)

        return out
