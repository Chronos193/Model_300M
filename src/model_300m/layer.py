import torch
import torch.nn as nn
import torch.nn.functional as F
from .attention import GatedFullAttention
from .deltanet import GatedDeltaNet
from .mlp import SwiGLU, ReLU_SQ
from .norm import ZeroCenteredRMSNorm


class MultiHeadAttenResRouter(nn.Module):
    def __init__(self, d_model, nheads):
        super().__init__()
        self.nheads = nheads
        self.head_dim = d_model//nheads
        self.norm = ZeroCenteredRMSNorm(normalized_shape=self.head_dim)
        self.query = nn.Parameter(torch.zeros(d_model,))

    def forward(self, sources: list[torch.Tensor]) -> torch.Tensor: 
        original_dtype = sources[0].dtype
        query = self.query.reshape(self.nheads, 1, self.head_dim)
        V = torch.stack(sources, dim=-2) # Value # B. T. S. D
        (B, T, S, D) = V.shape
        V = V.view(B, T, S, self.nheads, self.head_dim).transpose(dim0=2, dim1=3) # B, T, H, S, d
        K = self.norm(V) # B, T, H, S, d
        logits = (K.float() * query.float()).sum(dim=-1, keepdim=True) # upcast # B, T, H, S, 1
        alpha = F.softmax(logits, dim=-2) # B, T, H, logits_S, 1
        out = (alpha * V.float()).sum(dim=-2).reshape(B, T, D).to(original_dtype)

        return out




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
            

    def forward(self, blocks: list[torch.Tensor]) -> torch.Tensor:
        # Sublayer 1 (GDN-2 #1): no partial exists yet, so route over past blocks only
        h = self.router1(blocks)
        partial = self.delta_net1(self.pre_norm1(h))

        # Sublayer 2 (MLP #1): route over past blocks + current partial sum
        h = self.router2(blocks + [partial])
        partial = partial + self.mlp1(h)  # mlp1 already applies its own pre-norm

        # Sublayer 3 (GDN-2 #2)
        h = self.router3(blocks + [partial])
        partial = partial + self.delta_net2(self.pre_norm2(h))

        # Sublayer 4 (MLP #2)
        h = self.router4(blocks + [partial])
        partial = partial + self.mlp2(h)

        # Sublayer 5 (Full Attention)
        h = self.router5(blocks + [partial])
        partial = partial + self.atten(self.pre_norm3(h))

        # Sublayer 6 (MLP #3)
        h = self.router6(blocks + [partial])
        partial = partial + self.mlp3(h)

        # Return this block's completed sum b_n
        return partial

        

        

