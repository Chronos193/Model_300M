from typing import TYPE_CHECKING

import torch
import math
import torch.nn as nn
import torch.nn.functional as F
from .norm import L2Norm, ZeroCenteredRMSNorm
from .kernel import chunk_decay_triton
from torch.utils.checkpoint import checkpoint

if TYPE_CHECKING:
    from .cache import DeltaNetState


def _delta_rule_recurrent(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    b: torch.Tensor,
    w: torch.Tensor,
    initial_state: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact token-by-token Gated Delta Rule recurrence returning (out, final_S)."""
    orig_dtype = q.dtype
    q = q.float()
    k = k.float()
    v = v.float()
    g = g.float()
    b = b.float()
    w = w.float()
    (B, H, T, d_head) = q.shape
    S = (
        initial_state.float()
        if initial_state is not None
        else torch.zeros(B, H, d_head, d_head, device=q.device, dtype=torch.float32)
    )
    o_t_list = []
    for i in range(T):
        S_bar = torch.exp(g[:, :, i, :].reshape(B, H, d_head, 1)) * S
        e_t = b[:, :, i, :] * k[:, :, i, :]
        z_t = w[:, :, i, :] * v[:, :, i, :]
        residual_t_trans = z_t - (e_t.unsqueeze(-2) @ S_bar).squeeze(-2)
        S = S_bar + k[:, :, i, :].unsqueeze(-1) @ residual_t_trans.unsqueeze(-2)
        o_t = (q[:, :, i, :].unsqueeze(-2) @ S).squeeze(-2)
        o_t_list.append(o_t)

    o = torch.stack(o_t_list, dim=2).to(dtype=orig_dtype)
    return o, S


# B , num_heads, T, head_dim ->  B, num_heads, T, head_dim
class GatedDeltaRuleTT(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(
        self,
        q,
        k,
        v,
        g,
        b,
        w,
        initial_state: torch.Tensor | None = None,
        return_state: bool = False,
    ):
        o, S = _delta_rule_recurrent(q, k, v, g, b, w, initial_state=initial_state)
        if return_state:
            return o, S
        return o

def _chunk_decay_ops(gamma_r, e_r, k_r, q_r, lower_mask):
    gamma_row = gamma_r.unsqueeze(-2)
    gamma_col = gamma_r.unsqueeze(-3)
    e_row = e_r.unsqueeze(-2)
    k_col = k_r.unsqueeze(-3)

    diff = gamma_row - gamma_col
    mask = lower_mask.unsqueeze(-1)
    decay = torch.exp(torch.where(mask, diff, 0.0)) * mask
    temp = (e_row * decay * k_col).sum(dim=-1).tril(diagonal=-1)
    P = (q_r.unsqueeze(-2) * decay * k_col).sum(dim=-1)
    return temp, P

# B, num_heads, T, head_dim
class GatedDeltaRuleChunkWise(nn.Module):
    def __init__(self, chuck_size:int):
        super().__init__()
        self.chunk_size = chuck_size

    def forward(
        self,
        q,
        k,
        v,
        g,
        b,
        w,
        initial_state: torch.Tensor | None = None,
        return_state: bool = False,
    ):
        # Fast O(1) recurrent step during single-token or tiny cached decode
        if return_state and q.shape[2] <= 8:
            return _delta_rule_recurrent(q, k, v, g, b, w, initial_state=initial_state)

        orig_dtype = q.dtype
        q = q.float() # upcast 
        k = k.float()
        v = v.float()
        g = g.float()
        b = b.float()
        w = w.float()
        (B, H, T, d_head) = q.shape
        T_orig = T
        pad = (-T) % self.chunk_size
        if pad:
            q, k, v, g, b, w = [F.pad(t, (0, 0, 0, pad)) for t in (q, k, v, g, b, w)]
            T = T + pad
        num_chunks = T // self.chunk_size
        S = (
            initial_state.float()
            if initial_state is not None
            else torch.zeros(B, H, d_head, d_head, device=q.device, dtype=torch.float32)
        )
        eye = torch.eye(self.chunk_size, device=q.device, dtype=torch.float32)

        b_r = b.view(B, H, num_chunks, self.chunk_size, d_head)
        k_r = k.view(B, H, num_chunks, self.chunk_size, d_head)
        g_r = g.view(B, H, num_chunks, self.chunk_size, d_head)
        w_r = w.view(B, H, num_chunks, self.chunk_size, d_head)
        v_r = v.view(B, H, num_chunks, self.chunk_size, d_head)
        q_r = q.view(B, H, num_chunks, self.chunk_size, d_head)

        gamma_r = torch.cumsum(g_r, dim=3)
        y_r = torch.exp(gamma_r)
        e_r = b_r * k_r
        E_r_bar = y_r * e_r
        Z_r = w_r * v_r

        if gamma_r.is_cuda and (self.chunk_size % 16 == 0):
            temp, P = chunk_decay_triton(gamma_r, e_r, k_r, q_r)
        else:
            lower_mask = torch.tril(torch.ones(self.chunk_size, self.chunk_size, device=q.device, dtype=torch.bool), diagonal=0)
            temps, Ps = [], []   # Fallback for CPU / meta / non-16-multiple chunk sizes
            for i in range(num_chunks):
                t_i, p_i = checkpoint(
                    _chunk_decay_ops,
                    gamma_r[:, :, i], e_r[:, :, i], k_r[:, :, i], q_r[:, :, i], lower_mask,
                    use_reentrant=False,
                )
                temps.append(t_i)
                Ps.append(p_i)
            temp = torch.stack(temps, dim=2)
            P = torch.stack(Ps, dim=2)

        A = eye + temp
        Y = torch.linalg.solve_triangular(A, E_r_bar, upper=False, unitriangular=True)
        U = torch.linalg.solve_triangular(A, Z_r, upper=False, unitriangular=True)

        Q_bar = y_r * q_r
        gamma_end = gamma_r[:, :, :, -1:, :]
        K_tail = torch.exp(gamma_end - gamma_r) * k_r # (B, H, self.chunk_size, d_head)

        outs= []
        for i in range(num_chunks):
            D = U[:, :, i] - Y[:, :, i] @ S

            O_chunk = Q_bar[:, :, i] @ S + P[:, :, i] @ D
            outs.append(O_chunk)

            S = torch.exp(gamma_end[:, :, i].transpose(-1, -2)) * S + K_tail[:, :, i].transpose(-1, -2) @ D

        out = torch.cat(outs, dim=2)[:, :, :T_orig, :].to(orig_dtype) # downcast
        if return_state:
            return out, S
        return out


# BTD -> BTD
class GatedDeltaNet(nn.Module):
    def __init__(self, d_model:int, num_heads:int, gate_rank:int, chunk_size:int, conv_kernel:int = 4, allow_neg_eigval:bool = True):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = d_model//num_heads
        self.conv_kernel = conv_kernel
        self.allow_neg_eigval = allow_neg_eigval

        self.W_q = nn.Linear(d_model, d_model, bias=False)
        self.W_k = nn.Linear(d_model, d_model, bias=False)
        self.W_v = nn.Linear(d_model, d_model, bias=False)

        self.conv_q = nn.Conv1d(d_model, d_model, kernel_size=conv_kernel, groups=d_model, padding=conv_kernel-1)
        self.conv_k = nn.Conv1d(d_model, d_model, kernel_size=conv_kernel, groups=d_model, padding=conv_kernel-1)
        self.conv_v = nn.Conv1d(d_model, d_model, kernel_size=conv_kernel, groups=d_model, padding=conv_kernel-1)

        u = torch.empty(num_heads,).uniform_(1, 16)
        self.A_log = nn.Parameter(torch.log(u))

        dt = torch.exp(torch.empty(num_heads, self.head_dim).uniform_(math.log(0.001), math.log(0.1)))
        self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))

        self.l2norm = L2Norm(dim=-1)
        self.rmsnorm = ZeroCenteredRMSNorm(normalized_shape=self.head_dim)

        self.W_f = nn.Sequential(
            nn.Linear(d_model, gate_rank, bias=False),
            nn.Linear(gate_rank, d_model, bias=False)
        )
        self.W_b = nn.Sequential(
            nn.Linear(d_model, gate_rank, bias=False),
            nn.Linear(gate_rank, d_model, bias=False)
        )
        self.W_w = nn.Sequential(
            nn.Linear(d_model, gate_rank, bias=False),
            nn.Linear(gate_rank, d_model, bias=False)
        )

        self.delta_logic = GatedDeltaRuleChunkWise(chunk_size)

        self.W_gate = nn.Linear(d_model, d_model, bias=False)
        self.W_out = nn.Linear(d_model, d_model, bias=False)

    @staticmethod
    def _apply_cached_conv(
        conv: nn.Conv1d,
        x: torch.Tensor,
        conv_state: torch.Tensor | None,
    ) -> torch.Tensor:
        """Apply causal depthwise Conv1d using & updating the rolling conv_state buffer."""
        B, D, _T = x.shape
        if conv_state is None:
            return F.conv1d(x, conv.weight.to(x.dtype), conv.bias.to(x.dtype) if conv.bias is not None else None, padding=0, groups=D)
        state_len = conv_state.shape[-1]
        x_cat = torch.cat([conv_state[:B].to(x.dtype), x], dim=-1)
        out = F.conv1d(
            x_cat,
            conv.weight.to(x.dtype),
            conv.bias.to(x.dtype) if conv.bias is not None else None,
            padding=0,
            groups=D,
        )
        conv_state[:B].copy_(x_cat[..., -state_len:])
        return out

    def forward(self, x: torch.Tensor, delta_cache: "DeltaNetState | None" = None):
        (B, T, D) = x.shape

        q = self.W_q(x) # B, T, D
        k = self.W_k(x)
        v = self.W_v(x)

        q = torch.transpose(q, dim0=1, dim1=2) # B, D, T
        k = torch.transpose(k, dim0=1, dim1=2)
        v = torch.transpose(v, dim0=1, dim1=2)

        if delta_cache is None:
            q_conv = self.conv_q(q)[..., :T] # B, D, T
            k_conv = self.conv_k(k)[..., :T]
            v_conv = self.conv_v(v)[..., :T]
        else:
            q_conv = self._apply_cached_conv(self.conv_q, q, delta_cache.conv_q)
            k_conv = self._apply_cached_conv(self.conv_k, k, delta_cache.conv_k)
            v_conv = self._apply_cached_conv(self.conv_v, v, delta_cache.conv_v)

        q_conv = F.silu(q_conv)
        k_conv = F.silu(k_conv)
        v_conv = F.silu(v_conv)

        q_unnorm = torch.transpose(q_conv, dim0=1, dim1=2).contiguous().view(B, T, self.num_heads, self.head_dim).transpose(dim0=1, dim1=2) # B, num_head, T, head_dim
        k_unnorm = torch.transpose(k_conv, dim0=1, dim1=2).contiguous().view(B, T, self.num_heads, self.head_dim).transpose(dim0=1, dim1=2)
        v_unnorm = torch.transpose(v_conv, dim0=1, dim1=2).contiguous().view(B, T, self.num_heads, self.head_dim).transpose(dim0=1, dim1=2)

        q_norm = self.l2norm(q_unnorm)
        k_norm = self.l2norm(k_unnorm)

        alpha_temp1 = F.softplus(self.W_f(x).view(B, T, self.num_heads, self.head_dim).float() + self.dt_bias.float())
        alpha_temp2 = -torch.exp(self.A_log.view(1, 1,self.num_heads, 1).float())

        g = (alpha_temp2*alpha_temp1).float().transpose(1, 2)
        b = F.sigmoid(self.W_b(x)).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        if self.allow_neg_eigval:
            b = b * 2.0
        w = F.sigmoid(self.W_w(x)).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)

        if delta_cache is None:
            o = self.delta_logic(q_norm, k_norm, v_unnorm, g, b, w)
        else:
            o, S_next = self.delta_logic(
                q_norm,
                k_norm,
                v_unnorm,
                g,
                b,
                w,
                initial_state=delta_cache.S[:B],
                return_state=True,
            )
            delta_cache.S[:B].copy_(S_next)

        o_norm = torch.transpose(self.rmsnorm(o), dim0=1, dim1=2).reshape(B, T, D)

        gated_o = F.sigmoid(self.W_gate(x)) * o_norm
        out = self.W_out(gated_o)

        return out




        




