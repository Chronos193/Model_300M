import torch
from torch.library import triton_op, wrap_triton
import triton
import triton.language as tl


# ==============================================================================
# WHY NO 18 STRIDES?
# ==============================================================================
# In GatedDeltaRuleChunkWise, gamma_r, e_r, k_r, q_r all have shape:
#     (B, H, num_chunks, C, D)
# Every (batch, head, chunk) slice is completely independent!
#
# By calling `.contiguous().view(N, C, D)` where `N = B * H * num_chunks`
# BEFORE launching Triton:
#   1. All 4 inputs (gamma, e, k, q) share the EXACT same flat layout:
#          offset(n, token, d) = n * (C * D) + token * D + d
#   2. Both outputs (temp, P) share the EXACT same flat layout:
#          offset(n, row_i, col_j) = n * (C * C) + row_i * C + col_j
#   3. We don't pass `lower_mask` from memory at all — Triton builds causal
#      masks (`i >= j` and `i > j`) on the fly in 1 line of register math!
# ==============================================================================


@triton.jit
def _chunk_decay_fwd_kernel(
    gamma_ptr,  # (N, C, D) cumulative log-decay (monotonically non-increasing along C)
    e_ptr,      # (N, C, D) erase keys (b * k)
    k_ptr,      # (N, C, D) keys
    q_ptr,      # (N, C, D) queries
    temp_ptr,   # (N, C, C) output: strictly lower-triangular (i > j) decayed e @ k^T
    p_ptr,      # (N, C, C) output: lower-triangular (i >= j) decayed q @ k^T
    C: tl.constexpr,
    D: tl.constexpr,
    BT: tl.constexpr,             # Sub-tile size along chunk tokens (16)
    BD: tl.constexpr,             # Power-of-2 channel block for off-diagonal tl.dot
    BD_DIAG: tl.constexpr,        # Small channel slice (16) for diagonal SRAM loop
    DOT_PRECISION: tl.constexpr,  # Tensor Core precision ("tf32" or "tf32x3")
):
    # Each GPU program owns ONE 16-row horizontal strip `pid_bi` of ONE chunk `pid_n`.
    pid_bi = tl.program_id(axis=0)  # row tile index in [0, C // BT)
    pid_n = tl.program_id(axis=1)   # chunk index in [0, N)

    in_base = pid_n * (C * D)
    out_base = pid_n * (C * C)

    offs_local = tl.arange(0, BT)          # [0, 1, ..., 15]
    offs_i = pid_bi * BT + offs_local      # global row indices [bi*16 .. bi*16 + 15]
    NT: tl.constexpr = C // BT

    # --------------------------------------------------------------------------
    # 1. UPPER TILES (bj > pid_bi): Strictly future tokens (i < j) -> write 0.0
    # --------------------------------------------------------------------------
    zeros_tile = tl.zeros((BT, BT), dtype=tl.float32)
    for bj in range(pid_bi + 1, NT):
        offs_j = bj * BT + offs_local
        out_ptrs = out_base + offs_i[:, None] * C + offs_j[None, :]
        tl.store(temp_ptr + out_ptrs, zeros_tile)
        tl.store(p_ptr + out_ptrs, zeros_tile)

    # --------------------------------------------------------------------------
    # 2. OFF-DIAGONAL LOWER TILES (bj < pid_bi): Pure Tensor Core `tl.dot`!
    # --------------------------------------------------------------------------
    # Here every row `i >= pid_bi * 16` and every col `j < pid_bi * 16`.
    # So border token `m = pid_bi * 16` sits strictly between ALL j's and ALL i's:
    #     j < m <= i   ==>   gamma[i] - gamma[m] <= 0   AND   gamma[m] - gamma[j] <= 0
    # Both exponents are <= 0 (downhill), so exp() is in (0, 1] and NEVER overflows!
    if pid_bi > 0:
        offs_d = tl.arange(0, BD)
        mask_d = offs_d < D

        # Load row tile `bi` ONCE and scale by exp(gamma[i] - gamma[m]) ONCE!
        row_ptrs = in_base + offs_i[:, None] * D + offs_d[None, :]
        g_i = tl.load(gamma_ptr + row_ptrs, mask=mask_d[None, :], other=0.0)
        q_i = tl.load(q_ptr + row_ptrs, mask=mask_d[None, :], other=0.0)
        e_i = tl.load(e_ptr + row_ptrs, mask=mask_d[None, :], other=0.0)

        m_row = pid_bi * BT
        border_ptrs = in_base + m_row * D + offs_d[None, :]
        g_border = tl.load(gamma_ptr + border_ptrs, mask=mask_d[None, :], other=0.0)

        row_decay = tl.exp(g_i - g_border)  # (16, BD), guaranteed in (0, 1]
        q_scaled = q_i * row_decay
        e_scaled = e_i * row_decay

        # Sweep across all earlier column tiles bj = 0 .. pid_bi - 1
        for bj in range(0, pid_bi):
            offs_j = bj * BT + offs_local
            col_ptrs = in_base + offs_j[:, None] * D + offs_d[None, :]
            g_j = tl.load(gamma_ptr + col_ptrs, mask=mask_d[None, :], other=0.0)
            k_j = tl.load(k_ptr + col_ptrs, mask=mask_d[None, :], other=0.0)

            col_decay = tl.exp(g_border - g_j)  # (16, BD), guaranteed in (0, 1]
            k_scaled_T = tl.trans(k_j * col_decay)  # (BD, 16)

            # Tensor Core matrix multiplies: (16, BD) @ (BD, 16) -> (16, 16)
            p_tile = tl.dot(q_scaled, k_scaled_T, input_precision=DOT_PRECISION)
            t_tile = tl.dot(e_scaled, k_scaled_T, input_precision=DOT_PRECISION)

            out_ptrs = out_base + offs_i[:, None] * C + offs_j[None, :]
            tl.store(p_ptr + out_ptrs, p_tile)
            tl.store(temp_ptr + out_ptrs, t_tile)

    # --------------------------------------------------------------------------
    # 3. DIAGONAL TILE (bj == pid_bi): Direct 16x16 subtraction in SRAM registers
    # --------------------------------------------------------------------------
    # Rows and cols live in the same 16-token group, so no single border token
    # separates them and upper entries (i < j) must be causally masked out.
    # Slicing D in chunks of BD_DIAG=16 keeps the 3D (16, 16, 16) tensor tiny in registers.
    p_diag = tl.zeros((BT, BT), dtype=tl.float32)
    t_diag = tl.zeros((BT, BT), dtype=tl.float32)
    causal_p = offs_local[:, None] >= offs_local[None, :]  # i >= j (includes diagonal)
    causal_t = offs_local[:, None] > offs_local[None, :]   # i > j  (strictly lower)

    for d0 in range(0, D, BD_DIAG):
        d_sub = d0 + tl.arange(0, BD_DIAG)
        d_mask = d_sub < D
        sub_ptrs = in_base + offs_i[:, None] * D + d_sub[None, :]

        g_sub = tl.load(gamma_ptr + sub_ptrs, mask=d_mask[None, :], other=0.0)
        q_sub = tl.load(q_ptr + sub_ptrs, mask=d_mask[None, :], other=0.0)
        e_sub = tl.load(e_ptr + sub_ptrs, mask=d_mask[None, :], other=0.0)
        k_sub = tl.load(k_ptr + sub_ptrs, mask=d_mask[None, :], other=0.0)

        # Zero out i < j BEFORE exp() so positive (uphill) diffs never overflow!
        diff = tl.where(causal_p[:, :, None], g_sub[:, None, :] - g_sub[None, :, :], 0.0)
        decay = tl.exp(diff)

        qk = tl.sum(q_sub[:, None, :] * decay * k_sub[None, :, :], axis=2)
        ek = tl.sum(e_sub[:, None, :] * decay * k_sub[None, :, :], axis=2)
        p_diag += tl.where(causal_p, qk, 0.0)
        t_diag += tl.where(causal_t, ek, 0.0)

    diag_out_ptrs = out_base + offs_i[:, None] * C + offs_i[None, :]
    tl.store(p_ptr + diag_out_ptrs, p_diag)
    tl.store(temp_ptr + diag_out_ptrs, t_diag)


@triton.jit
def _chunk_decay_bwd_kernel(
    gamma_ptr,  # (N, C, D)
    e_ptr,      # (N, C, D)
    k_ptr,      # (N, C, D)
    q_ptr,      # (N, C, D)
    dtemp_ptr,  # (N, C, C) upstream gradient dL/d(temp)
    dp_ptr,     # (N, C, C) upstream gradient dL/d(P)
    dgamma_ptr, # (N, C, D) output gradient dL/d(gamma)
    de_ptr,     # (N, C, D) output gradient dL/d(e)
    dk_ptr,     # (N, C, D) output gradient dL/d(k)
    dq_ptr,     # (N, C, D) output gradient dL/d(q)
    C: tl.constexpr,
    D: tl.constexpr,
    BT: tl.constexpr,             # Token sub-tile size (16)
    BD: tl.constexpr,             # Channel sub-tile size (16 or 32)
    DOT_PRECISION: tl.constexpr,
):
    # Each program owns a (16 tokens x BD channels) slice of ONE chunk `pid_n`,
    # computing dq, de, dk, AND dgamma in one pass with ZERO atomic adds!
    pid_bt = tl.program_id(axis=0)  # token tile index in [0, C // BT)
    pid_bd = tl.program_id(axis=1)  # channel tile index in [0, cdiv(D, BD))
    pid_n = tl.program_id(axis=2)   # chunk index in [0, N)

    in_base = pid_n * (C * D)
    grad_base = pid_n * (C * C)

    offs_local = tl.arange(0, BT)
    offs_t = pid_bt * BT + offs_local
    offs_d = pid_bd * BD + tl.arange(0, BD)
    mask_d = offs_d < D
    NT: tl.constexpr = C // BT

    # Load this program's (16, BD) token-channel slice ONCE
    t_ptrs = in_base + offs_t[:, None] * D + offs_d[None, :]
    g_t = tl.load(gamma_ptr + t_ptrs, mask=mask_d[None, :], other=0.0)
    q_t = tl.load(q_ptr + t_ptrs, mask=mask_d[None, :], other=0.0)
    e_t = tl.load(e_ptr + t_ptrs, mask=mask_d[None, :], other=0.0)
    k_t = tl.load(k_ptr + t_ptrs, mask=mask_d[None, :], other=0.0)

    # --------------------------------------------------------------------------
    # 1. OFF-DIAGONAL dq & de (t is ROW index i; sum over earlier col tiles bj < bt)
    #    Relay border m_row = bt * 16 sits between j < m_row <= t.
    # --------------------------------------------------------------------------
    dq_acc = tl.zeros((BT, BD), dtype=tl.float32)
    de_acc = tl.zeros((BT, BD), dtype=tl.float32)

    if pid_bt > 0:
        m_row = pid_bt * BT
        g_border_row = tl.load(
            gamma_ptr + in_base + m_row * D + offs_d[None, :],
            mask=mask_d[None, :],
            other=0.0,
        )
        for bj in range(0, pid_bt):
            offs_j = bj * BT + offs_local
            j_ptrs = in_base + offs_j[:, None] * D + offs_d[None, :]
            g_j = tl.load(gamma_ptr + j_ptrs, mask=mask_d[None, :], other=0.0)
            k_j = tl.load(k_ptr + j_ptrs, mask=mask_d[None, :], other=0.0)

            k_scaled = k_j * tl.exp(g_border_row - g_j)  # (16, BD), exponent <= 0

            g_out_ptrs = grad_base + offs_t[:, None] * C + offs_j[None, :]
            dp_tile = tl.load(dp_ptr + g_out_ptrs)     # (16, 16)
            dt_tile = tl.load(dtemp_ptr + g_out_ptrs)  # (16, 16)

            # Tensor Core matmuls: (16, 16) @ (16, BD) -> (16, BD)
            dq_acc += tl.dot(dp_tile, k_scaled, input_precision=DOT_PRECISION)
            de_acc += tl.dot(dt_tile, k_scaled, input_precision=DOT_PRECISION)

        row_decay_t = tl.exp(g_t - g_border_row)  # (16, BD), exponent <= 0
        dq_acc = dq_acc * row_decay_t
        de_acc = de_acc * row_decay_t

    # --------------------------------------------------------------------------
    # 2. OFF-DIAGONAL dk (t is COL index j; sum over later row tiles bi > bt)
    #    Relay border m_col = bt * 16 + 15 (last token of tile bt) sits between t <= m_col < i.
    # --------------------------------------------------------------------------
    dk_acc = tl.zeros((BT, BD), dtype=tl.float32)

    if pid_bt < NT - 1:
        m_col = pid_bt * BT + (BT - 1)
        g_border_col = tl.load(
            gamma_ptr + in_base + m_col * D + offs_d[None, :],
            mask=mask_d[None, :],
            other=0.0,
        )
        for bi in range(pid_bt + 1, NT):
            offs_i = bi * BT + offs_local
            i_ptrs = in_base + offs_i[:, None] * D + offs_d[None, :]
            g_i = tl.load(gamma_ptr + i_ptrs, mask=mask_d[None, :], other=0.0)
            q_i = tl.load(q_ptr + i_ptrs, mask=mask_d[None, :], other=0.0)
            e_i = tl.load(e_ptr + i_ptrs, mask=mask_d[None, :], other=0.0)

            row_decay_i = tl.exp(g_i - g_border_col)  # (16, BD), exponent <= 0
            q_scaled_i = q_i * row_decay_i
            e_scaled_i = e_i * row_decay_i

            g_out_ptrs = grad_base + offs_i[:, None] * C + offs_t[None, :]
            dp_tile = tl.load(dp_ptr + g_out_ptrs)     # (16, 16)
            dt_tile = tl.load(dtemp_ptr + g_out_ptrs)  # (16, 16)

            # Tensor Core matmuls: (16, 16)^T @ (16, BD) -> (16, BD)
            dk_acc += tl.dot(tl.trans(dp_tile), q_scaled_i, input_precision=DOT_PRECISION)
            dk_acc += tl.dot(tl.trans(dt_tile), e_scaled_i, input_precision=DOT_PRECISION)

        col_decay_t = tl.exp(g_border_col - g_t)  # (16, BD), exponent <= 0
        dk_acc = dk_acc * col_decay_t

    # --------------------------------------------------------------------------
    # 3. DIAGONAL TILE (bi == bj == pid_bt): Direct 16x16xBD math in registers
    #    (Reuses g_t, q_t, e_t, k_t already loaded in registers — 0 extra loads!)
    # --------------------------------------------------------------------------
    causal_p = offs_local[:, None] >= offs_local[None, :]  # i >= j
    causal_t = offs_local[:, None] > offs_local[None, :]   # i > j

    diag_ptrs = grad_base + offs_t[:, None] * C + offs_t[None, :]
    # Mask upstream dP (i >= j) and dtemp (i > j) so dense upstream grads never leak!
    dp_diag = tl.where(causal_p, tl.load(dp_ptr + diag_ptrs), 0.0)
    dt_diag = tl.where(causal_t, tl.load(dtemp_ptr + diag_ptrs), 0.0)

    diff = tl.where(causal_p[:, :, None], g_t[:, None, :] - g_t[None, :, :], 0.0)
    decay = tl.exp(diff)  # (16, 16, BD)

    dp_dec = dp_diag[:, :, None] * decay
    dt_dec = dt_diag[:, :, None] * decay

    # Row grads sum over col j (axis=1); Col grads sum over row i (axis=0)
    dq = dq_acc + tl.sum(dp_dec * k_t[None, :, :], axis=1)
    de = de_acc + tl.sum(dt_dec * k_t[None, :, :], axis=1)
    dk = dk_acc + tl.sum(dp_dec * q_t[:, None, :] + dt_dec * e_t[:, None, :], axis=0)

    # --------------------------------------------------------------------------
    # 4. EXACT ALGEBRAIC IDENTITY FOR d_gamma (Zero extra matmuls!)
    #    Every row appearance of token t has +gamma[t, d] -> +(q * dq + e * de)
    #    Every col appearance of token t has -gamma[t, d] -> -(k * dk)
    #    Diagonal (i == j == t) cancels out automatically (+q*k - k*q = 0)!
    # --------------------------------------------------------------------------
    dgamma = q_t * dq + e_t * de - k_t * dk

    tl.store(dgamma_ptr + t_ptrs, dgamma, mask=mask_d[None, :])
    tl.store(de_ptr + t_ptrs, de, mask=mask_d[None, :])
    tl.store(dk_ptr + t_ptrs, dk, mask=mask_d[None, :])
    tl.store(dq_ptr + t_ptrs, dq, mask=mask_d[None, :])


# ==============================================================================
# PYTORCH CUSTOM TRITON OP REGISTRATION (torch.compile fullgraph + CUDA Graphs!)
# ==============================================================================
@triton_op("model_300m::chunk_decay_fwd", mutates_args=())
def _chunk_decay_fwd_op(
    gamma: torch.Tensor,
    e: torch.Tensor,
    k: torch.Tensor,
    q: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    N, C, D = gamma.shape
    BT = 16
    BD = max(16, triton.next_power_of_2(D))
    temp = torch.empty((N, C, C), device=gamma.device, dtype=torch.float32)
    P = torch.empty((N, C, C), device=gamma.device, dtype=torch.float32)

    grid = (C // BT, N)
    wrap_triton(_chunk_decay_fwd_kernel)[grid](
        gamma,
        e,
        k,
        q,
        temp,
        P,
        C=C,
        D=D,
        BT=BT,
        BD=BD,
        BD_DIAG=16,
        DOT_PRECISION="tf32x3",
        num_warps=4,
    )
    return temp, P


@triton_op("model_300m::chunk_decay_bwd", mutates_args=())
def _chunk_decay_bwd_op(
    gamma: torch.Tensor,
    e: torch.Tensor,
    k: torch.Tensor,
    q: torch.Tensor,
    dtemp: torch.Tensor,
    dp: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    N, C, D = gamma.shape
    BT = 16
    BD = 16 if D <= 16 else 32
    dgamma = torch.empty_like(gamma)
    de = torch.empty_like(e)
    dk = torch.empty_like(k)
    dq = torch.empty_like(q)

    grid = (C // BT, triton.cdiv(D, BD), N)
    wrap_triton(_chunk_decay_bwd_kernel)[grid](
        gamma,
        e,
        k,
        q,
        dtemp.contiguous(),
        dp.contiguous(),
        dgamma,
        de,
        dk,
        dq,
        C=C,
        D=D,
        BT=BT,
        BD=BD,
        DOT_PRECISION="tf32x3",
        num_warps=4,
    )
    return dgamma, de, dk, dq


def _setup_context(ctx, inputs, output):
    gamma, e, k, q = inputs
    ctx.save_for_backward(gamma, e, k, q)


def _backward(ctx, dtemp, dp):
    gamma, e, k, q = ctx.saved_tensors
    return _chunk_decay_bwd_op(gamma, e, k, q, dtemp, dp)


_chunk_decay_fwd_op.register_autograd(_backward, setup_context=_setup_context)


def chunk_decay_triton(
    gamma_r: torch.Tensor,
    e_r: torch.Tensor,
    k_r: torch.Tensor,
    q_r: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused Tensor-Core intra-chunk decay ops across ALL chunks simultaneously.

    Args:
        gamma_r, e_r, k_r, q_r: float32 tensors of shape (B, H, num_chunks, C, D)
            where C is a multiple of 16.
    Returns:
        temp, P: float32 tensors of shape (B, H, num_chunks, C, C).
    """
    B, H, num_chunks, C, D = gamma_r.shape
    N = B * H * num_chunks
    temp, P = _chunk_decay_fwd_op(
        gamma_r.contiguous().view(N, C, D),
        e_r.contiguous().view(N, C, D),
        k_r.contiguous().view(N, C, D),
        q_r.contiguous().view(N, C, D),
    )
    return temp.view(B, H, num_chunks, C, C), P.view(B, H, num_chunks, C, C)
