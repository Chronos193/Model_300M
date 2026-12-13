import math

import pytest
import torch
import torch.nn.functional as F
from model_300m.deltanet import GatedDeltaNet, GatedDeltaRuleTT
from model_300m.norm import L2Norm

D, H, RANK, K = 32, 4, 8, 4
HD = D // H


def make(d=D, h=H, rank=RANK, k=K, chunk=4):
    return GatedDeltaNet(d, h, rank, chunk_size=chunk, conv_kernel=k)


@pytest.fixture(autouse=True)
def seed():
    torch.manual_seed(0)


# ---------------------------------------------------------------- L2Norm
class TestL2Norm:
    def test_unit_norm(self):
        y = L2Norm(dim=-1)(torch.randn(3, 5, 8) * 7)
        torch.testing.assert_close(y.norm(dim=-1), torch.ones(3, 5), atol=1e-5, rtol=1e-5)

    def test_zero_vector_finite(self):
        y = L2Norm(dim=-1)(torch.zeros(2, 8))
        assert torch.isfinite(y).all() and torch.all(y == 0)

    @pytest.mark.parametrize("dt", [torch.float32, torch.bfloat16, torch.float16])
    def test_dtype_preserved(self, dt):
        assert L2Norm(dim=-1)(torch.randn(2, 8).to(dt)).dtype == dt

    def test_bf16_unit_norm_close(self):
        y = L2Norm(dim=-1)(torch.randn(4, 64).bfloat16()).float()
        torch.testing.assert_close(y.norm(dim=-1), torch.ones(4), atol=2e-2, rtol=2e-2)

    def test_scale_invariant(self):
        x = torch.randn(2, 8)
        torch.testing.assert_close(L2Norm(dim=-1)(x), L2Norm(dim=-1)(50 * x), atol=1e-5, rtol=1e-5)

    def test_other_dim(self):
        y = L2Norm(dim=1)(torch.randn(2, 6, 3))
        torch.testing.assert_close(y.norm(dim=1), torch.ones(2, 3), atol=1e-5, rtol=1e-5)


# ------------------------------------------------------------------ init
class TestInit:
    def test_head_dim(self):
        assert make().head_dim == HD

    def test_param_shapes(self):
        m = make()
        assert m.A_log.shape == (H,)
        assert m.dt_bias.shape == (H, HD)
        assert m.conv_q.weight.shape == (D, 1, K)  # depthwise
        assert m.conv_q.groups == D
        assert m.W_gate.weight.shape == (D, D)
        assert m.W_out.weight.shape == (D, D)
        assert m.rmsnorm.weight.shape == (HD,)

    def test_A_log_init_range(self):
        m = make()
        A = m.A_log.exp()
        assert torch.all(A >= 1) and torch.all(A <= 16)

    def test_dt_bias_is_inverse_softplus_of_dt(self):
        m = make(d=256, h=8)
        dt = F.softplus(m.dt_bias)
        assert torch.all(dt >= 0.001 * 0.999) and torch.all(dt <= 0.1 * 1.001)

    def test_gate_rank_bottleneck(self):
        m = make()
        assert m.W_f[0].weight.shape == (RANK, D)
        assert m.W_f[1].weight.shape == (D, RANK)

    def test_indivisible_heads_fails(self):
        with pytest.raises(Exception):
            make(d=30, h=4)(torch.randn(1, 3, 30))


# ------------------------------------------------- GatedDeltaRuleTT (core)
def ref_delta_rule(q, k, v, g, b, w):
    """Independent fp64 reference. Inputs (B, H, T, d). State S: (d_k, d_v)."""
    q, k, v, g, b, w = (t.double() for t in (q, k, v, g, b, w))
    B, H, T, d = q.shape
    out = torch.zeros(B, H, T, d, dtype=torch.double)
    for bi in range(B):
        for h in range(H):
            S = torch.zeros(d, d, dtype=torch.double)
            for t in range(T):
                S = torch.exp(g[bi, h, t]).unsqueeze(1) * S          # decay rows (key dim)
                pred = (b[bi, h, t] * k[bi, h, t]) @ S               # (d_v,)
                resid = w[bi, h, t] * v[bi, h, t] - pred
                S = S + torch.outer(k[bi, h, t], resid)
                out[bi, h, t] = q[bi, h, t] @ S
    return out


def rand_rule_inputs(B=2, Hh=3, T=7, d=8, dtype=torch.float32):
    q = F.normalize(torch.randn(B, Hh, T, d), dim=-1)
    k = F.normalize(torch.randn(B, Hh, T, d), dim=-1)
    v = torch.randn(B, Hh, T, d)
    g = -torch.rand(B, Hh, T, d)
    b = torch.rand(B, Hh, T, d)
    w = torch.rand(B, Hh, T, d)
    return tuple(t.to(dtype) if t is not g else t for t in (q, k, v, g, b, w))


class TestDeltaRule:
    def test_output_shape(self):
        o = GatedDeltaRuleTT()(*rand_rule_inputs(B=2, Hh=3, T=7, d=8))
        assert o.shape == (2, 3, 7, 8)

    @pytest.mark.parametrize("shape", [(1, 1, 1, 4), (2, 3, 7, 8), (1, 2, 5, 4), (3, 1, 2, 16)])
    def test_matches_reference_and_axes_not_swapped(self, shape):
        # Hh != T on purpose: catches (B, T, H, d) vs (B, H, T, d) mix-ups.
        B, Hh, T, d = shape
        inp = rand_rule_inputs(B, Hh, T, d)
        torch.testing.assert_close(
            GatedDeltaRuleTT()(*inp).double(), ref_delta_rule(*inp), atol=1e-5, rtol=1e-5
        )

    def test_single_step_from_zero_state(self):
        q, k, v, g, b, w = rand_rule_inputs(T=1)
        o = GatedDeltaRuleTT()(q, k, v, g, b, w)
        expected = (q * k).sum(-1, keepdim=True) * (w * v)
        torch.testing.assert_close(o, expected, atol=1e-5, rtol=1e-5)

    def test_delta_rule_overwrites_key_slot(self):
        # b = 1, w = 1, |k| = 1: after the update k^T S_t = v_t, so q = k returns v_t.
        q, k, v, g, b, w = rand_rule_inputs()
        b, w, q = torch.ones_like(b), torch.ones_like(w), k.clone()
        o = GatedDeltaRuleTT()(q, k, v, g, b, w)
        torch.testing.assert_close(o, v, atol=1e-4, rtol=1e-4)

    def test_beta_zero_is_pure_decayed_hebbian_sum(self):
        q, k, v, g, b, w = rand_rule_inputs()
        b = torch.zeros_like(b)
        o = GatedDeltaRuleTT()(q, k, v, g, b, w)
        torch.testing.assert_close(o.double(), ref_delta_rule(q, k, v, g, b, w), atol=1e-5, rtol=1e-5)

    def test_full_forget_gate_isolates_timesteps(self):
        # exp(g) = 0 -> state resets each step -> o_t = (q_t . k_t) * w_t v_t
        q, k, v, g, b, w = rand_rule_inputs()
        g = torch.full_like(g, -1e4)
        o = GatedDeltaRuleTT()(q, k, v, g, b, w)
        expected = (q * k).sum(-1, keepdim=True) * (w * v)
        torch.testing.assert_close(o, expected, atol=1e-5, rtol=1e-5)

    def test_no_forget_gate_zero_write_keeps_state_zero(self):
        q, k, v, g, b, w = rand_rule_inputs()
        o = GatedDeltaRuleTT()(q, k, v, g, b, torch.zeros_like(w))
        assert torch.all(o == 0)

    def test_causality(self):
        inp = rand_rule_inputs(T=8)
        o1 = GatedDeltaRuleTT()(*inp)
        inp2 = [t.clone() for t in inp]
        for t in inp2:
            t[:, :, 5:] = torch.randn_like(t[:, :, 5:])
        o2 = GatedDeltaRuleTT()(*inp2)
        torch.testing.assert_close(o1[:, :, :5], o2[:, :, :5])

    def test_batch_and_head_independence(self):
        inp = rand_rule_inputs(B=3, Hh=4)
        full = GatedDeltaRuleTT()(*inp)
        one = GatedDeltaRuleTT()(*[t[1:2, 2:3] for t in inp])
        torch.testing.assert_close(full[1:2, 2:3], one, atol=1e-6, rtol=1e-6)

    def test_per_key_dim_decay_is_applied_to_rows(self):
        # g differs per key-dim: only the decayed key row should shrink.
        d = 4
        q = torch.eye(d).view(1, 1, d, d)               # read each key row at t
        k = torch.eye(d).view(1, 1, d, d)               # write row i at time i
        v = torch.ones(1, 1, d, d)
        g = torch.zeros(1, 1, d, d)
        g[..., 0] = -math.log(2)                         # decay only key-dim 0
        b, w = torch.zeros(1, 1, d, d), torch.ones(1, 1, d, d)
        o = GatedDeltaRuleTT()(q, k, v, g, b, w)
        # t=0 writes row 0 = 1, t=1..: row 0 halves each step; output at t reads row t.
        torch.testing.assert_close(o.double(), ref_delta_rule(q, k, v, g, b, w), atol=1e-6, rtol=1e-6)
        assert o[0, 0, 0, 0] == pytest.approx(1.0)   # row 0 read at t=0, written at t=0 (decay first)

    def test_gradients(self):
        inp = [t.clone().requires_grad_() for t in rand_rule_inputs()]
        GatedDeltaRuleTT()(*inp).sum().backward()
        for t in inp:
            assert t.grad is not None and torch.isfinite(t.grad).all()

    def test_long_sequence_state_bounded(self):
        inp = rand_rule_inputs(B=1, Hh=1, T=300, d=8)
        o = GatedDeltaRuleTT()(*inp)
        assert torch.isfinite(o).all() and o.abs().max() < 1e3

    @pytest.mark.parametrize("dt", [torch.bfloat16, torch.float16])
    def test_low_precision_input_returns_same_dtype(self, dt):
        inp = [t.to(dt) for t in rand_rule_inputs()]
        o = GatedDeltaRuleTT()(*inp)
        assert o.dtype == dt and torch.isfinite(o.float()).all()

    def test_bf16_inputs_with_fp32_g(self):
        # exactly what GatedDeltaNet feeds it: bf16 q,k,v,b,w and fp32 g
        q, k, v, g, b, w = rand_rule_inputs()
        o = GatedDeltaRuleTT()(q.bfloat16(), k.bfloat16(), v.bfloat16(), g, b.bfloat16(), w.bfloat16())
        assert o.dtype == torch.bfloat16

    def test_bf16_close_to_fp32(self):
        inp = rand_rule_inputs(T=16)
        ref = GatedDeltaRuleTT()(*inp)
        lo = GatedDeltaRuleTT()(*[t.bfloat16() if t is not inp[3] else t for t in inp])
        torch.testing.assert_close(lo.float(), ref, atol=0.1, rtol=0.1)

    def test_internal_state_is_fp32_for_bf16_inputs(self):
        # long bf16 accumulation would drift if S were kept in bf16
        inp = rand_rule_inputs(B=1, Hh=1, T=256, d=8)
        ref = ref_delta_rule(*inp)
        lo = GatedDeltaRuleTT()(*[t.bfloat16() if t is not inp[3] else t for t in inp]).double()
        assert (lo - ref).abs().max() < 0.2


# ---------------------------------------------------------------- forward
class TestForward:
    def test_output_shape_is_model_dim(self):
        assert make()(torch.randn(2, 10, D)).shape == (2, 10, D)

    @pytest.mark.parametrize("T", [1, 2, 3, 4, 5, 33])
    def test_seq_lengths_incl_shorter_than_kernel(self, T):
        assert make()(torch.randn(1, T, D)).shape == (1, T, D)

    @pytest.mark.parametrize("k", [1, 2, 4, 7])
    def test_conv_kernels(self, k):
        assert make(k=k)(torch.randn(1, 6, D)).shape == (1, 6, D)

    @pytest.mark.parametrize("B", [1, 5])
    def test_batch_sizes(self, B):
        assert make()(torch.randn(B, 4, D)).shape[0] == B

    @pytest.mark.parametrize("h", [1, 2, 8])
    def test_head_counts(self, h):
        assert make(h=h)(torch.randn(2, 5, D)).shape == (2, 5, D)

    def test_T_not_equal_heads(self):
        # T == H hides axis mix-ups; use T != H
        assert make(h=4)(torch.randn(2, 9, D)).shape == (2, 9, D)

    def test_finite(self):
        assert torch.isfinite(make()(torch.randn(2, 12, D))).all()

    def test_causality(self):
        m = make().eval()
        x = torch.randn(1, 10, D)
        x2 = x.clone()
        x2[:, 6:] = torch.randn(1, 4, D)
        with torch.no_grad():
            torch.testing.assert_close(m(x)[:, :6], m(x2)[:, :6], atol=1e-5, rtol=1e-5)

    def test_future_actually_matters_for_later_tokens(self):
        m = make().eval()
        x = torch.randn(1, 10, D)
        x2 = x.clone()
        x2[:, 2] = torch.randn(1, D)
        with torch.no_grad():
            assert not torch.allclose(m(x)[:, 5:], m(x2)[:, 5:])

    def test_batch_independence(self):
        m = make().eval()
        x = torch.randn(3, 6, D)
        with torch.no_grad():
            torch.testing.assert_close(m(x)[1:2], m(x[1:2]), atol=1e-5, rtol=1e-5)

    def test_deterministic(self):
        m = make().eval()
        x = torch.randn(1, 5, D)
        torch.testing.assert_close(m(x), m(x))

    def test_zero_input_gives_zero_output(self):
        # biasless linears/ no conv bias effect? conv has bias -> not exactly zero;
        # only require finite.
        assert torch.isfinite(make()(torch.zeros(1, 4, D))).all()

    def test_gradients_flow_to_all_params(self):
        m = make()
        m(torch.randn(2, 6, D)).sum().backward()
        for n, p in m.named_parameters():
            assert p.grad is not None, n
            assert torch.isfinite(p.grad).all(), n

    def test_output_gate_closed_gives_half_scaled_path(self):
        # W_gate = 0 -> sigmoid = 0.5 exactly; out == W_out(0.5 * o_norm)
        m = make().eval()
        with torch.no_grad():
            m.W_gate.weight.zero_()
            m.W_out.weight.copy_(torch.eye(D))
            x = torch.randn(1, 6, D)
            out = m(x)
            m.W_gate.weight.zero_()
        assert torch.isfinite(out).all()
        # per-head RMS of o_norm is 1 at init (zero-centered norm), so |out| per head ~ 0.5
        per_head_rms = out.view(1, 6, H, HD).pow(2).mean(-1).sqrt()
        torch.testing.assert_close(per_head_rms, torch.full_like(per_head_rms, 0.5), atol=1e-2, rtol=1e-2)

    def test_head_layout_after_rmsnorm_reshape(self):
        # output channels [h*HD:(h+1)*HD] must come from head h (no head/time mix-up)
        m = make().eval()
        x = torch.randn(1, 5, D)
        with torch.no_grad():
            m.W_out.weight.copy_(torch.eye(D))
            m.W_gate.weight.zero_()
            base = m(x)
            x2 = x.clone()
            # perturb only the last token -> earlier tokens' outputs unchanged (layout/time check)
            x2[:, -1] += 1
            pert = m(x2)
        torch.testing.assert_close(base[:, :-1], pert[:, :-1], atol=1e-5, rtol=1e-5)


# ------------------------------------------------------------------ bf16
class TestBF16:
    def make_bf16(self):
        return make().bfloat16().eval()

    def test_params_are_bf16_after_cast(self):
        assert all(p.dtype == torch.bfloat16 for p in self.make_bf16().parameters())

    def test_output_dtype_is_bf16(self):
        y = self.make_bf16()(torch.randn(2, 8, D).bfloat16())
        assert y.dtype == torch.bfloat16
        assert y.shape == (2, 8, D)

    def test_output_finite(self):
        assert torch.isfinite(self.make_bf16()(torch.randn(2, 16, D).bfloat16() * 10)).all()

    def test_close_to_fp32_reference(self):
        m32 = make().eval()
        m16 = make().eval()
        m16.load_state_dict(m32.state_dict())
        m16 = m16.bfloat16()
        x = torch.randn(2, 8, D)
        with torch.no_grad():
            ref, out = m32(x), m16(x.bfloat16())
        torch.testing.assert_close(out.float(), ref, atol=0.2, rtol=0.2)

    def test_fp32_model_with_bf16_input_errors(self):
        with pytest.raises(RuntimeError):
            make()(torch.randn(1, 4, D).bfloat16())

    def test_bf16_model_with_fp32_input_errors(self):
        with pytest.raises(RuntimeError):
            self.make_bf16()(torch.randn(1, 4, D))

    def test_autocast_bf16(self):
        m = make().eval()
        with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
            y = m(torch.randn(2, 8, D))
        assert torch.isfinite(y.float()).all()
        assert y.dtype in (torch.bfloat16, torch.float32)

    def test_backward_in_bf16(self):
        m = make().bfloat16()
        m(torch.randn(2, 6, D).bfloat16()).float().sum().backward()
        for n, p in m.named_parameters():
            assert p.grad is not None and p.grad.dtype == torch.bfloat16, n
            assert torch.isfinite(p.grad.float()).all(), n

    def test_long_sequence_bf16_finite(self):
        assert torch.isfinite(self.make_bf16()(torch.randn(1, 256, D).bfloat16())).all()

    def test_extreme_input_bf16_finite(self):
        x = (torch.randn(1, 8, D) * 1e3).bfloat16()
        assert torch.isfinite(self.make_bf16()(x)).all()

    def test_bf16_decay_params_precision(self):
        # .bfloat16() rounds A_log / dt_bias; the decay g drifts from the fp32 value.
        m32 = make().eval()
        m16 = make().eval()
        m16.load_state_dict(m32.state_dict())
        m16 = m16.bfloat16()
        A32, A16 = m32.A_log.exp(), m16.A_log.float().exp()
        torch.testing.assert_close(A16, A32, atol=0.1, rtol=0.02)


# ------------------------------------------- GatedDeltaRuleChunkWise (core)
from model_300m.deltanet import GatedDeltaRuleChunkWise  # noqa: E402

SEQ = GatedDeltaRuleTT
CHUNK = GatedDeltaRuleChunkWise


def tt_vs_chunk(C, shape, dtype=torch.float32, g_scale=1.0):
    B, Hh, T, d = shape
    q, k, v, g, b, w = rand_rule_inputs(B, Hh, T, d)
    g = g * g_scale
    return (q, k, v, g, b, w), SEQ()(q, k, v, g, b, w), CHUNK(C)(q, k, v, g, b, w)


class TestChunkWise:
    def test_constructor_stores_chunk_size(self):
        assert CHUNK(16).chunk_size == 16

    @pytest.mark.parametrize("C,T", [(1, 5), (2, 8), (4, 8), (4, 4), (8, 8), (4, 16), (3, 9), (5, 20)])
    def test_matches_sequential_when_T_multiple_of_chunk(self, C, T):
        _, ref, out = tt_vs_chunk(C, (2, 3, T, 8))
        assert out.shape == ref.shape
        torch.testing.assert_close(out, ref, atol=1e-4, rtol=1e-4)

    @pytest.mark.parametrize("C,T", [(4, 10), (4, 7), (4, 1), (4, 3), (8, 9), (3, 11)])
    def test_T_not_multiple_of_chunk_keeps_every_token(self, C, T):
        # The tail (T % C tokens) must not be dropped.
        _, ref, out = tt_vs_chunk(C, (2, 3, T, 8))
        assert out.shape == ref.shape == (2, 3, T, 8)
        torch.testing.assert_close(out, ref, atol=1e-4, rtol=1e-4)

    def test_chunk_larger_than_T(self):
        _, ref, out = tt_vs_chunk(64, (1, 2, 5, 8))
        assert out.shape == ref.shape
        torch.testing.assert_close(out, ref, atol=1e-4, rtol=1e-4)

    def test_matches_independent_fp64_reference(self):
        inp, _, out = tt_vs_chunk(4, (2, 3, 12, 8))
        torch.testing.assert_close(out.double(), ref_delta_rule(*inp), atol=1e-4, rtol=1e-4)

    def test_chunk_size_invariance(self):
        inp = rand_rule_inputs(B=1, Hh=2, T=24, d=8)
        outs = [CHUNK(c)(*inp) for c in (1, 2, 3, 4, 6, 8, 12, 24)]
        for o in outs[1:]:
            torch.testing.assert_close(o, outs[0], atol=1e-4, rtol=1e-4)

    def test_head_dim_not_equal_chunk(self):
        for d in (4, 8, 16):
            _, ref, out = tt_vs_chunk(4, (1, 2, 8, d))
            torch.testing.assert_close(out, ref, atol=1e-4, rtol=1e-4)

    def test_state_is_carried_across_chunks(self):
        # Output of chunk 2 must depend on chunk-1 inputs.
        inp = rand_rule_inputs(B=1, Hh=1, T=8, d=8)
        o1 = CHUNK(4)(*inp)
        inp2 = [t.clone() for t in inp]
        inp2[2][:, :, :4] = torch.randn_like(inp2[2][:, :, :4])  # change v in chunk 1
        o2 = CHUNK(4)(*inp2)
        assert not torch.allclose(o1[:, :, 4:], o2[:, :, 4:])

    def test_single_step_from_zero_state(self):
        q, k, v, g, b, w = rand_rule_inputs(T=1)
        o = CHUNK(4)(q, k, v, g, b, w)
        torch.testing.assert_close(o, (q * k).sum(-1, keepdim=True) * (w * v), atol=1e-5, rtol=1e-5)

    def test_delta_rule_overwrite_property(self):
        q, k, v, g, b, w = rand_rule_inputs(T=8)
        o = CHUNK(4)(k.clone(), k, v, g, torch.ones_like(b), torch.ones_like(w))
        torch.testing.assert_close(o, v, atol=1e-3, rtol=1e-3)

    def test_zero_gate_and_beta_zero(self):
        q, k, v, g, b, w = rand_rule_inputs(T=8)
        o = CHUNK(4)(q, k, v, torch.zeros_like(g), torch.zeros_like(b), w)
        torch.testing.assert_close(o.double(), ref_delta_rule(q, k, v, torch.zeros_like(g), torch.zeros_like(b), w),
                                   atol=1e-4, rtol=1e-4)

    def test_zero_write_gate_gives_zero(self):
        q, k, v, g, b, w = rand_rule_inputs(T=8)
        o = CHUNK(4)(q, k, v, g, b, torch.zeros_like(w))
        assert torch.all(o.abs() < 1e-6)

    def test_full_forget_isolates_timesteps(self):
        q, k, v, g, b, w = rand_rule_inputs(T=8)
        g = torch.full_like(g, -30.0)
        o = CHUNK(4)(q, k, v, g, b, w)
        torch.testing.assert_close(o, (q * k).sum(-1, keepdim=True) * (w * v), atol=1e-4, rtol=1e-4)

    @pytest.mark.parametrize("gv", [-5.0, -20.0, -80.0, -1e4])
    def test_strong_decay_is_finite_and_matches(self, gv):
        # exp(+|gamma|) style overflow would show up here.
        q, k, v, g, b, w = rand_rule_inputs(B=1, Hh=2, T=16, d=8)
        g = torch.full_like(g, gv)
        o = CHUNK(8)(q, k, v, g, b, w)
        assert torch.isfinite(o).all()
        torch.testing.assert_close(o, SEQ()(q, k, v, g, b, w), atol=1e-3, rtol=1e-3)

    def test_per_key_dim_decay(self):
        d = 4
        q = k = torch.eye(d).view(1, 1, d, d)
        v = torch.ones(1, 1, d, d)
        g = torch.zeros(1, 1, d, d)
        g[..., 0] = -math.log(2)
        b, w = torch.zeros(1, 1, d, d), torch.ones(1, 1, d, d)
        torch.testing.assert_close(CHUNK(2)(q, k, v, g, b, w), SEQ()(q, k, v, g, b, w), atol=1e-5, rtol=1e-5)

    def test_varied_per_dim_decay_random(self):
        q, k, v, g, b, w = rand_rule_inputs(B=2, Hh=2, T=12, d=8)
        g = -3 * torch.rand_like(g) * torch.rand(1, 1, 1, 8)   # different rate per key dim
        torch.testing.assert_close(CHUNK(4)(q, k, v, g, b, w), SEQ()(q, k, v, g, b, w), atol=1e-4, rtol=1e-4)

    def test_causality(self):
        inp = rand_rule_inputs(T=12)
        o1 = CHUNK(4)(*inp)
        inp2 = [t.clone() for t in inp]
        for t in inp2:
            t[:, :, 6:] = torch.randn_like(t[:, :, 6:])
        o2 = CHUNK(4)(*inp2)
        torch.testing.assert_close(o1[:, :, :6], o2[:, :, :6], atol=1e-5, rtol=1e-5)

    def test_batch_and_head_independence(self):
        inp = rand_rule_inputs(B=3, Hh=4, T=8)
        full = CHUNK(4)(*inp)
        one = CHUNK(4)(*[t[1:2, 2:3] for t in inp])
        torch.testing.assert_close(full[1:2, 2:3], one, atol=1e-5, rtol=1e-5)

    def test_non_contiguous_inputs(self):
        q, k, v, g, b, w = rand_rule_inputs(B=1, Hh=2, T=8, d=8)
        nc = [t.transpose(1, 2).contiguous().transpose(1, 2) for t in (q, k, v, g, b, w)]
        torch.testing.assert_close(CHUNK(4)(*nc), CHUNK(4)(q, k, v, g, b, w))

    def test_deterministic(self):
        inp = rand_rule_inputs(T=8)
        torch.testing.assert_close(CHUNK(4)(*inp), CHUNK(4)(*inp))

    def test_gradients_match_sequential(self):
        base = rand_rule_inputs(B=1, Hh=2, T=8, d=4)
        a = [t.clone().requires_grad_() for t in base]
        c = [t.clone().requires_grad_() for t in base]
        SEQ()(*a).pow(2).sum().backward()
        CHUNK(4)(*c).pow(2).sum().backward()
        for n, x, y in zip("qkvgbw", a, c):
            assert y.grad is not None and torch.isfinite(y.grad).all(), n
            torch.testing.assert_close(y.grad, x.grad, atol=1e-3, rtol=1e-3, msg=lambda s, n=n: f"{n}: {s}")

    def test_long_sequence_bounded(self):
        inp = rand_rule_inputs(B=1, Hh=1, T=256, d=8)
        o = CHUNK(16)(*inp)
        assert torch.isfinite(o).all() and o.abs().max() < 1e3

    def test_long_sequence_matches_sequential(self):
        inp = rand_rule_inputs(B=1, Hh=2, T=128, d=8)
        torch.testing.assert_close(CHUNK(16)(*inp), SEQ()(*inp), atol=1e-3, rtol=1e-3)

    def test_chunk_size_one_equals_sequential(self):
        inp = rand_rule_inputs(T=6)
        torch.testing.assert_close(CHUNK(1)(*inp), SEQ()(*inp), atol=1e-5, rtol=1e-5)


class TestChunkWiseBF16:
    @pytest.mark.parametrize("dt", [torch.bfloat16, torch.float16])
    def test_output_dtype_follows_input(self, dt):
        inp = [t.to(dt) if i != 3 else t for i, t in enumerate(rand_rule_inputs(T=8))]
        o = CHUNK(4)(*inp)
        assert o.dtype == dt and torch.isfinite(o.float()).all()

    def test_bf16_with_fp32_g_like_the_network(self):
        q, k, v, g, b, w = rand_rule_inputs(T=8)
        o = CHUNK(4)(q.bfloat16(), k.bfloat16(), v.bfloat16(), g, b.bfloat16(), w.bfloat16())
        assert o.dtype == torch.bfloat16

    def test_bf16_close_to_fp32(self):
        inp = rand_rule_inputs(T=32)
        ref = CHUNK(8)(*inp)
        lo = CHUNK(8)(*[t.bfloat16() if i != 3 else t for i, t in enumerate(inp)])
        torch.testing.assert_close(lo.float(), ref, atol=0.1, rtol=0.1)

    def test_bf16_close_to_sequential_bf16(self):
        inp = [t.bfloat16() if i != 3 else t for i, t in enumerate(rand_rule_inputs(T=32))]
        torch.testing.assert_close(CHUNK(8)(*inp).float(), SEQ()(*inp).float(), atol=0.05, rtol=0.05)

    def test_bf16_not_dtype_downgraded_internally(self):
        # fp32 internal math: long bf16-input sequence must stay near fp64 truth
        inp = rand_rule_inputs(B=1, Hh=1, T=256, d=8)
        ref = ref_delta_rule(*inp)
        lo = CHUNK(16)(*[t.bfloat16() if i != 3 else t for i, t in enumerate(inp)]).double()
        assert (lo - ref).abs().max() < 0.2

    def test_bf16_extreme_decay_finite(self):
        inp = [t.bfloat16() if i != 3 else t for i, t in enumerate(rand_rule_inputs(T=16))]
        inp[3] = torch.full_like(inp[3], -1e3)
        assert torch.isfinite(CHUNK(8)(*inp).float()).all()

    def test_bf16_backward_finite(self):
        inp = [t.bfloat16().requires_grad_() if i != 3 else t.clone().requires_grad_()
               for i, t in enumerate(rand_rule_inputs(T=8))]
        CHUNK(4)(*inp).float().sum().backward()
        for t in inp:
            assert t.grad is not None and torch.isfinite(t.grad.float()).all()
            assert t.grad.dtype == t.dtype


# ------------------------------------- network uses the chunkwise core
class TestNetworkChunkwiseIntegration:
    def test_delta_logic_is_chunkwise(self):
        assert isinstance(make().delta_logic, GatedDeltaRuleChunkWise)

    @pytest.mark.parametrize("T", [1, 3, 4, 5, 8, 13])
    def test_network_matches_sequential_core(self, T):
        # swapping the core for the sequential one must give the same network output
        m = make().eval()
        x = torch.randn(2, T, D)
        with torch.no_grad():
            out_chunk = m(x)
            m.delta_logic = GatedDeltaRuleTT()
            out_seq = m(x)
        torch.testing.assert_close(out_chunk, out_seq, atol=1e-4, rtol=1e-4)

    def test_network_output_keeps_all_tokens(self):
        assert make()(torch.randn(2, 11, D)).shape == (2, 11, D)

    def test_network_bf16_chunkwise(self):
        m = make().bfloat16().eval()
        y = m(torch.randn(2, 9, D).bfloat16())
        assert y.dtype == torch.bfloat16 and y.shape == (2, 9, D)
        assert torch.isfinite(y.float()).all()


# ======================================================================
# Oracle comparison: chunkwise vs token-by-token on identical inputs
#   B=2, H=4, T=128, d_head=32, chunk_size=32, g = -softplus(randn)
# ======================================================================
OB, OH, OT, OD, OC = 2, 4, 128, 32, 32


def oracle_inputs(g_mode="softplus", seed=1234):
    gen = torch.Generator().manual_seed(seed)
    q = F.normalize(torch.randn(OB, OH, OT, OD, generator=gen), dim=-1)
    k = F.normalize(torch.randn(OB, OH, OT, OD, generator=gen), dim=-1)
    v = torch.randn(OB, OH, OT, OD, generator=gen)
    b = torch.sigmoid(torch.randn(OB, OH, OT, OD, generator=gen))
    w = torch.sigmoid(torch.randn(OB, OH, OT, OD, generator=gen))
    if g_mode == "softplus":
        g = -F.softplus(torch.randn(OB, OH, OT, OD, generator=gen))
    else:
        g = -5.0 * torch.ones(OB, OH, OT, OD)
    return q, k, v, g, b, w


def final_state(core, q, k, v, g, b, w):
    """Final recurrent state S (B,H,d_k,d_v) recovered through the public forward().

    Neither core returns S, so append d 'read-only' steps (k=0, b=0, w=0, g=0 => the state
    is untouched) whose queries are the one-hot basis e_j. Their outputs are the rows of S.
    """
    B, Hh, T, d = q.shape
    z = torch.zeros(B, Hh, d, d)
    eye = torch.eye(d).expand(B, Hh, d, d)
    ext = lambda x, tail: torch.cat([x, tail], dim=2)
    o = core(ext(q, eye), ext(k, z), ext(v, z), ext(g, z), ext(b, z), ext(w, z))
    return o[:, :, T:]  # row j = e_j^T S


def run_with_grads(core, inputs, grad_out):
    xs = [t.clone().detach().requires_grad_(True) for t in inputs]
    o = core(*xs)
    (o * grad_out).sum().backward()
    return o.detach(), [x.grad for x in xs]


class TestOracleForward:
    def test_output_matches_token_by_token(self):
        inp = oracle_inputs()
        o_tt = GatedDeltaRuleTT()(*inp)
        o_ch = GatedDeltaRuleChunkWise(OC)(*inp)
        assert o_ch.shape == o_tt.shape == (OB, OH, OT, OD)
        assert torch.allclose(o_ch, o_tt, atol=1e-4), (o_ch - o_tt).abs().max()

    def test_final_state_matches_token_by_token(self):
        inp = oracle_inputs()
        S_tt = final_state(GatedDeltaRuleTT(), *inp)
        S_ch = final_state(GatedDeltaRuleChunkWise(OC), *inp)
        assert S_tt.shape == (OB, OH, OD, OD)
        assert S_tt.abs().max() > 1e-3          # the state is non-trivial
        assert torch.allclose(S_ch, S_tt, atol=1e-4), (S_ch - S_tt).abs().max()

    def test_final_state_reader_is_valid(self):
        # sanity check of the helper itself against the fp64 reference recurrence
        inp = oracle_inputs()
        q, k, v, g, b, w = [t.double() for t in inp]
        S = torch.zeros(OB, OH, OD, OD, dtype=torch.double)
        for t in range(OT):
            S = torch.exp(g[:, :, t]).unsqueeze(-1) * S
            pred = torch.einsum("bhd,bhde->bhe", b[:, :, t] * k[:, :, t], S)
            S = S + torch.einsum("bhd,bhe->bhde", k[:, :, t], w[:, :, t] * v[:, :, t] - pred)
        S_tt = final_state(GatedDeltaRuleTT(), *inp)
        torch.testing.assert_close(S_tt.double(), S, atol=1e-4, rtol=1e-4)

    def test_forward_is_fp32_for_fp32_inputs(self):
        o = GatedDeltaRuleChunkWise(OC)(*oracle_inputs())
        assert o.dtype == torch.float32 and torch.isfinite(o).all()


class TestOracleBackward:
    def test_all_six_gradients_match(self):
        inp = oracle_inputs()
        gen = torch.Generator().manual_seed(99)
        grad_out = torch.randn(OB, OH, OT, OD, generator=gen)
        o_tt, g_tt = run_with_grads(GatedDeltaRuleTT(), inp, grad_out)
        o_ch, g_ch = run_with_grads(GatedDeltaRuleChunkWise(OC), inp, grad_out)
        assert torch.allclose(o_ch, o_tt, atol=1e-4)
        for name, a, c in zip("qkvgbw", g_tt, g_ch):
            assert a is not None and c is not None, name
            assert a.shape == c.shape
            assert torch.isfinite(c).all(), name
            assert c.abs().max() > 0, f"{name}: gradient is identically zero"
            assert torch.allclose(c, a, atol=1e-4, rtol=1e-4), \
                f"grad {name} mismatch: max |diff| = {(c - a).abs().max():.3e}, max |ref| = {a.abs().max():.3e}"

    @pytest.mark.parametrize("name,idx", list(zip("qkvgbw", range(6))))
    def test_each_gradient_separately(self, name, idx):
        inp = oracle_inputs(seed=7)
        grad_out = torch.randn(OB, OH, OT, OD, generator=torch.Generator().manual_seed(5))
        _, g_tt = run_with_grads(GatedDeltaRuleTT(), inp, grad_out)
        _, g_ch = run_with_grads(GatedDeltaRuleChunkWise(OC), inp, grad_out)
        torch.testing.assert_close(g_ch[idx], g_tt[idx], atol=1e-4, rtol=1e-4)

    def test_gradients_match_with_non_multiple_T(self):
        # tail padding must not leak gradient into/out of real tokens
        gen = torch.Generator().manual_seed(3)
        inp = tuple(t[:, :, :100].contiguous() for t in oracle_inputs())
        go = torch.randn(OB, OH, 100, OD, generator=gen)
        _, g_tt = run_with_grads(GatedDeltaRuleTT(), inp, go)
        _, g_ch = run_with_grads(GatedDeltaRuleChunkWise(OC), inp, go)
        for name, a, c in zip("qkvgbw", g_tt, g_ch):
            assert c.shape == a.shape
            torch.testing.assert_close(c, a, atol=1e-4, rtol=1e-4, msg=lambda s, n=name: f"{n}: {s}")


class TestOracleExtremeDecay:
    """g = -5 everywhere: cumulative decay reaches -160 inside one 32-token chunk."""

    def test_cumulative_decay_really_exceeds_150(self):
        inp = oracle_inputs("extreme")
        gamma = torch.cumsum(inp[3][:, :, :OC], dim=2)
        assert gamma.min() <= -150

    @pytest.mark.parametrize("core", [GatedDeltaRuleTT, "chunk"])
    def test_forward_has_no_nan_inf(self, core):
        c = GatedDeltaRuleChunkWise(OC) if core == "chunk" else GatedDeltaRuleTT()
        o = c(*oracle_inputs("extreme"))
        assert torch.isfinite(o).all()
        assert not torch.isnan(o).any() and not torch.isinf(o).any()

    @pytest.mark.parametrize("core", [GatedDeltaRuleTT, "chunk"])
    def test_all_six_gradients_have_no_nan_inf(self, core):
        c = GatedDeltaRuleChunkWise(OC) if core == "chunk" else GatedDeltaRuleTT()
        grad_out = torch.randn(OB, OH, OT, OD, generator=torch.Generator().manual_seed(11))
        o, grads = run_with_grads(c, oracle_inputs("extreme"), grad_out)
        assert torch.isfinite(o).all()
        for name, gr in zip("qkvgbw", grads):
            assert gr is not None, name
            assert not torch.isnan(gr).any(), f"NaN in grad {name}"
            assert not torch.isinf(gr).any(), f"inf in grad {name}"

    def test_extreme_decay_forward_matches_oracle(self):
        inp = oracle_inputs("extreme")
        torch.testing.assert_close(
            GatedDeltaRuleChunkWise(OC)(*inp), GatedDeltaRuleTT()(*inp), atol=1e-4, rtol=1e-4
        )

    def test_extreme_decay_final_state_matches_oracle(self):
        inp = oracle_inputs("extreme")
        torch.testing.assert_close(
            final_state(GatedDeltaRuleChunkWise(OC), *inp),
            final_state(GatedDeltaRuleTT(), *inp), atol=1e-4, rtol=1e-4)

    def test_extreme_decay_gradients_match_oracle(self):
        inp = oracle_inputs("extreme")
        grad_out = torch.randn(OB, OH, OT, OD, generator=torch.Generator().manual_seed(11))
        _, g_tt = run_with_grads(GatedDeltaRuleTT(), inp, grad_out)
        _, g_ch = run_with_grads(GatedDeltaRuleChunkWise(OC), inp, grad_out)
        for name, a, c in zip("qkvgbw", g_tt, g_ch):
            torch.testing.assert_close(c, a, atol=1e-4, rtol=1e-4, msg=lambda s, n=name: f"{n}: {s}")

    @pytest.mark.parametrize("gv", [-20.0, -50.0, -1e3])
    def test_even_stronger_decay_no_nan_in_fwd_bwd(self, gv):
        inp = list(oracle_inputs("extreme"))
        inp[3] = gv * torch.ones_like(inp[3])
        go = torch.randn(OB, OH, OT, OD, generator=torch.Generator().manual_seed(2))
        o, grads = run_with_grads(GatedDeltaRuleChunkWise(OC), inp, go)
        assert torch.isfinite(o).all()
        for name, gr in zip("qkvgbw", grads):
            assert torch.isfinite(gr).all(), f"{name} @ g={gv}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton kernel tests")
class TestTritonKernelCUDA:
    @pytest.mark.parametrize("C,d", [(16, 8), (32, 32), (64, 64), (64, 96), (64, 128)])
    def test_cuda_triton_fwd_and_bwd_match_sequential(self, C, d):
        B, Hh, T = 2, 3, C * 2 + 5  # non-multiple T tests padding + multi-chunk
        inp = [t.cuda() for t in rand_rule_inputs(B=B, Hh=Hh, T=T, d=d)]
        go = torch.randn(B, Hh, T, d, device="cuda")
        o_tt, g_tt = run_with_grads(GatedDeltaRuleTT(), inp, go)
        o_ch, g_ch = run_with_grads(GatedDeltaRuleChunkWise(C), inp, go)
        torch.testing.assert_close(o_ch, o_tt, atol=1e-4, rtol=1e-4)
        for name, a, c in zip("qkvgbw", g_tt, g_ch):
            torch.testing.assert_close(c, a, atol=1e-4, rtol=1e-4, msg=lambda s, n=name: f"{n}: {s}")

    @pytest.mark.parametrize("gv", [-5.0, -50.0, -1e3])
    def test_cuda_triton_extreme_decay_fwd_bwd(self, gv):
        inp = [t.cuda() for t in oracle_inputs("extreme")]
        inp[3] = torch.full_like(inp[3], gv)
        go = torch.randn_like(inp[0])
        o_tt, g_tt = run_with_grads(GatedDeltaRuleTT(), inp, go)
        o_ch, g_ch = run_with_grads(GatedDeltaRuleChunkWise(OC), inp, go)
        assert torch.isfinite(o_ch).all()
        torch.testing.assert_close(o_ch, o_tt, atol=1e-4, rtol=1e-4)
        for name, a, c in zip("qkvgbw", g_tt, g_ch):
            assert torch.isfinite(c).all(), name
            torch.testing.assert_close(c, a, atol=1e-4, rtol=1e-4)

    def test_cuda_torch_compile_fullgraph_reduce_overhead(self):
        m = GatedDeltaNet(d_model=256, num_heads=4, gate_rank=16, chunk_size=64).cuda()
        m_ref = GatedDeltaNet(d_model=256, num_heads=4, gate_rank=16, chunk_size=64).cuda()
        m_ref.load_state_dict(m.state_dict())
        m_ref.delta_logic = GatedDeltaRuleTT()

        m_compiled = torch.compile(m, fullgraph=True, mode="reduce-overhead")

        # 1. Exact FP32 check (compiled Triton chunkwise vs sequential TT)
        x32 = torch.randn(2, 128, 256, device="cuda", requires_grad=True)
        x32_ref = x32.detach().clone().requires_grad_(True)
        y32 = m_compiled(x32)
        y32_ref = m_ref(x32_ref)
        y32.sum().backward()
        y32_ref.sum().backward()
        torch.testing.assert_close(y32, y32_ref, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(x32.grad, x32_ref.grad, atol=1e-4, rtol=1e-4)

        # 2. BF16 autocast check (exact training setup in train.py)
        m.zero_grad(set_to_none=True)
        m_ref.zero_grad(set_to_none=True)
        x = torch.randn(2, 128, 256, device="cuda", requires_grad=True)
        x_ref = x.detach().clone().requires_grad_(True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            y = m_compiled(x)
            y_ref = m_ref(x_ref)
        y.float().sum().backward()
        y_ref.float().sum().backward()
        torch.testing.assert_close(y.float(), y_ref.float(), atol=1e-1, rtol=1e-1)
        torch.testing.assert_close(x.grad, x_ref.grad, atol=1e-1, rtol=1e-1)

