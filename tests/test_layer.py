import pytest
import torch
import torch.nn.functional as F
from model_300m.attention import GatedFullAttention
from model_300m.deltanet import GatedDeltaNet
from model_300m.layer_new import Layer, MultiHeadAttenResRouter
from model_300m.mlp import ReLU_SQ, SwiGLU
from model_300m.norm import ZeroCenteredRMSNorm

D = 64
QH = 4
KVH = 2
CTX = 32
ORIG_CTX = 32
ROPE_FRAC = 0.75
DELTA_H = 4
GATE_RANK = 8
CHUNK = 4
FF_FRAC = 2.0
ROUTER_H = 4


def make(mlp_type="swiglu", **overrides):
    kw = dict(
        d_model=D,
        num_q_heads=QH,
        num_kv_heads=KVH,
        max_context=CTX,
        max_orig_context=ORIG_CTX,
        RoPE_frac=ROPE_FRAC,
        num_heads_delta=DELTA_H,
        gate_rank_delta=GATE_RANK,
        chunk_size_delta=CHUNK,
        ff_frac=FF_FRAC,
        mlp_type=mlp_type,
        nheads_router=ROUTER_H,
    )
    kw.update(overrides)
    return Layer(**kw)


def make_blocks(n_blocks=3, B=2, T=8, dtype=torch.float32):
    return [torch.randn(B, T, D, dtype=dtype) for _ in range(n_blocks)]


@pytest.fixture(autouse=True)
def seed():
    torch.manual_seed(0)


# ======================================================================
# MultiHeadAttenResRouter
# ======================================================================
class TestRouterInit:
    def test_attributes(self):
        r = MultiHeadAttenResRouter(D, ROUTER_H)
        assert r.nheads == ROUTER_H
        assert r.head_dim == D // ROUTER_H
        assert isinstance(r.norm, ZeroCenteredRMSNorm)
        assert r.query.shape == (D,)
        assert torch.all(r.query == 0)


class TestRouterForward:
    @pytest.mark.parametrize("n_sources", [1, 2, 4, 7])
    @pytest.mark.parametrize("B,T", [(2, 8), (1, 1)])
    def test_output_shape(self, n_sources, B, T):
        r = MultiHeadAttenResRouter(D, ROUTER_H)
        out = r(make_blocks(n_sources, B=B, T=T))
        assert out.shape == (B, T, D)

    @pytest.mark.parametrize("n_sources", [1, 2, 5])
    def test_zero_query_init_is_uniform_mean(self, n_sources):
        r = MultiHeadAttenResRouter(D, ROUTER_H)
        sources = make_blocks(n_sources, B=2, T=6)
        expected = torch.stack(sources, dim=0).mean(dim=0)
        torch.testing.assert_close(r(sources), expected, atol=1e-5, rtol=1e-5)

    def test_single_source_returns_exact_input_even_with_nonzero_query(self):
        r = MultiHeadAttenResRouter(D, ROUTER_H)
        with torch.no_grad():
            r.query.normal_()
        x = torch.randn(2, 5, D)
        torch.testing.assert_close(r([x]), x, atol=1e-6, rtol=1e-6)

    def test_matches_independent_reference(self):
        r = MultiHeadAttenResRouter(D, ROUTER_H)
        with torch.no_grad():
            r.query.normal_()
            r.norm.weight.normal_()
        sources = make_blocks(4, B=2, T=6)

        # Independent per-head reference
        V = torch.stack(sources, dim=2)  # B, T, S, D
        B, T, S, _ = V.shape
        Vh = V.view(B, T, S, ROUTER_H, D // ROUTER_H).transpose(2, 3)  # B, T, H, S, d
        Kh = r.norm(Vh)
        qh = r.query.view(1, 1, ROUTER_H, 1, D // ROUTER_H)
        alpha = F.softmax((Kh * qh).sum(dim=-1, keepdim=True), dim=-2)
        ref = (alpha * Vh).sum(dim=-2).reshape(B, T, D)

        torch.testing.assert_close(r(sources), ref, atol=1e-5, rtol=1e-5)

    def test_per_head_independent_routing(self):
        # Head 0 prefers source 0; head 1 prefers source 1
        d, nh = 8, 2
        r = MultiHeadAttenResRouter(d, nh)
        s0 = torch.cat([torch.ones(1, 1, 4), torch.zeros(1, 1, 4)], dim=-1)
        s1 = torch.cat([torch.zeros(1, 1, 4), torch.ones(1, 1, 4)], dim=-1)
        with torch.no_grad():
            r.query[:4].fill_(20.0)   # head 0 selects s0 (aligned with +1)
            r.query[4:].fill_(-20.0)  # head 1 avoids s1 (aligned with +1) -> selects s0? flip:
            r.query[4:].fill_(20.0)   # head 1 aligns with s1 (+1 on dims 4..7)
        out = r([s0, s1])
        # Head 0 has norm(s0)=+1, norm(s1)=0 -> picks s0 -> ~1.0
        # Head 1 has norm(s0)=0, norm(s1)=+1 -> picks s1 -> ~1.0
        assert out[0, 0, :4].mean() > 0.99
        assert out[0, 0, 4:].mean() > 0.99

    def test_scale_equivariance_under_positive_scaling(self):
        r = MultiHeadAttenResRouter(D, ROUTER_H)
        with torch.no_grad():
            r.query.normal_()
        sources = make_blocks(3, B=2, T=5)
        out1 = r(sources)
        out2 = r([5.0 * s for s in sources])
        torch.testing.assert_close(out2, 5.0 * out1, atol=1e-4, rtol=1e-4)

    def test_position_and_batch_wise(self):
        r = MultiHeadAttenResRouter(D, ROUTER_H)
        with torch.no_grad():
            r.query.normal_()
        sources = make_blocks(3, B=3, T=6)
        full = r(sources)
        single = r([s[1:2, 4:5] for s in sources])
        torch.testing.assert_close(full[1:2, 4:5], single, atol=1e-5, rtol=1e-5)

    def test_gradients_flow_to_query_norm_and_all_sources(self):
        r = MultiHeadAttenResRouter(D, ROUTER_H)
        with torch.no_grad():
            r.query.normal_()
        sources = [s.requires_grad_(True) for s in make_blocks(4, B=2, T=5)]
        r(sources).pow(2).sum().backward()
        assert r.query.grad is not None and r.query.grad.abs().max() > 0
        assert r.norm.weight.grad is not None
        for i, s in enumerate(sources):
            assert s.grad is not None and torch.isfinite(s.grad).all(), i


class TestRouterBF16:
    def test_output_dtype_and_finite(self):
        r = MultiHeadAttenResRouter(D, ROUTER_H).bfloat16()
        sources = make_blocks(4, B=2, T=8, dtype=torch.bfloat16)
        out = r(sources)
        assert out.dtype == torch.bfloat16
        assert out.shape == (2, 8, D)
        assert torch.isfinite(out.float()).all()

    def test_close_to_fp32(self):
        r32 = MultiHeadAttenResRouter(D, ROUTER_H)
        with torch.no_grad():
            r32.query.normal_()
        r16 = MultiHeadAttenResRouter(D, ROUTER_H)
        r16.load_state_dict(r32.state_dict())
        r16 = r16.bfloat16()
        sources = make_blocks(4, B=2, T=6)
        ref = r32(sources)
        out = r16([s.bfloat16() for s in sources])
        torch.testing.assert_close(out.float(), ref, atol=5e-2, rtol=5e-2)

    def test_large_values_bf16_finite(self):
        r = MultiHeadAttenResRouter(D, ROUTER_H).bfloat16()
        with torch.no_grad():
            r.query.fill_(5.0)
        sources = [s * 1e3 for s in make_blocks(3, B=2, T=4, dtype=torch.bfloat16)]
        out = r(sources)
        assert torch.isfinite(out.float()).all()

    def test_backward_bf16(self):
        r = MultiHeadAttenResRouter(D, ROUTER_H).bfloat16()
        with torch.no_grad():
            r.query.normal_()
        sources = [s.requires_grad_(True) for s in make_blocks(3, B=2, T=4, dtype=torch.bfloat16)]
        r(sources).float().pow(2).sum().backward()
        assert r.query.grad.dtype == torch.bfloat16 and torch.isfinite(r.query.grad.float()).all()
        assert r.norm.weight.grad.dtype == torch.bfloat16
        for s in sources:
            assert s.grad.dtype == torch.bfloat16 and torch.isfinite(s.grad.float()).all()

    def test_autocast_bf16(self):
        r = MultiHeadAttenResRouter(D, ROUTER_H)
        with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
            out = r(make_blocks(3, B=2, T=4))
        assert torch.isfinite(out.float()).all()


# ======================================================================
# Layer (with MultiHeadAttenResRouter)
# ======================================================================
class TestInit:
    def test_routers_created(self):
        m = make("swiglu")
        routers = [m.router1, m.router2, m.router3, m.router4, m.router5, m.router6]
        for r in routers:
            assert isinstance(r, MultiHeadAttenResRouter)
            assert r.nheads == ROUTER_H
        assert len({id(r) for r in routers}) == 6

    def test_swiglu_and_relu_sq_submodules(self):
        ms = make("swiglu")
        mr = make("relu_sq")
        assert isinstance(ms.pre_norm1, ZeroCenteredRMSNorm)
        assert isinstance(ms.pre_norm2, ZeroCenteredRMSNorm)
        assert isinstance(ms.pre_norm3, ZeroCenteredRMSNorm)
        assert isinstance(ms.delta_net1, GatedDeltaNet)
        assert isinstance(ms.delta_net2, GatedDeltaNet)
        assert isinstance(ms.atten, GatedFullAttention)
        for mlp in (ms.mlp1, ms.mlp2, ms.mlp3):
            assert isinstance(mlp, SwiGLU)
            assert mlp.enable_pre_norm is True
        for mlp in (mr.mlp1, mr.mlp2, mr.mlp3):
            assert isinstance(mlp, ReLU_SQ)
            assert mlp.enable_pre_norm is True

    def test_submodules_do_not_share_weights(self):
        m = make()
        assert m.delta_net1 is not m.delta_net2
        assert m.mlp1 is not m.mlp2 and m.mlp2 is not m.mlp3
        assert m.pre_norm1 is not m.pre_norm2 and m.pre_norm2 is not m.pre_norm3

    def test_conv_kernel_passed_to_deltanets(self):
        m = make(conv_kernel_delta=3)
        assert m.delta_net1.conv_q.kernel_size == (3,)
        assert m.delta_net2.conv_q.kernel_size == (3,)

    def test_rope_buffers_not_persistent(self):
        sd = make().state_dict()
        assert "atten.cos" not in sd and "atten.sin" not in sd


@pytest.mark.parametrize("mlp_type", ["swiglu", "relu_sq"])
class TestForward:
    @pytest.mark.parametrize("n_blocks", [1, 2, 4])
    @pytest.mark.parametrize("B,T", [(2, 8), (1, 1), (1, 3), (2, 11), (1, CTX)])
    def test_output_shape(self, mlp_type, n_blocks, B, T):
        y = make(mlp_type)(make_blocks(n_blocks, B=B, T=T))
        assert y.shape == (B, T, D)

    def test_zeroed_branches_produce_zero_block_sum(self, mlp_type):
        # Layer returns the block's accumulated branch sum b_n (partial).
        # If every branch projection is zeroed, every f_l(h) == 0 so partial must be 0
        # (catches mlp1/2/3 adding h into partial internally).
        m = make(mlp_type).eval()
        with torch.no_grad():
            m.delta_net1.W_out.weight.zero_()
            m.delta_net2.W_out.weight.zero_()
            m.atten.W_o.weight.zero_()
            m.mlp1.W_down.weight.zero_()
            m.mlp2.W_down.weight.zero_()
            m.mlp3.W_down.weight.zero_()
        blocks = make_blocks(3, B=2, T=6)
        with torch.no_grad():
            out = m(blocks)
        torch.testing.assert_close(out, torch.zeros_like(out), atol=1e-5, rtol=1e-5)

    def test_causality(self, mlp_type):
        m = make(mlp_type).eval()
        blocks = make_blocks(3, B=1, T=12)
        blocks2 = [b.clone() for b in blocks]
        for b in blocks2:
            b[:, 7:] = torch.randn(1, 5, D)
        with torch.no_grad():
            torch.testing.assert_close(m(blocks)[:, :7], m(blocks2)[:, :7], atol=1e-5, rtol=1e-5)

    def test_past_tokens_affect_future(self, mlp_type):
        m = make(mlp_type).eval()
        blocks = make_blocks(3, B=1, T=10)
        blocks2 = [b.clone() for b in blocks]
        blocks2[0][:, 1] = torch.randn(1, D)
        with torch.no_grad():
            assert not torch.allclose(m(blocks)[:, 5:], m(blocks2)[:, 5:])

    def test_batch_independence(self, mlp_type):
        m = make(mlp_type).eval()
        blocks = make_blocks(3, B=3, T=8)
        with torch.no_grad():
            torch.testing.assert_close(
                m(blocks)[1:2], m([b[1:2] for b in blocks]), atol=1e-5, rtol=1e-5
            )

    def test_deterministic_and_finite(self, mlp_type):
        m = make(mlp_type).eval()
        blocks = make_blocks(3, B=2, T=8)
        with torch.no_grad():
            a, b = m(blocks), m(blocks)
        assert torch.isfinite(a).all()
        torch.testing.assert_close(a, b)

    def test_all_input_blocks_influence_output(self, mlp_type):
        # At non-zero or zero router query, every block in `blocks` contributes.
        m = make(mlp_type).eval()
        blocks = make_blocks(3, B=1, T=6)
        with torch.no_grad():
            base = m(blocks)
            for i in range(3):
                pert = [b.clone() for b in blocks]
                pert[i] = pert[i] + torch.randn_like(pert[i])
                assert not torch.allclose(base, m(pert)), f"block {i} ignored"

    def test_gradients_flow_to_all_parameters_and_blocks(self, mlp_type):
        m = make(mlp_type)
        blocks = [b.requires_grad_(True) for b in make_blocks(3, B=2, T=8)]
        m(blocks).sum().backward()
        for i, b in enumerate(blocks):
            assert b.grad is not None and torch.isfinite(b.grad).all(), f"block {i}"
        for name, p in m.named_parameters():
            assert p.grad is not None, name
            assert torch.isfinite(p.grad).all(), name

    def test_seq_longer_than_max_context_errors(self, mlp_type):
        with pytest.raises(Exception):
            make(mlp_type)(make_blocks(2, B=1, T=CTX + 4))

    def test_sublayer_routing_and_partial_accumulation(self, mlp_type):
        m = make(mlp_type).eval()
        with torch.no_grad():
            for r in (m.router1, m.router2, m.router3, m.router4, m.router5, m.router6):
                r.query.normal_()
        blocks = make_blocks(3, B=2, T=6)
        with torch.no_grad():
            p = m.delta_net1(m.pre_norm1(m.router1(blocks)))
            p = p + m.mlp1(m.router2(blocks + [p]))
            p = p + m.delta_net2(m.pre_norm2(m.router3(blocks + [p])))
            p = p + m.mlp2(m.router4(blocks + [p]))
            p = p + m.atten(m.pre_norm3(m.router5(blocks + [p])))
            p = p + m.mlp3(m.router6(blocks + [p]))
            out = m(blocks)
        torch.testing.assert_close(out, p)


@pytest.mark.parametrize("mlp_type", ["swiglu", "relu_sq"])
class TestBF16:
    def test_output_dtype_and_finite(self, mlp_type):
        m = make(mlp_type).bfloat16().eval()
        blocks = make_blocks(3, B=2, T=10, dtype=torch.bfloat16)
        with torch.no_grad():
            y = m(blocks)
        assert y.dtype == torch.bfloat16
        assert y.shape == (2, 10, D)
        assert torch.isfinite(y.float()).all()

    def test_close_to_fp32_reference(self, mlp_type):
        m32 = make(mlp_type).eval()
        m16 = make(mlp_type).eval()
        m16.load_state_dict(m32.state_dict())
        m16 = m16.bfloat16()
        blocks = make_blocks(3, B=2, T=8)
        with torch.no_grad():
            ref = m32(blocks)
            out = m16([b.bfloat16() for b in blocks])
        torch.testing.assert_close(out.float(), ref, atol=0.3, rtol=0.2)

    def test_backward_bf16(self, mlp_type):
        m = make(mlp_type).bfloat16()
        blocks = [b.requires_grad_(True) for b in make_blocks(3, B=2, T=8, dtype=torch.bfloat16)]
        m(blocks).float().sum().backward()
        for i, b in enumerate(blocks):
            assert b.grad is not None and b.grad.dtype == torch.bfloat16, f"block {i}"
            assert torch.isfinite(b.grad.float()).all(), f"block {i}"
        for name, p in m.named_parameters():
            assert p.grad is not None and p.grad.dtype == torch.bfloat16, name
            assert torch.isfinite(p.grad.float()).all(), name

    def test_autocast_bf16(self, mlp_type):
        m = make(mlp_type).eval()
        with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
            y = m(make_blocks(3, B=2, T=8))
        assert torch.isfinite(y.float()).all()
        assert y.dtype in (torch.bfloat16, torch.float32)

    def test_dtype_mismatch_errors(self, mlp_type):
        with pytest.raises(RuntimeError):
            make(mlp_type)(make_blocks(2, B=1, T=4, dtype=torch.bfloat16))
