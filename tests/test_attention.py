import math

import pytest
import torch
import torch.nn.functional as F
from model_300m.attention import GatedFullAttention


def make(d=32, qh=4, kvh=2, ctx=16, frac=1.0):
    return GatedFullAttention(d, qh, kvh, ctx, ctx, frac)


@pytest.fixture(autouse=True)
def seed():
    torch.manual_seed(0)


def test_init_shapes():
    m = make()
    assert m.head_dim == 8
    assert m.W_k.weight.shape == (16, 32)
    assert m.cos.shape == (16, 4)


def test_buffers_not_persistent():
    sd = make().state_dict()
    assert "cos" not in sd and "sin" not in sd


def test_mscale_is_one_without_yarn():
    assert make().mscale == 1.0


@pytest.mark.parametrize("kwargs", [dict(d=30, qh=4), dict(qh=4, kvh=3)])
def test_bad_heads_asserts(kwargs):
    with pytest.raises(AssertionError):
        make(**kwargs)


def test_forward_shape():
    assert make()(torch.randn(2, 10, 32)).shape == (2, 10, 32)


@pytest.mark.parametrize("kvh", [4, 2, 1])
def test_mha_gqa_mqa(kvh):
    assert make(kvh=kvh)(torch.randn(2, 6, 32)).shape == (2, 6, 32)


@pytest.mark.parametrize("T", [1, 16])
def test_context_edges(T):
    assert make()(torch.randn(1, T, 32)).shape == (1, T, 32)


def test_partial_rope():
    assert make(frac=0.5)(torch.randn(2, 6, 32)).shape == (2, 6, 32)


def test_causality():
    m = make().eval()
    x = torch.randn(1, 8, 32)
    x2 = x.clone()
    x2[:, 5:] = torch.randn(1, 3, 32)
    with torch.no_grad():
        torch.testing.assert_close(m(x)[:, :5], m(x2)[:, :5], atol=1e-5, rtol=1e-5)


def test_batch_independence():
    m = make().eval()
    x = torch.randn(3, 6, 32)
    with torch.no_grad():
        torch.testing.assert_close(m(x)[1:2], m(x[1:2]), atol=1e-5, rtol=1e-5)


def test_gradients_flow():
    m = make()
    m(torch.randn(2, 6, 32)).sum().backward()
    for n, p in m.named_parameters():
        assert p.grad is not None, n


def test_finite_and_deterministic():
    m = make().eval()
    x = torch.randn(2, 6, 32)
    with torch.no_grad():
        a, b = m(x), m(x)
    assert torch.isfinite(a).all()
    torch.testing.assert_close(a, b)


def test_seq_longer_than_max_context_errors():
    with pytest.raises(Exception):
        make(ctx=8)(torch.randn(1, 12, 32))


def test_bf16():
    y = make().bfloat16()(torch.randn(2, 6, 32).bfloat16())
    assert y.dtype == torch.bfloat16


def test_qk_norm_scale_consistency():
    m = make().eval()
    x = torch.randn(1, 6, 32)
    with torch.no_grad():
        m.W_gate.weight.zero_()
        torch.testing.assert_close(m(3 * x), 3 * m(x), atol=1e-4, rtol=1e-4)


def test_matches_reference_with_standard_head_dim_scaling():
    """Softmax scale must be 1/sqrt(head_dim) (times mscale^2), not 1/sqrt(d_model)."""
    from model_300m.prope import apply_rope

    m = make(d=32, qh=4, kvh=2).eval()
    x = torch.randn(2, 8, 32)
    B, T, D = x.shape
    H, KV, hd = 4, 2, m.head_dim
    with torch.no_grad():
        q = m.norm(m.W_q(x).view(B, T, H, hd).transpose(1, 2))
        k = m.norm(m.W_k(x).view(B, T, KV, hd).transpose(1, 2))
        v = m.W_v(x).view(B, T, KV, hd).transpose(1, 2)
        q = apply_rope(q, m.cos, m.sin, 0, T)
        k = apply_rope(k, m.cos, m.sin, 0, T)
        k = k.repeat_interleave(H // KV, dim=1)
        v = v.repeat_interleave(H // KV, dim=1)
        s = (q @ k.transpose(-1, -2)) * (m.mscale**2 / math.sqrt(hd))
        s = s.masked_fill(torch.triu(torch.ones(T, T, dtype=torch.bool), 1), float("-inf"))
        o = (s.softmax(-1) @ v).transpose(1, 2).reshape(B, T, D)
        ref = m.W_o(torch.sigmoid(m.W_gate(x)) * o)
        torch.testing.assert_close(m(x), ref, atol=1e-5, rtol=1e-5)
