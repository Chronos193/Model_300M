import pytest
import torch
from model_300m.norm import ZeroCenteredRMSNorm


def test_shape_preserved():
    assert ZeroCenteredRMSNorm(16)(torch.randn(2, 3, 16)).shape == (2, 3, 16)


def test_weight_init_zero():
    assert torch.all(ZeroCenteredRMSNorm(8).weight == 0)


def test_unit_rms_at_init():
    y = ZeroCenteredRMSNorm(64)(torch.randn(4, 64) * 10)
    torch.testing.assert_close(y.pow(2).mean(-1).sqrt(), torch.ones(4), atol=1e-4, rtol=1e-4)


def test_matches_manual():
    n = ZeroCenteredRMSNorm(8, eps=1e-6)
    with torch.no_grad():
        n.weight.copy_(torch.randn(8))
    x = torch.randn(3, 8)
    ref = x / torch.sqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * (1 + n.weight)
    torch.testing.assert_close(n(x), ref, atol=1e-5, rtol=1e-5)


def test_scale_invariance():
    n = ZeroCenteredRMSNorm(32)
    x = torch.randn(2, 32)
    torch.testing.assert_close(n(x), n(x * 100), atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("dt", [torch.float32, torch.bfloat16, torch.float16])
def test_dtype_preserved(dt):
    assert ZeroCenteredRMSNorm(8)(torch.randn(2, 8).to(dt)).dtype == dt


def test_zero_input_finite():
    y = ZeroCenteredRMSNorm(8)(torch.zeros(2, 8))
    assert torch.isfinite(y).all()
    assert torch.all(y == 0)


def test_large_values_bf16_finite():
    x = torch.full((2, 8), 1e4, dtype=torch.bfloat16)
    assert torch.isfinite(ZeroCenteredRMSNorm(8)(x)).all()


def test_gradients():
    n = ZeroCenteredRMSNorm(8)
    x = torch.randn(2, 8, requires_grad=True)
    n(x).sum().backward()
    assert x.grad is not None
    assert n.weight.grad is not None


def test_wrong_dim_raises():
    with pytest.raises(Exception):
        ZeroCenteredRMSNorm(8)(torch.randn(2, 4))


def test_weight_shifts_scale():
    n = ZeroCenteredRMSNorm(8)
    with torch.no_grad():
        n.weight.fill_(1.0)
    x = torch.randn(2, 8)
    torch.testing.assert_close(n(x), 2 * ZeroCenteredRMSNorm(8)(x), atol=1e-5, rtol=1e-5)
