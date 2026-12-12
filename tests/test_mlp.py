import pytest
import torch
import torch.nn.functional as F
from model_300m.mlp import SwiGLU, ReLU_SQ
from model_300m.norm import ZeroCenteredRMSNorm

D = 64
FRAC = 4.0
D_FF = 256

BLOCKS = [SwiGLU, ReLU_SQ]


@pytest.fixture(autouse=True)
def seed():
    torch.manual_seed(0)


def ref_norm(x, eps=1e-6):
    return x / torch.sqrt(x.pow(2).mean(-1, keepdim=True) + eps)  # weight=0 at init


def ref_forward(m, x, norm=True):
    h = ref_norm(x) if norm else x
    if isinstance(m, SwiGLU):
        mid = m.W_up(h) * F.silu(m.W_gate(h))
    else:
        mid = F.relu(m.W_up(h)) ** 2
    return m.W_down(mid)


# ----------------------------------------------------------------- init
@pytest.mark.parametrize("cls", BLOCKS)
class TestInit:
    def test_constructs(self, cls):
        cls(D, FRAC)

    def test_hidden_size(self, cls):
        m = cls(D, FRAC)
        assert m.W_up.weight.shape == (D_FF, D)
        assert m.W_down.weight.shape == (D, D_FF)

    @pytest.mark.parametrize("d,frac", [(64, 1.0), (96, 8 / 3), (100, 2.5), (1024, 8 / 3), (768, 4.0)])
    def test_hidden_size_is_multiple_of_64_close_to_target(self, cls, d, frac):
        d_ff = cls(d, frac).W_up.out_features
        assert d_ff > 0
        assert d_ff % 64 == 0
        assert 0 <= frac * d - d_ff < 64

    def test_no_biases(self, cls):
        m = cls(D, FRAC)
        assert all(n.endswith("weight") for n, _ in m.named_parameters())

    def test_enable_pre_norm_flag_is_stored(self, cls):
        assert cls(D, FRAC, enable_pre_norm=False).enable_pre_norm is False
        assert cls(D, FRAC).enable_pre_norm is True

    def test_swiglu_has_gate_relu_sq_does_not(self, cls):
        assert hasattr(cls(D, FRAC), "W_gate") == (cls is SwiGLU)


# -------------------------------------------------------------- forward
@pytest.mark.parametrize("cls", BLOCKS)
class TestForward:
    @pytest.mark.parametrize("shape", [(2, 5, D), (1, 1, D), (3, 17, D)])
    def test_shape_preserved(self, cls, shape):
        assert cls(D, FRAC)(torch.randn(*shape)).shape == shape

    @pytest.mark.parametrize("norm", [True, False])
    def test_matches_reference(self, cls, norm):
        m = cls(D, FRAC, enable_pre_norm=norm).eval()
        x = torch.randn(2, 6, D)
        with torch.no_grad():
            torch.testing.assert_close(m(x), ref_forward(m, x, norm), atol=1e-5, rtol=1e-5)

    @pytest.mark.parametrize("norm", [True, False])
    def test_zero_w_down_gives_zero_output(self, cls, norm):
        # W_down = 0 -> branch output must be 0 (no internal residual)
        m = cls(D, FRAC, enable_pre_norm=norm)
        with torch.no_grad():
            m.W_down.weight.zero_()
        x = torch.randn(2, 5, D) * 10
        torch.testing.assert_close(m(x), torch.zeros_like(x))

    def test_zero_input_gives_zero_output(self, cls):
        assert torch.all(cls(D, FRAC)(torch.zeros(2, 3, D)) == 0)

    def test_norm_makes_branch_scale_invariant(self, cls):
        # the branch output depends on x only through norm(x)
        m = cls(D, FRAC).eval()
        x = torch.randn(2, 4, D)
        with torch.no_grad():
            b1 = m(x)
            b2 = m(100 * x)
        torch.testing.assert_close(b1, b2, atol=1e-4, rtol=1e-4)

    def test_without_norm_branch_is_not_scale_invariant(self, cls):
        m = cls(D, FRAC, enable_pre_norm=False).eval()
        x = torch.randn(2, 4, D)
        with torch.no_grad():
            assert not torch.allclose(m(x), m(10 * x), atol=1e-3)

    def test_position_wise(self, cls):
        # no mixing across tokens or batch items
        m = cls(D, FRAC).eval()
        x = torch.randn(3, 6, D)
        with torch.no_grad():
            full = m(x)
            torch.testing.assert_close(full[1, 2], m(x[1:2, 2:3])[0, 0], atol=1e-5, rtol=1e-5)

    def test_deterministic(self, cls):
        m = cls(D, FRAC).eval()
        x = torch.randn(2, 3, D)
        torch.testing.assert_close(m(x), m(x))

    def test_finite_with_large_inputs(self, cls):
        assert torch.isfinite(cls(D, FRAC)(torch.randn(2, 3, D) * 1e3)).all()

    def test_gradients(self, cls):
        m = cls(D, FRAC)
        x = torch.randn(2, 4, D, requires_grad=True)
        m(x).sum().backward()
        assert x.grad is not None and torch.isfinite(x.grad).all()
        for n, p in m.named_parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all(), n

    def test_norm_params_unused_when_disabled(self, cls):
        m = cls(D, FRAC, enable_pre_norm=False)
        m(torch.randn(2, 3, D)).sum().backward()
        assert m.norm.weight.grad is None

    def test_zero_gradient_when_w_down_zero(self, cls):
        m = cls(D, FRAC)
        with torch.no_grad():
            m.W_down.weight.zero_()
        x = torch.randn(2, 3, D, requires_grad=True)
        m(x).sum().backward()
        torch.testing.assert_close(x.grad, torch.zeros_like(x))


# -------------------------------------------------------- activations
class TestActivations:
    def test_relu_sq_is_squared_relu(self):
        m = ReLU_SQ(D, FRAC, enable_pre_norm=False)
        with torch.no_grad():
            m.W_up.weight.copy_(torch.eye(D_FF, D))       # first D hidden units = x
            m.W_down.weight.copy_(torch.eye(D, D_FF))     # read them back
        x = torch.tensor([[-2.0, -0.5, 0.0, 0.5, 3.0] + [1.0] * (D - 5)])
        expected = F.relu(x) ** 2
        torch.testing.assert_close(m(x), expected)

    def test_relu_sq_negative_preactivation_contributes_nothing(self):
        m = ReLU_SQ(D, FRAC, enable_pre_norm=False)
        with torch.no_grad():
            m.W_up.weight.copy_(torch.eye(D_FF, D))
            m.W_down.weight.copy_(torch.eye(D, D_FF))
        x = -torch.rand(1, 3, D) - 0.1
        torch.testing.assert_close(m(x), torch.zeros_like(x))

    def test_swiglu_gate_zero_kills_branch(self):
        m = SwiGLU(D, FRAC, enable_pre_norm=False)
        with torch.no_grad():
            m.W_gate.weight.zero_()   # silu(0) = 0
        x = torch.randn(2, 3, D)
        torch.testing.assert_close(m(x), torch.zeros_like(x))

    def test_swiglu_up_zero_kills_branch(self):
        m = SwiGLU(D, FRAC, enable_pre_norm=False)
        with torch.no_grad():
            m.W_up.weight.zero_()
        x = torch.randn(2, 3, D)
        torch.testing.assert_close(m(x), torch.zeros_like(x))

    def test_swiglu_uses_silu_not_sigmoid_or_relu(self):
        m = SwiGLU(D, FRAC, enable_pre_norm=False)
        with torch.no_grad():
            m.W_up.weight.copy_(torch.eye(D_FF, D))
            m.W_gate.weight.copy_(torch.eye(D_FF, D))
            m.W_down.weight.copy_(torch.eye(D, D_FF))
        x = torch.randn(1, 4, D)
        torch.testing.assert_close(m(x), x * F.silu(x), atol=1e-6, rtol=1e-6)


# ---------------------------------------------------------------- bf16
@pytest.mark.parametrize("cls", BLOCKS)
class TestBF16:
    def test_output_dtype(self, cls):
        m = cls(D, FRAC).bfloat16()
        y = m(torch.randn(2, 5, D).bfloat16())
        assert y.dtype == torch.bfloat16 and torch.isfinite(y.float()).all()

    def test_close_to_fp32(self, cls):
        m32 = cls(D, FRAC).eval()
        m16 = cls(D, FRAC).eval()
        m16.load_state_dict(m32.state_dict())
        m16 = m16.bfloat16()
        x = torch.randn(2, 5, D)
        with torch.no_grad():
            torch.testing.assert_close(m16(x.bfloat16()).float(), m32(x), atol=0.15, rtol=0.1)

    def test_no_norm_variant_bf16(self, cls):
        m = cls(D, FRAC, enable_pre_norm=False).bfloat16()
        assert m(torch.randn(2, 3, D).bfloat16()).dtype == torch.bfloat16

    def test_large_values_bf16_finite(self, cls):
        m = cls(D, FRAC).bfloat16()
        assert torch.isfinite(m(torch.full((1, 2, D), 1e3).bfloat16()).float()).all()

    def test_backward_bf16(self, cls):
        m = cls(D, FRAC).bfloat16()
        m(torch.randn(2, 4, D).bfloat16()).float().sum().backward()
        for n, p in m.named_parameters():
            assert p.grad is not None and p.grad.dtype == torch.bfloat16, n
            assert torch.isfinite(p.grad.float()).all(), n

    def test_fp32_model_bf16_input_errors(self, cls):
        with pytest.raises(RuntimeError):
            cls(D, FRAC)(torch.randn(1, 2, D).bfloat16())

    def test_autocast(self, cls):
        m = cls(D, FRAC).eval()
        with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
            y = m(torch.randn(2, 3, D))
        assert torch.isfinite(y.float()).all()


def test_norm_layer_is_zero_centered_rmsnorm():
    assert isinstance(SwiGLU(D, FRAC).norm, ZeroCenteredRMSNorm)
    assert isinstance(ReLU_SQ(D, FRAC).norm, ZeroCenteredRMSNorm)
