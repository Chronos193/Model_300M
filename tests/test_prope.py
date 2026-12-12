import math

import pytest
import torch
from model_300m.prope import precompute_angles, apply_rope


def pa(max_T, d, orig=None, **kw):
    """precompute_angles(max_T, orig_max_T, d, ...); orig defaults to max_T."""
    return precompute_angles(max_T, max_T if orig is None else orig, d, **kw)


BASE = 16384  # default `base` of precompute_angles


def base_theta(d, base=BASE):
    i = torch.arange(0, d // 2, dtype=torch.float32)
    return base ** (-2 * i / d)


def recover_theta(cos, sin):
    """Frequencies from the angle table (position 1 row), valid while theta < pi."""
    return torch.atan2(sin[1], cos[1])


# --------------------------------------------------------------------------
# precompute_angles (plain RoPE)
# --------------------------------------------------------------------------
class TestPrecomputeAngles:
    def test_shapes(self):
        cos, sin, _ = pa(10, 8)
        assert cos.shape == (10, 4) and sin.shape == (10, 4)

    def test_position_zero(self):
        cos, sin, _ = pa(5, 8)
        assert torch.all(cos[0] == 1) and torch.all(sin[0] == 0)

    def test_first_frequency_is_one(self):
        _, sin, _ = pa(4, 8)
        torch.testing.assert_close(sin[:, 0], torch.sin(torch.arange(4.0)))

    def test_frequencies_decreasing(self):
        cos, sin, _ = pa(2, 16)
        theta = torch.atan2(sin[1], cos[1])
        assert torch.all(theta[:-1] > theta[1:])

    def test_pythagorean(self):
        cos, sin, _ = pa(50, 16)
        torch.testing.assert_close(cos**2 + sin**2, torch.ones(50, 8))

    def test_dtype_float32(self):
        cos, sin, _ = pa(4, 8)
        assert cos.dtype == torch.float32 and sin.dtype == torch.float32

    def test_custom_base(self):
        c1, _, _ = pa(4, 8, base=BASE)
        c2, _, _ = pa(4, 8, base=500000)
        assert not torch.allclose(c1, c2)

    def test_odd_head_dim_ignores_last(self):
        cos, _, _ = pa(3, 7)
        assert cos.shape == (3, 3)

    def test_returns_three_values(self):
        assert len(pa(4, 8)) == 3

    def test_max_T_one(self):
        cos, sin, _ = pa(1, 8)
        assert cos.shape == (1, 4)


# --------------------------------------------------------------------------
# YaRN
# --------------------------------------------------------------------------
class TestYarn:
    @pytest.mark.parametrize("scale", [1.0, 0.5, 0.0, -2.0])
    def test_scale_le_one_is_plain_rope(self, scale):
        plain = pa(64, 16)
        out = pa(64, 16, yarn_scale=scale)
        torch.testing.assert_close(out[0], plain[0])
        torch.testing.assert_close(out[1], plain[1])
        assert out[2] == 1.0

    def test_mscale_formula(self):
        for s in (1.5, 2.0, 4.0, 8.0, 16.0):
            _, _, m = pa(64, 16, yarn_scale=s)
            assert m == pytest.approx(0.1 * math.log(s) + 1.0)

    def test_mscale_greater_than_one_when_scaled(self):
        assert pa(64, 16, yarn_scale=2.0)[2] > 1.0

    def test_mscale_is_python_float(self):
        assert isinstance(pa(64, 16, yarn_scale=4.0)[2], float)

    def test_shapes_and_dtype_unchanged(self):
        cos, sin, _ = pa(64, 16, yarn_scale=4.0)
        assert cos.shape == (64, 8) and sin.shape == (64, 8)
        assert cos.dtype == torch.float32

    def test_position_zero_unchanged(self):
        cos, sin, _ = pa(64, 16, yarn_scale=4.0)
        assert torch.all(cos[0] == 1) and torch.all(sin[0] == 0)

    def test_pythagorean(self):
        cos, sin, _ = pa(128, 32, yarn_scale=4.0)
        torch.testing.assert_close(cos**2 + sin**2, torch.ones(128, 16))

    def test_theta_never_increases(self):
        # interpolation only ever lowers a frequency (theta/scale <= theta)
        max_T, d, s = 4096, 64, 4.0
        th = recover_theta(*pa(max_T, d, yarn_scale=s)[:2])
        assert torch.all(th <= base_theta(d) + 1e-6)

    def test_theta_not_below_interpolated(self):
        max_T, d, s = 4096, 64, 4.0
        th = recover_theta(*pa(max_T, d, yarn_scale=s)[:2])
        assert torch.all(th >= base_theta(d) / s - 1e-6)

    def test_high_frequency_dims_unchanged(self):
        # wavelength << max_T/beta  ->  r >= beta  ->  gamma = 1  -> theta unchanged
        max_T, d, s = 4096, 64, 4.0
        th = recover_theta(*pa(max_T, d, yarn_scale=s)[:2])
        ref = base_theta(d)
        r = max_T / (2 * math.pi / ref)
        mask = r >= 32.0
        assert mask.any()
        torch.testing.assert_close(th[mask], ref[mask], atol=1e-6, rtol=1e-5)

    def test_low_frequency_dims_fully_interpolated(self):
        # r <= alpha -> gamma = 0 -> theta / scale
        max_T, d, s = 256, 64, 4.0
        th = recover_theta(*pa(max_T, d, yarn_scale=s)[:2])
        ref = base_theta(d)
        r = max_T / (2 * math.pi / ref)
        mask = r <= 1.0
        assert mask.any()
        torch.testing.assert_close(th[mask], ref[mask] / s, atol=1e-6, rtol=1e-5)

    def test_middle_band_is_blended(self):
        max_T, d, s = 4096, 64, 4.0
        th = recover_theta(*pa(max_T, d, yarn_scale=s)[:2])
        ref = base_theta(d)
        r = max_T / (2 * math.pi / ref)
        mask = (r > 1.0) & (r < 32.0)
        assert mask.any()
        assert torch.all(th[mask] < ref[mask]) and torch.all(th[mask] > ref[mask] / s)

    def test_matches_reference_formula(self):
        max_T, d, s, a, b = 2048, 32, 8.0, 2.0, 16.0
        cos, sin, m = pa(max_T, d, yarn_scale=s, alpha=a, beta=b)
        ref = base_theta(d)
        r = max_T / (2 * math.pi / ref)
        g = ((r - a) / (b - a)).clamp(0, 1)
        theta = (1 - g) * ref / s + g * ref
        ang = torch.outer(torch.arange(max_T, dtype=torch.float32), theta)
        torch.testing.assert_close(cos, torch.cos(ang), atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(sin, torch.sin(ang), atol=1e-5, rtol=1e-5)
        assert m == pytest.approx(0.1 * math.log(s) + 1)

    def test_r_uses_original_context_not_extended(self):
        max_T, orig, d, s = 4096, 1024, 64, 4.0
        th = recover_theta(*pa(max_T, d, orig=orig, yarn_scale=s)[:2])
        ref = base_theta(d)
        r = orig / (2 * math.pi / ref)
        g = ((r - 1.0) / 31.0).clamp(0, 1)
        torch.testing.assert_close(th, (1 - g) * ref / s + g * ref, atol=1e-6, rtol=1e-5)

    def test_orig_context_ignored_without_yarn(self):
        a = pa(64, 16, orig=8)
        b = pa(64, 16, orig=64)
        torch.testing.assert_close(a[0], b[0])

    def test_table_length_follows_max_T_not_orig(self):
        cos, _, _ = pa(100, 16, orig=10, yarn_scale=2.0)
        assert cos.shape[0] == 100

    def test_theta_monotonic_non_increasing_in_dim(self):
        th = recover_theta(*pa(4096, 64, yarn_scale=4.0)[:2])
        assert torch.all(th[:-1] >= th[1:] - 1e-9)

    def test_larger_scale_slows_low_freqs_more(self):
        t2 = recover_theta(*pa(512, 64, yarn_scale=2.0)[:2])
        t8 = recover_theta(*pa(512, 64, yarn_scale=8.0)[:2])
        assert t8[-1] < t2[-1]

    def test_alpha_equals_beta_raises_or_nonfinite(self):
        # (beta - alpha) == 0 -> division by zero; document the behaviour
        cos, sin, _ = pa(64, 16, yarn_scale=2.0, alpha=4.0, beta=4.0)
        assert torch.isfinite(cos).all() and torch.isfinite(sin).all()

    def test_alpha_greater_than_beta(self):
        cos, _, _ = pa(64, 16, yarn_scale=2.0, alpha=32.0, beta=1.0)
        assert torch.isfinite(cos).all()

    def test_yarn_changes_table(self):
        plain = pa(512, 64)[0]
        yarn = pa(512, 64, yarn_scale=4.0)[0]
        assert not torch.allclose(plain, yarn)

    def test_scale_just_above_one(self):
        _, _, m = pa(64, 16, yarn_scale=1.0001)
        assert 1.0 < m < 1.001

    def test_apply_rope_with_yarn_preserves_norm(self):
        cos, sin, _ = pa(64, 16, yarn_scale=4.0)
        x = torch.randn(1, 2, 64, 16)
        y = apply_rope(x, cos, sin, 0, 64)
        torch.testing.assert_close(y.norm(dim=-1), x.norm(dim=-1), atol=1e-5, rtol=1e-5)

    def test_apply_rope_with_yarn_relative_property(self):
        cos, sin, _ = pa(64, 16, yarn_scale=4.0)
        q, k = torch.randn(16), torch.randn(16)

        def dot(m, n):
            qm = apply_rope(q.view(1, 1, 1, 16), cos, sin, m, m + 1)
            kn = apply_rope(k.view(1, 1, 1, 16), cos, sin, n, n + 1)
            return (qm * kn).sum()

        torch.testing.assert_close(dot(9, 4), dot(30, 25), atol=1e-4, rtol=1e-4)

    def test_pope_slowest_rotated_frequency_with_yarn_off(self):
        cos, sin, _ = pa(4, 64)
        x = torch.zeros(1, 1, 4, 64)
        x[..., 46] = 1.0
        y = apply_rope(x, cos, sin, 0, 4, fraction=0.75)
        expected = torch.cos(torch.arange(4.0) * BASE ** (-46 / 64))
        torch.testing.assert_close(y[0, 0, :, 46], expected, atol=1e-5, rtol=1e-5)


# --------------------------------------------------------------------------
# apply_rope
# --------------------------------------------------------------------------
@pytest.fixture
def tables():
    torch.manual_seed(0)
    cos, sin, _ = pa(32, 16)
    return cos, sin


class TestApplyRope:
    @pytest.mark.parametrize("dt", [torch.float32, torch.bfloat16])
    def test_shape_and_dtype(self, tables, dt):
        cos, sin = tables
        x = torch.randn(2, 3, 10, 16).to(dt)
        y = apply_rope(x, cos, sin, 0, 10)
        assert y.shape == x.shape and y.dtype == dt

    def test_position_zero_identity(self, tables):
        cos, sin = tables
        x = torch.randn(1, 2, 1, 16)
        torch.testing.assert_close(apply_rope(x, cos, sin, 0, 1), x)

    def test_preserves_norm_per_token(self, tables):
        cos, sin = tables
        x = torch.randn(2, 2, 10, 16)
        y = apply_rope(x, cos, sin, 0, 10)
        torch.testing.assert_close(y.norm(dim=-1), x.norm(dim=-1), atol=1e-5, rtol=1e-5)

    def test_matches_complex_reference(self, tables):
        cos, sin = tables
        x = torch.randn(1, 1, 6, 16)
        y = apply_rope(x, cos, sin, 0, 6)
        xc = torch.view_as_complex(x.reshape(1, 1, 6, 8, 2))
        ref = torch.view_as_real(xc * torch.complex(cos[:6], sin[:6])).reshape(1, 1, 6, 16)
        torch.testing.assert_close(y, ref, atol=1e-5, rtol=1e-5)

    def test_relative_position_property(self, tables):
        cos, sin = tables
        q, k = torch.randn(16), torch.randn(16)

        def dot(m, n):
            qm = apply_rope(q.view(1, 1, 1, 16), cos, sin, m, m + 1)
            kn = apply_rope(k.view(1, 1, 1, 16), cos, sin, n, n + 1)
            return (qm * kn).sum()

        torch.testing.assert_close(dot(3, 1), dot(10, 8), atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(dot(5, 5), dot(0, 0), atol=1e-4, rtol=1e-4)

    def test_start_pos_offset_matches_full(self, tables):
        cos, sin = tables
        x = torch.randn(1, 2, 10, 16)
        full = apply_rope(x, cos, sin, 0, 10)
        part = apply_rope(x[:, :, 4:7], cos, sin, 4, 7)
        torch.testing.assert_close(part, full[:, :, 4:7])

    def test_fraction_leaves_tail_untouched(self, tables):
        cos, sin = tables
        x = torch.randn(1, 2, 8, 16)
        y = apply_rope(x, cos, sin, 0, 8, fraction=0.5)
        assert torch.equal(y[..., 8:], x[..., 8:])
        assert not torch.allclose(y[..., :8], x[..., :8])

    def test_fraction_zero_is_identity(self, tables):
        cos, sin = tables
        x = torch.randn(1, 2, 8, 16)
        torch.testing.assert_close(apply_rope(x, cos, sin, 0, 8, fraction=0.0), x)

    def test_fraction_one_equals_default(self, tables):
        cos, sin = tables
        x = torch.randn(1, 2, 8, 16)
        torch.testing.assert_close(
            apply_rope(x, cos, sin, 0, 8, fraction=1.0), apply_rope(x, cos, sin, 0, 8)
        )

    def test_odd_rotary_dim_asserts(self, tables):
        cos, sin = tables
        with pytest.raises(AssertionError):
            apply_rope(torch.randn(1, 1, 4, 16), cos, sin, 0, 4, fraction=0.2)

    def test_seq_longer_than_table_errors(self, tables):
        cos, sin = tables
        with pytest.raises(Exception):
            apply_rope(torch.randn(1, 1, 40, 16), cos, sin, 0, 40)

    def test_bf16_close_to_fp32(self, tables):
        cos, sin = tables
        x = torch.randn(1, 2, 16, 16)
        ref = apply_rope(x, cos, sin, 0, 16)
        out = apply_rope(x.bfloat16(), cos, sin, 0, 16).float()
        torch.testing.assert_close(out, ref, atol=5e-2, rtol=5e-2)

    def test_prope_keeps_highest_frequencies_of_full_rope(self, tables):
        # p-RoPE: frequencies are defined over full head_dim; only the first
        # fraction of (highest-frequency) pairs is rotated.
        cos, sin = tables
        x = torch.randn(1, 1, 8, 16)
        y = apply_rope(x, cos, sin, 0, 8, fraction=0.5)
        full = apply_rope(x, cos, sin, 0, 8, fraction=1.0)
        torch.testing.assert_close(y[..., :8], full[..., :8])
        torch.testing.assert_close(y[..., 8:], x[..., 8:])
