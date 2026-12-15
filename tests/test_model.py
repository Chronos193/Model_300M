import math
import pytest
import torch
import torch.nn.functional as F
from model_300m.config import ModelConfig
from model_300m.layer_new import Layer, MultiHeadAttenResRouter
from model_300m.model import Model
from model_300m.norm import ZeroCenteredRMSNorm


def small_config(**overrides) -> ModelConfig:
    kw = dict(
        vocab_size=256,
        d_model=64,
        num_blocks=2,
        num_q_heads=4,
        num_kv_heads=2,
        max_context=32,
        max_orig_context=32,
        rope_frac=0.75,
        num_heads_delta=4,
        gate_rank_delta=8,
        chunk_size_delta=8,
        conv_kernel_delta=4,
        ff_frac=2.0,
        mlp_type="swiglu",
        nheads_router=4,
        tie_embeddings=True,
        sublayers_per_block=6,
        loss_fused_lm=False,
    )
    kw.update(overrides)
    return ModelConfig(**kw)


@pytest.fixture(autouse=True)
def seed():
    torch.manual_seed(0)


# ======================================================================
# Full ModelConfig on meta device (zero memory / VRAM)
# ======================================================================
class TestMetaFullConfig:
    def test_meta_init_and_param_count(self):
        cfg = ModelConfig(loss_fused_lm=False)
        with torch.device("meta"):
            m = Model(cfg)
        assert len(m.layers) == cfg.num_blocks
        assert all(isinstance(l, Layer) for l in m.layers)
        assert isinstance(m.final_router, MultiHeadAttenResRouter)
        assert isinstance(m.final_norm, ZeroCenteredRMSNorm)
        assert m.lm_head.weight is m.embed_tokens.weight
        assert m.embed_tokens.weight.device.type == "meta"
        total_params = sum(p.numel() for p in m.parameters())
        assert total_params == 358_984_448

    def test_meta_untied_embeddings(self):
        cfg = ModelConfig(tie_embeddings=False, loss_fused_lm=False)
        with torch.device("meta"):
            m = Model(cfg)
        assert m.lm_head.weight is not m.embed_tokens.weight
        total_params = sum(p.numel() for p in m.parameters())
        assert total_params == 358_984_448 + cfg.vocab_size * cfg.d_model

    def test_meta_forward_fp32(self):
        cfg = ModelConfig(loss_fused_lm=False)
        with torch.device("meta"):
            m = Model(cfg)
            x = torch.zeros((2, 16), dtype=torch.long, device="meta")
            y = torch.zeros((2, 16), dtype=torch.long, device="meta")
            logits_only, loss_none = m(x)
            logits, loss = m(x, y)
        assert logits_only.shape == (2, 16, cfg.vocab_size)
        assert logits_only.dtype == torch.float32
        assert loss_none is None
        assert logits.shape == (2, 16, cfg.vocab_size)
        assert logits.dtype == torch.float32
        assert loss.shape == ()
        assert loss.dtype == torch.float32

    def test_meta_forward_bf16(self):
        cfg = ModelConfig(loss_fused_lm=False)
        with torch.device("meta"):
            m = Model(cfg).bfloat16()
            x = torch.zeros((2, 16), dtype=torch.long, device="meta")
            y = torch.zeros((2, 16), dtype=torch.long, device="meta")
            logits, loss = m(x, y)
        assert logits.shape == (2, 16, cfg.vocab_size)
        assert logits.dtype == torch.bfloat16
        assert loss.shape == ()
        assert loss.dtype == torch.float32

    def test_meta_autocast_bf16(self):
        cfg = ModelConfig(loss_fused_lm=False)
        with torch.device("meta"):
            m = Model(cfg)
            x = torch.zeros((2, 16), dtype=torch.long, device="meta")
            y = torch.zeros((2, 16), dtype=torch.long, device="meta")
            with torch.autocast("cpu", dtype=torch.bfloat16):
                logits, loss = m(x, y)
        assert logits.shape == (2, 16, cfg.vocab_size)
        assert logits.dtype in (torch.bfloat16, torch.float32)
        assert loss.shape == ()
        assert loss.dtype == torch.float32


# ======================================================================
# Small config real execution (CPU / fast)
# ======================================================================
class TestInit:
    def test_tied_vs_untied_embeddings(self):
        m_tied = Model(small_config(tie_embeddings=True))
        m_untied = Model(small_config(tie_embeddings=False))
        assert m_tied.lm_head.weight is m_tied.embed_tokens.weight
        assert m_untied.lm_head.weight is not m_untied.embed_tokens.weight

    def test_residual_projection_init_std(self):
        cfg = small_config(d_model=128, num_q_heads=4, num_kv_heads=2, num_heads_delta=4, nheads_router=4)
        m = Model(cfg)
        expected_res_std = 0.02 / math.sqrt(cfg.sublayers_per_block)
        # W_o / W_out / W_down should have smaller std than standard 0.02 linears
        res_stds = [
            p.std().item()
            for n, p in m.named_parameters()
            if n.endswith(("W_o.weight", "W_out.weight", "W_down.weight"))
        ]
        other_stds = [
            p.std().item()
            for n, p in m.named_parameters()
            if n.endswith(("W_q.weight", "W_up.weight"))
        ]
        assert len(res_stds) > 0 and len(other_stds) > 0
        assert sum(res_stds) / len(res_stds) < expected_res_std * 1.5
        assert sum(other_stds) / len(other_stds) > expected_res_std * 1.5
        assert torch.all(m.final_norm.weight == 0)
        assert torch.all(m.final_router.query == 0)

    @pytest.mark.parametrize("mlp_type", ["swiglu", "relu_sq"])
    def test_mlp_types(self, mlp_type):
        m = Model(small_config(mlp_type=mlp_type))
        x = torch.randint(0, 256, (2, 8))
        logits, loss = m(x, x)
        assert logits.shape == (2, 8, 256)
        assert torch.isfinite(loss)


class TestForward:
    def test_logits_and_optional_targets(self):
        cfg = small_config()
        m = Model(cfg).eval()
        x = torch.randint(0, cfg.vocab_size, (2, 10))
        with torch.no_grad():
            logits_no_tgt, loss_none = m(x)
            logits_with_tgt, loss = m(x, x)
        assert loss_none is None
        assert logits_no_tgt.shape == (2, 10, cfg.vocab_size)
        torch.testing.assert_close(logits_no_tgt, logits_with_tgt)
        expected_loss = F.cross_entropy(logits_with_tgt.float().view(-1, cfg.vocab_size), x.view(-1))
        torch.testing.assert_close(loss, expected_loss)

    def test_ignore_index_minus_100(self):
        cfg = small_config()
        m = Model(cfg).eval()
        x = torch.randint(0, cfg.vocab_size, (2, 8))
        targets = x.clone()
        targets[:, :4] = -100
        with torch.no_grad():
            logits, loss = m(x, targets)
        expected = F.cross_entropy(
            logits[:, 4:].float().reshape(-1, cfg.vocab_size),
            targets[:, 4:].reshape(-1),
        )
        torch.testing.assert_close(loss, expected)

    def test_causality(self):
        cfg = small_config()
        m = Model(cfg).eval()
        x1 = torch.randint(0, cfg.vocab_size, (1, 12))
        x2 = x1.clone()
        x2[:, 7:] = (x2[:, 7:] + 1) % cfg.vocab_size
        with torch.no_grad():
            l1, _ = m(x1)
            l2, _ = m(x2)
        torch.testing.assert_close(l1[:, :7], l2[:, :7], atol=1e-5, rtol=1e-5)

    def test_batch_independence(self):
        cfg = small_config()
        m = Model(cfg).eval()
        x = torch.randint(0, cfg.vocab_size, (3, 8))
        with torch.no_grad():
            full, _ = m(x)
            single, _ = m(x[1:2])
        torch.testing.assert_close(full[1:2], single, atol=1e-5, rtol=1e-5)

    @pytest.mark.parametrize("tie_embeddings", [True, False])
    def test_gradients_flow_to_all_parameters(self, tie_embeddings):
        cfg = small_config(tie_embeddings=tie_embeddings)
        m = Model(cfg)
        x = torch.randint(0, cfg.vocab_size, (2, 8))
        _, loss = m(x, x)
        loss.backward()
        for name, p in m.named_parameters():
            assert p.grad is not None, name
            assert torch.isfinite(p.grad).all(), name

    def test_seq_longer_than_max_context_errors(self):
        cfg = small_config(max_context=16, max_orig_context=16, chunk_size_delta=8)
        m = Model(cfg)
        x = torch.randint(0, cfg.vocab_size, (1, 20))
        with pytest.raises(Exception):
            m(x)


class TestBF16:
    def test_bf16_forward_and_backward(self):
        cfg = small_config()
        m = Model(cfg).bfloat16()
        x = torch.randint(0, cfg.vocab_size, (2, 8))
        logits, loss = m(x, x)
        assert logits.dtype == torch.bfloat16
        assert loss.dtype == torch.float32
        assert torch.isfinite(logits.float()).all()
        assert torch.isfinite(loss)
        loss.backward()
        for name, p in m.named_parameters():
            assert p.grad is not None and p.grad.dtype == torch.bfloat16, name
            assert torch.isfinite(p.grad.float()).all(), name

    def test_bf16_close_to_fp32(self):
        cfg = small_config()
        m32 = Model(cfg).eval()
        m16 = Model(cfg).eval()
        m16.load_state_dict(m32.state_dict())
        m16 = m16.bfloat16()
        x = torch.randint(0, cfg.vocab_size, (2, 8))
        with torch.no_grad():
            l32, loss32 = m32(x, x)
            l16, loss16 = m16(x, x)
        torch.testing.assert_close(l16.float(), l32, atol=0.1, rtol=0.1)
        torch.testing.assert_close(loss16, loss32, atol=0.05, rtol=0.05)

    def test_autocast_cpu_bf16(self):
        cfg = small_config()
        m = Model(cfg).eval()
        x = torch.randint(0, cfg.vocab_size, (2, 8))
        with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
            logits, loss = m(x, x)
        assert torch.isfinite(logits.float()).all()
        assert loss.dtype == torch.float32 and torch.isfinite(loss)

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_autocast_cuda_bf16_small_config(self):
        cfg = small_config()
        m = Model(cfg).cuda()
        x = torch.randint(0, cfg.vocab_size, (2, 8), device="cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits, loss = m(x, x)
        assert logits.dtype == torch.bfloat16
        assert loss.dtype == torch.float32 and torch.isfinite(loss)
        loss.backward()
