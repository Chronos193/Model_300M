import json
from dataclasses import asdict
from pathlib import Path

import pytest
import torch

from model_300m.attention import GatedFullAttention
from model_300m.cache import AttentionKVState, DeltaNetState, KVCache, ModelCache
from model_300m.config import ModelConfig
from model_300m.deltanet import GatedDeltaNet
from model_300m.inference import (
    generate,
    load_model_config,
    load_model_from_checkpoint,
)
from model_300m.model import Model


def tiny_config(**overrides) -> ModelConfig:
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
# 1. GatedFullAttention KV Cache
# ======================================================================
class TestAttentionKVCache:
    @pytest.mark.parametrize("kvh", [4, 2, 1])
    @pytest.mark.parametrize("prefill_len", [1, 5, 11])
    def test_prefill_plus_token_decode_matches_full(self, kvh, prefill_len):
        B, T, D = 2, 16, 32
        attn = GatedFullAttention(D, num_q_heads=4, num_kv_heads=kvh, max_context=24, max_orig_context=24, RoPE_frac=0.75).eval()
        x = torch.randn(B, T, D)

        with torch.no_grad():
            full = attn(x)

            kv = AttentionKVState(
                k=torch.zeros(B, kvh, 24, D // 4),
                v=torch.zeros(B, kvh, 24, D // 4),
            )
            outs = [attn(x[:, :prefill_len], kv_cache=kv)]
            for t in range(prefill_len, T):
                outs.append(attn(x[:, t : t + 1], kv_cache=kv))
            cached = torch.cat(outs, dim=1)

        assert kv.seq_len == T
        torch.testing.assert_close(cached, full, atol=1e-5, rtol=1e-5)

    def test_multi_token_chunked_prefill_matches_full(self):
        B, D = 2, 32
        chunks = [4, 5, 1, 6, 3]
        T = sum(chunks)
        attn = GatedFullAttention(D, num_q_heads=4, num_kv_heads=2, max_context=24, max_orig_context=24, RoPE_frac=0.75).eval()
        x = torch.randn(B, T, D)

        with torch.no_grad():
            full = attn(x)
            kv = AttentionKVState(
                k=torch.zeros(B, 2, 24, D // 4),
                v=torch.zeros(B, 2, 24, D // 4),
            )
            outs = []
            pos = 0
            for c in chunks:
                outs.append(attn(x[:, pos : pos + c], kv_cache=kv))
                pos += c
            cached = torch.cat(outs, dim=1)

        assert kv.seq_len == T
        torch.testing.assert_close(cached, full, atol=1e-5, rtol=1e-5)

    def test_overflow_raises_value_error(self):
        attn = GatedFullAttention(32, 4, 2, max_context=8, max_orig_context=8, RoPE_frac=0.75).eval()
        kv = AttentionKVState(k=torch.zeros(1, 2, 8, 8), v=torch.zeros(1, 2, 8, 8))
        with torch.no_grad():
            attn(torch.randn(1, 6, 32), kv_cache=kv)
            with pytest.raises(ValueError):
                attn(torch.randn(1, 3, 32), kv_cache=kv)


# ======================================================================
# 2. GatedDeltaNet Recurrent + Conv Cache
# ======================================================================
class TestDeltaNetCache:
    @pytest.mark.parametrize("conv_kernel", [1, 4])
    @pytest.mark.parametrize("prefill_len", [1, 3, 8, 13])
    def test_prefill_plus_token_decode_matches_full(self, conv_kernel, prefill_len):
        B, T, D, H = 2, 20, 32, 4
        dn = GatedDeltaNet(D, H, gate_rank=8, chunk_size=8, conv_kernel=conv_kernel).eval()
        x = torch.randn(B, T, D)

        with torch.no_grad():
            full = dn(x)
            state_len = conv_kernel - 1
            ds = DeltaNetState(
                S=torch.zeros(B, H, D // H, D // H, dtype=torch.float32),
                conv_q=torch.zeros(B, D, state_len) if state_len > 0 else None,
                conv_k=torch.zeros(B, D, state_len) if state_len > 0 else None,
                conv_v=torch.zeros(B, D, state_len) if state_len > 0 else None,
            )
            outs = [dn(x[:, :prefill_len], delta_cache=ds)]
            for t in range(prefill_len, T):
                outs.append(dn(x[:, t : t + 1], delta_cache=ds))
            cached = torch.cat(outs, dim=1)

        torch.testing.assert_close(cached, full, atol=1e-4, rtol=1e-4)

    def test_chunked_prefill_across_chunk_and_conv_boundaries(self):
        B, D, H = 2, 32, 4
        chunks = [2, 9, 1, 10, 3]  # crosses conv_kernel=4 and chunk_size=8 multiple times
        T = sum(chunks)
        dn = GatedDeltaNet(D, H, gate_rank=8, chunk_size=8, conv_kernel=4).eval()
        x = torch.randn(B, T, D)

        with torch.no_grad():
            full = dn(x)
            ds = DeltaNetState(
                S=torch.zeros(B, H, D // H, D // H, dtype=torch.float32),
                conv_q=torch.zeros(B, D, 3),
                conv_k=torch.zeros(B, D, 3),
                conv_v=torch.zeros(B, D, 3),
            )
            outs = []
            pos = 0
            for c in chunks:
                outs.append(dn(x[:, pos : pos + c], delta_cache=ds))
                pos += c
            cached = torch.cat(outs, dim=1)

        torch.testing.assert_close(cached, full, atol=1e-4, rtol=1e-4)


# ======================================================================
# 3. Full Hybrid Model Cache Equivalence
# ======================================================================
class TestModelCache:
    @pytest.mark.parametrize("prefill_len", [1, 4, 11, 16])
    @pytest.mark.parametrize("mlp_type", ["swiglu", "relu_sq"])
    def test_full_model_cached_matches_uncached(self, prefill_len, mlp_type):
        cfg = tiny_config(mlp_type=mlp_type)
        m = Model(cfg).eval()
        B, T = 2, 22
        ids = torch.randint(0, cfg.vocab_size, (B, T))

        with torch.no_grad():
            full_logits, _ = m(ids)

            cache = m.allocate_cache(batch_size=B, max_seq_len=cfg.max_context)
            assert isinstance(cache, KVCache) and isinstance(cache, ModelCache)
            assert cache.memory_bytes() > 0

            prefill_logits, _ = m(ids[:, :prefill_len], cache=cache)
            step_logits = [prefill_logits]
            for t in range(prefill_len, T):
                l_t, _ = m(ids[:, t : t + 1], cache=cache)
                step_logits.append(l_t)
            cached_logits = torch.cat(step_logits, dim=1)

        assert cache.seq_len == T
        torch.testing.assert_close(cached_logits, full_logits, atol=1e-4, rtol=1e-4)

    def test_cache_reset_reuses_buffer_cleanly(self):
        cfg = tiny_config()
        m = Model(cfg).eval()
        x1 = torch.randint(0, cfg.vocab_size, (1, 10))
        x2 = torch.randint(0, cfg.vocab_size, (1, 12))

        with torch.no_grad():
            cache = m.allocate_cache(batch_size=1)
            m(x1, cache=cache)
            assert cache.seq_len == 10

            cache.reset()
            assert cache.seq_len == 0
            out_cached, _ = m(x2[:, :5], cache=cache)
            out_step, _ = m(x2[:, 5:6], cache=cache)
            ref, _ = m(x2[:, :6])

        torch.testing.assert_close(torch.cat([out_cached, out_step], dim=1), ref, atol=1e-4, rtol=1e-4)

    def test_bf16_cached_matches_uncached(self):
        cfg = tiny_config()
        m = Model(cfg).bfloat16().eval()
        ids = torch.randint(0, cfg.vocab_size, (2, 14))

        with torch.no_grad():
            ref, _ = m(ids)
            cache = m.allocate_cache(batch_size=2)
            assert cache.layers[0].attn.k.dtype == torch.bfloat16
            assert cache.layers[0].delta1.S.dtype == torch.float32  # always fp32!
            outs = [m(ids[:, :6], cache=cache)[0]]
            for t in range(6, 14):
                outs.append(m(ids[:, t : t + 1], cache=cache)[0])
            got = torch.cat(outs, dim=1)

        assert got.dtype == torch.bfloat16 and torch.isfinite(got.float()).all()
        torch.testing.assert_close(got.float(), ref.float(), atol=5e-2, rtol=5e-2)

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_cuda_cached_matches_uncached(self):
        cfg = tiny_config(chunk_size_delta=16, max_context=48, max_orig_context=48)
        m = Model(cfg).cuda().eval()
        ids = torch.randint(0, cfg.vocab_size, (2, 25), device="cuda")

        with torch.no_grad():
            ref, _ = m(ids)
            cache = m.allocate_cache(batch_size=2)
            outs = [m(ids[:, :18], cache=cache)[0]]
            for t in range(18, 25):
                outs.append(m(ids[:, t : t + 1], cache=cache)[0])
            got = torch.cat(outs, dim=1)

        torch.testing.assert_close(got, ref, atol=1e-4, rtol=1e-4)


# ======================================================================
# 4. Inference Loading & Autoregressive Generation
# ======================================================================
class TestInference:
    def test_greedy_generate_cached_equals_uncached(self):
        cfg = tiny_config()
        m = Model(cfg).eval()
        prompt = torch.randint(1, cfg.vocab_size, (1, 9))

        seq_cached, stats_c = generate(
            m, prompt, max_new_tokens=12, temperature=0.0, eos_token_id=None, use_cache=True
        )
        seq_uncached, stats_u = generate(
            m, prompt, max_new_tokens=12, temperature=0.0, eos_token_id=None, use_cache=False
        )

        assert seq_cached.shape == (1, 21)
        assert stats_c["generated_tokens"] == 12
        assert stats_u["generated_tokens"] == 12
        assert torch.equal(seq_cached, seq_uncached)

    def test_generate_supports_sampling_and_eos_and_truncation(self):
        cfg = tiny_config(max_context=16, max_orig_context=16, loss_fused_lm=True)
        m = Model(cfg).eval()

        # Sampling with top_k, top_p, repetition_penalty + loss_fused_lm=True
        prompt = torch.randint(1, cfg.vocab_size, (1, 6))
        streamed: list[int] = []
        seq, stats = generate(
            m,
            prompt,
            max_new_tokens=8,
            temperature=0.9,
            top_k=20,
            top_p=0.9,
            repetition_penalty=1.15,
            eos_token_id=None,
            use_cache=True,
            on_token=streamed.append,
        )
        assert seq.shape == (1, 14)
        assert len(streamed) == 8
        assert seq[0, 6:].tolist() == streamed
        assert stats["decode_tok_s"] > 0

        # Prompt longer than max_context is safely truncated to max_context - 1
        long_prompt = torch.randint(1, cfg.vocab_size, (1, 25))
        seq_long, stats_long = generate(
            m, long_prompt, max_new_tokens=5, temperature=0.0, eos_token_id=None, use_cache=True
        )
        assert stats_long["prompt_tokens"] == cfg.max_context - 1
        assert seq_long.shape == (1, cfg.max_context)

    def test_checkpoint_roundtrip_and_orig_mod_stripping(self, tmp_path: Path):
        cfg = tiny_config(loss_fused_lm=True)
        m = Model(cfg).eval()

        config_path = tmp_path / "config.json"
        config_path.write_text(json.dumps({"model_config": asdict(cfg), "extra": 123}), encoding="utf-8")

        # Simulate a checkpoint whose keys have `_orig_mod.` prefix
        prefixed_sd = {f"_orig_mod.{k}": v for k, v in m.state_dict().items()}
        ckpt_path = tmp_path / "best.pt"
        torch.save({"step": 42, "tokens_seen": 1000, "best_val_loss": 3.5, "model": prefixed_sd}, ckpt_path)

        loaded_cfg = load_model_config(config_path)
        assert loaded_cfg.loss_fused_lm is False

        loaded_model, _, meta = load_model_from_checkpoint(
            config_path, ckpt_path, device="cpu", dtype="fp32"
        )
        assert meta["step"] == 42
        assert meta["best_val_loss"] == 3.5

        x = torch.randint(0, cfg.vocab_size, (1, 8))
        with torch.no_grad():
            ref_logits = m.lm_head(m(x))
            got_logits, _ = loaded_model(x)
        torch.testing.assert_close(got_logits, ref_logits)

    def test_real_medium_checkpoint_if_present(self):
        ckpt_dir = Path("checkpoints/medium_test")
        config_path = ckpt_dir / "config.json"
        ckpt_path = ckpt_dir / "best.pt"
        if not (config_path.exists() and ckpt_path.exists()):
            pytest.skip("checkpoints/medium_test not present")

        model, cfg, meta = load_model_from_checkpoint(
            config_path, ckpt_path, device="cpu", dtype="fp32"
        )
        assert cfg.vocab_size == 49152
        assert meta["step"] == 6000

        prompt = torch.tensor([[100, 200, 300, 400, 500]], dtype=torch.long)
        seq_c, _ = generate(model, prompt, max_new_tokens=6, temperature=0.0, eos_token_id=None, use_cache=True)
        seq_u, _ = generate(model, prompt, max_new_tokens=6, temperature=0.0, eos_token_id=None, use_cache=False)
        assert torch.equal(seq_c, seq_u)
