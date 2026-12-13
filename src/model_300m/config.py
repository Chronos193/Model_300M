from dataclasses import dataclass

@dataclass
class ModelConfig:
    vocab_size:int = 49152
    d_model:int = 1024
    num_blocks:int = 8
    num_q_heads:int = 16
    num_kv_heads:int = 4
    max_context:int = 4096
    max_orig_context:int = 4096
    rope_frac:float = 0.75
    num_heads_delta:int = 8
    gate_rank_delta:int = 64
    chunk_size_delta:int = 64
    conv_kernel_delta:int = 4
    ff_frac:float = 2.5
    mlp_type:str = "swiglu"
    nheads_router:int = 8
    tie_embeddings:bool = True
    sublayers_per_block:int = 6

    def __post_init__(self):
        assert (self.d_model % self.num_q_heads == 0), f"The model dim: {self.d_model} is not divisible by number of q heads: {self.num_q_heads}"
        assert (self.d_model % self.num_kv_heads == 0), f"The model dim: {self.d_model} is not divisible by number of kv heads: {self.num_kv_heads}"
        assert (self.d_model % self.num_heads_delta == 0), f"The model dim: {self.d_model} is not divisible by number of deltanet heads: {self.num_heads_delta}"
        assert (self.d_model % self.nheads_router == 0), f"The model dim: {self.d_model} is not divisible by number of router heads: {self.nheads_router}"
        assert (self.max_context % self.chunk_size_delta == 0), f"The maximum model context: {self.max_context} is not divisible by chunck size of deltanet: {self.chunk_size_delta}"
        assert (self.vocab_size % 128 == 0), f"Vocab Size: {self.vocab_size} should be divisible by 128"

if __name__ == "__main__":
    cfg = ModelConfig()
    print(cfg)


@dataclass
class ModelConfig:
    vocab_size:int = 49152
    d_model:int = 1024
    num_blocks:int = 8
    num_q_heads:int = 16
    num_kv_heads:int = 4
    max_context:int = 4096
    max_orig_context:int = 4096
    rope_frac:float = 0.75
    num_heads_delta:int = 8
    gate_rank_delta:int = 64
    chunk_size_delta:int = 64
    conv_kernel_delta:int = 4
    ff_frac:float = 2.5
    mlp_type:str = "swiglu"
    nheads_router:int = 8
    tie_embeddings:bool = True
    sublayers_per_block:int = 6
    loss_fused_lm:bool = True

    def __post_init__(self):
        assert (self.d_model % self.num_q_heads == 0), f"The model dim: {self.d_model} is not divisible by number of q heads: {self.num_q_heads}"
        assert (self.d_model % self.num_kv_heads == 0), f"The model dim: {self.d_model} is not divisible by number of kv heads: {self.num_kv_heads}"
        assert (self.d_model % self.num_heads_delta == 0), f"The model dim: {self.d_model} is not divisible by number of deltanet heads: {self.num_heads_delta}"
        assert (self.d_model % self.nheads_router == 0), f"The model dim: {self.d_model} is not divisible by number of router heads: {self.nheads_router}"
        assert (self.max_context % self.chunk_size_delta == 0), f"The maximum model context: {self.max_context} is not divisible by chunck size of deltanet: {self.chunk_size_delta}"
        assert (self.vocab_size % 128 == 0), f"Vocab Size: {self.vocab_size} should be divisible by 128"

if __name__ == "__main__":
    cfg = ModelConfig()
    print(cfg)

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
        loss_fused_lm = True,
    )
    kw.update(overrides)
    return ModelConfig(**kw)


def medium_config(**overrides) -> ModelConfig:
    kw = dict(
        vocab_size=16384,       # divisible by 128; big enough to clearly show FLCE savings
        d_model=256,
        num_blocks=2,
        num_q_heads=4,          # head_dim = 64
        num_kv_heads=2,         # 2:1 GQA
        max_context=256,        # divisible by chunk_size_delta (64)
        max_orig_context=256,
        rope_frac=0.75,
        num_heads_delta=4,      # delta head_dim = 64
        gate_rank_delta=16,
        chunk_size_delta=64,
        conv_kernel_delta=4,
        ff_frac=2.0,
        mlp_type="swiglu",
        nheads_router=4,
        tie_embeddings=True,
        sublayers_per_block=6,
        loss_fused_lm = True,
    )
    kw.update(overrides)
    return ModelConfig(**kw)


def medium_high_config(**overrides) -> ModelConfig:
    kw = dict(
        vocab_size=16384,       # divisible by 128
        d_model=384,
        num_blocks=9,
        num_q_heads=6,          # head_dim = 64
        num_kv_heads=2,         # 3:1 GQA
        max_context=512,        # divisible by chunk_size_delta (64)
        max_orig_context=512,
        rope_frac=0.75,
        num_heads_delta=4,      # delta head_dim = 96
        gate_rank_delta=32,
        chunk_size_delta=64,
        conv_kernel_delta=4,
        ff_frac=2.5,
        mlp_type="swiglu",
        nheads_router=4,
        tie_embeddings=True,
        sublayers_per_block=6,
        loss_fused_lm=True,
    )
    kw.update(overrides)
    return ModelConfig(**kw)
