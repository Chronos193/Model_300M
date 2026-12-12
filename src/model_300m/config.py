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
