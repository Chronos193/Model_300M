import math

import torch
import torch.nn.functional as F
from torch import nn

from .cache import ModelCache
from .config import ModelConfig
from .layer_new import Layer, MultiHeadAttenResRouter
from .norm import ZeroCenteredRMSNorm


class Model(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config

        self.embed_tokens = nn.Embedding(config.vocab_size, config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        if config.tie_embeddings:
            self.lm_head.weight = self.embed_tokens.weight  # tying weights

        self.final_router = MultiHeadAttenResRouter(
            config.d_model, config.nheads_router
        )
        self.nheads_router = config.nheads_router
        layer_list = []
        for i in range(config.num_blocks):
            layer_list.append(
                Layer(
                    config.d_model,
                    config.num_q_heads,
                    config.num_kv_heads,
                    config.max_context,
                    config.max_orig_context,
                    config.rope_frac,
                    config.num_heads_delta,
                    config.gate_rank_delta,
                    config.chunk_size_delta,
                    config.ff_frac,
                    config.mlp_type,
                    config.nheads_router,
                    config.conv_kernel_delta,
                )
            )

        self.layers = nn.ModuleList(layer_list)
        self.final_norm = ZeroCenteredRMSNorm(normalized_shape=config.d_model)
        self.rms_norm = nn.RMSNorm(
            normalized_shape=(config.d_model // self.nheads_router),
            eps=1e-6,
            elementwise_affine=False,
        )

        self.apply(self._init_weights)

        residual_std = 0.02 / math.sqrt(config.sublayers_per_block)
        for name, param in self.named_parameters():
            # Replace with whatever attribute names you used for your output linears in GDN, Attn, and MLP
            if name.endswith(("W_o.weight", "W_out.weight", "W_down.weight")):
                nn.init.normal_(param, mean=0.0, std=residual_std)

    def _init_weights(self, module: nn.Module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

        if isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def allocate_cache(
        self,
        batch_size: int = 1,
        max_seq_len: int | None = None,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> ModelCache:
        """Allocate a hybrid Attention KV + Gated DeltaNet cache matching this model."""
        dev = self.embed_tokens.weight.device if device is None else device
        dt = self.embed_tokens.weight.dtype if dtype is None else dtype
        return ModelCache.allocate(
            self.config,
            batch_size=batch_size,
            max_seq_len=max_seq_len,
            device=dev,
            dtype=dt,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
        cache: ModelCache | None = None,
    ):
        b0 = self.embed_tokens(input_ids)
        (B, T, D) = b0.shape
        d = D // self.nheads_router
        blocks = [b0]
        cached_keys = [self.rms_norm(b0.view(B, T, self.nheads_router, d).float())]

        for i, layer in enumerate(self.layers):
            layer_cache = cache.layers[i] if cache is not None else None
            b_next = layer(blocks, cached_keys, cache=layer_cache)
            blocks = blocks + [b_next]
            cached_keys = cached_keys + [
                self.rms_norm(b_next.view(B, T, self.nheads_router, d).float())
            ]

        h = self.final_router(blocks, cached_keys=cached_keys)

        h = self.final_norm(h)

        if self.config.loss_fused_lm:
            return h

        else:
            logits = self.lm_head(h)
            V = logits.size(-1)

            if targets is not None:
                loss = F.cross_entropy(
                    logits.float().view(-1, V), targets.view(-1), ignore_index=-100
                )
                return (logits, loss)
            else:
                return (logits, None)
