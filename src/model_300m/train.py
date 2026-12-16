import argparse
from contextlib import nullcontext

import torch
from liger_kernel.transformers import LigerFusedLinearCrossEntropyLoss
from torch.profiler import ProfilerActivity, profile, schedule

from .config import ModelConfig, medium_config, medium_high_config, small_config
from .model import Model
from .training_config import TrainingConfig

parser = argparse.ArgumentParser(
    description="To Parse the CLA for running the full model."
)

parser.add_argument(
    "--device", type=str, default="cuda", help="Selects Device for the run"
)
parser.add_argument(
    "--mode", type=str, default="None", help="Which profiling mode should main run in."
)
parser.add_argument(
    "--model", type=str, default="non-compiled", help="Which model should main run."
)
parser.add_argument(
    "--config",
    type=str,
    default="small",
    help="Wheather the model is small, medium or full one.",
)
parser.add_argument(
    "--loss",
    type=str,
    default="fused",
    help="Wheather to use fused linear loss or not.",
)

args = parser.parse_args()

fused_loss = args.loss == "fused"


def trace_handler(p: profile):
    p.export_chrome_trace(f"model-{args.config}-{args.loss}.json")
    if args.mode == "pprofile":
        print(p.key_averages().table(sort_by="self_device_time_total", row_limit=35))


prof_ctx = (
    profile(
        activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
        on_trace_ready=trace_handler,
        record_shapes=True,
        schedule=schedule(wait=2, warmup=3, active=5, repeat=1),
    )
    if args.mode == "profile" or args.mode == "pprofile"
    else nullcontext(None)
)


def train():
    device = "cuda" if torch.cuda.is_available() and (args.device == "cuda") else "cpu"

    if args.mode == "mem":
        torch.cuda.memory._record_memory_history(max_entries=1000000)

    try:
        if args.config == "small":
            cfg = small_config(loss_fused_lm=fused_loss)
        elif args.config == "medium":
            cfg = medium_config(loss_fused_lm=fused_loss)
        elif args.config == "medium_high":
            cfg = medium_high_config(loss_fused_lm=fused_loss)
        else:
            cfg = ModelConfig(loss_fused_lm=fused_loss)

        tcfg = TrainingConfig()

        dummy_data = torch.randint(
            0, cfg.vocab_size, (tcfg.batch_size, cfg.max_context), device=device
        )
        dummy_input = dummy_data[:, :-1].contiguous()
        dummy_output = dummy_data[:, 1:].contiguous()

        model = Model(cfg).to(device)
        if args.model == "compiled":
            model = torch.compile(model, fullgraph=True, mode="reduce-overhead")

        if tcfg.list_params:
            # Unique trainable parameters (automatically avoids double-counting tied lm_head)
            trainable_params = sum(
                p.numel() for p in model.parameters() if p.requires_grad
            )

            # Non-embedding parameters (useful for Chinchilla scaling laws)
            non_embed_params = trainable_params - model.embed_tokens.weight.numel()

            print(f"Unique Trainable: {trainable_params / 1e6:.2f}M")
            print(f"Non-Embedding:    {non_embed_params / 1e6:.2f}M")

        muon_params = []
        adamw_params = []

        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if (
                p.ndim == 2
                and "embed_tokens" not in name
                and "lm_head" not in name
                and "dt_bias" not in name
            ):
                muon_params.append(p)
            else:
                adamw_params.append(p)

        optim_muon = torch.optim.Muon(
            muon_params,
            lr=tcfg.learning_rate,
            weight_decay=tcfg.weight_decay,
            momentum=0.95,
            adjust_lr_fn="match_rms_adamw",
        )
        optim_adamw = torch.optim.AdamW(
            adamw_params,
            lr=tcfg.learning_rate,
            betas=(0.9, 0.95),
            weight_decay=0.0,  # keeps 1D norms, router queries, A_log, dt_bias, and embeddings undecayed
            fused=True,  # single fused CUDA kernel for AdamW -> cleaner profiler traces
        )
        optim_muon.step = torch.compile(optim_muon.step)
        optimizers = [optim_muon, optim_adamw]
        loss_fn = LigerFusedLinearCrossEntropyLoss(ignore_index=-100)

        with prof_ctx as prof:
            for i in range(tcfg.training_steps):
                for opt in optimizers:
                    opt.zero_grad(set_to_none=True)

                with torch.amp.autocast(
                    device_type=device,
                    dtype=torch.bfloat16,
                    enabled=True,
                    cache_enabled=True,
                ):
                    if cfg.loss_fused_lm:
                        h = model(dummy_input, dummy_output)
                        loss = loss_fn(
                            model.lm_head.weight,
                            h.reshape(-1, h.size(-1)),
                            dummy_output.reshape(-1),
                        )
                    else:
                        _, loss = model(dummy_input, dummy_output)

                loss.backward()

                for opt in optimizers:
                    opt.step()

                if i % tcfg.log_interval == 0:
                    print(f"Steps : {i} | Loss : {loss}")

                if args.mode == "profile" or args.mode == "pprofile":
                    prof.step()  # type:ignore

    finally:
        if args.mode == "mem":
            torch.cuda.memory._dump_snapshot(f"model-{args.config}-{args.loss}.pickle")
            torch.cuda.memory._record_memory_history(enabled=None)


if __name__ == "__main__":
    train()
