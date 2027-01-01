"""Command-line interface for pocket-pretrain inspection, FSDP training, and 4-bit AWQ quantization."""

from __future__ import annotations

import argparse
import json

import torch

from pocket_pretrain.config import ExperimentConfig
from pocket_pretrain.data import StructuredMarkovTokenDataset
from pocket_pretrain.distributed import cleanup_distributed, init_distributed, recommended_nccl_env
from pocket_pretrain.generate import generate_tokens
from pocket_pretrain.model import PocketForCausalLM
from pocket_pretrain.profiler import compute_flops_per_token
from pocket_pretrain.quantize import evaluate_quantization_fidelity, quantize_model_awq
from pocket_pretrain.trainer import PretrainTrainer


def cmd_inspect(args: argparse.Namespace) -> None:
    cfg = ExperimentConfig.from_yaml(args.config)
    with torch.device("meta"):
        model = PocketForCausalLM(cfg.model)
    total_params = model.num_parameters()

    flops_per_tok = compute_flops_per_token(cfg.model, cfg.train.seq_len)
    layer_summary = model.layer_type_summary()
    summary = {
        "model_name": cfg.model.name,
        "architecture": cfg.model.arch,
        "parameters": total_params,
        "parameters_millions": round(total_params / 1e6, 2),
        "layers": cfg.model.n_layers,
        "hybrid_stack": layer_summary,
        "dim": cfg.model.dim,
        "n_heads": cfg.model.n_heads,
        "n_kv_heads": cfg.model.n_kv_heads,
        "gqa_ratio": f"{cfg.model.n_heads}:{cfg.model.n_kv_heads}",
        "qk_norm": "ZeroCenteredRMSNorm" if cfg.model.use_qk_norm else "disabled",
        "intermediate_size": cfg.model.intermediate_size,
        "seq_len": cfg.train.seq_len,
        "flops_per_token_gflops": round(flops_per_tok / 1e9, 4),
        "fp16_weights_mb": round((total_params * 2) / (1024 * 1024), 2),
        "int4_awq_est_mb": round((total_params * 0.53125) / (1024 * 1024), 2),
        "recommended_nccl_env": recommended_nccl_env(),
    }
    print(json.dumps(summary, indent=2))


def cmd_train(args: argparse.Namespace) -> None:
    cfg = ExperimentConfig.from_yaml(args.config)
    ctx = init_distributed()
    try:
        dataset = StructuredMarkovTokenDataset(
            vocab_size=cfg.model.vocab_size,
            seq_len=cfg.train.seq_len,
            num_samples=max(256, cfg.train.micro_batch_size * cfg.train.grad_accum_steps * 8),
            seed=cfg.train.seed,
        )
        model = PocketForCausalLM(cfg.model)
        trainer = PretrainTrainer(cfg=cfg, model=model, dataset=dataset, ctx=ctx)
        steps = args.steps if args.steps is not None else cfg.train.max_steps
        history = trainer.train(max_steps=steps, telemetry_path=args.telemetry)
        if ctx.is_primary and history:
            first, last = history[0], history[-1]
            print(
                f"Completed {len(history)} steps | loss: {first.loss:.4f} -> {last.loss:.4f} | "
                f"tok/s: {last.tokens_per_sec:,.1f} | achieved TFLOP/s: {last.achieved_tflops:.2f} | "
                f"MFU: {last.mfu_pct:.2f}%"
            )
    finally:
        cleanup_distributed()


def cmd_quantize(args: argparse.Namespace) -> None:
    cfg = ExperimentConfig.from_yaml(args.config)
    torch.manual_seed(cfg.train.seed)
    model = PocketForCausalLM(cfg.model).eval()
    calib = torch.randint(0, cfg.model.vocab_size, (cfg.quant.calib_samples, min(128, cfg.train.seq_len)))
    eval_ids = torch.randint(0, cfg.model.vocab_size, (8, min(128, cfg.train.seq_len)))

    q_model = quantize_model_awq(
        model,
        calibration_inputs=calib,
        group_size=cfg.quant.group_size,
    )
    report = evaluate_quantization_fidelity(model, q_model, eval_ids)
    print(json.dumps(report.__dict__, indent=2))


def cmd_generate(args: argparse.Namespace) -> None:
    cfg = ExperimentConfig.from_yaml(args.config)
    torch.manual_seed(cfg.train.seed)
    model = PocketForCausalLM(cfg.model).eval()
    prompt_ids = torch.randint(0, cfg.model.vocab_size, (1, args.prompt_len))
    output_ids = generate_tokens(
        model=model,
        prompt_ids=prompt_ids,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
    )
    print(
        json.dumps(
            {
                "model_name": cfg.model.name,
                "prompt_len": args.prompt_len,
                "max_new_tokens": args.max_new_tokens,
                "temperature": args.temperature,
                "top_p": args.top_p,
                "generated_ids": output_ids[0].tolist(),
            },
            indent=2,
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(prog="pocket-pretrain")
    sub = parser.add_subparsers(dest="command", required=True)

    p_inspect = sub.add_parser("inspect", help="Inspect model parameter count, FLOPs, and NCCL config")
    p_inspect.add_argument("--config", required=True)
    p_inspect.set_defaults(func=cmd_inspect)

    p_train = sub.add_parser("train", help="Run FSDP / single-worker pre-training loop")
    p_train.add_argument("--config", required=True)
    p_train.add_argument("--steps", type=int, default=None)
    p_train.add_argument("--telemetry", default=None)
    p_train.set_defaults(func=cmd_train)

    p_quant = sub.add_parser("quantize", help="Quantize model with 4-bit AWQ and evaluate fidelity")
    p_quant.add_argument("--config", required=True)
    p_quant.set_defaults(func=cmd_quantize)

    p_gen = sub.add_parser(
        "generate", help="Run autoregressive greedy or top-p nucleus token generation"
    )
    p_gen.add_argument("--config", required=True)
    p_gen.add_argument("--prompt-len", type=int, default=8)
    p_gen.add_argument("--max-new-tokens", type=int, default=16)
    p_gen.add_argument("--temperature", type=float, default=0.8)
    p_gen.add_argument("--top-p", type=float, default=0.9)
    p_gen.set_defaults(func=cmd_generate)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
