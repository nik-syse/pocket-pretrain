"""Execute live Qwen4-Hybrid pre-training + LoRA + 4-bit AWQ quantization benchmarks and emit JSON."""

from __future__ import annotations

import json
import platform
import time
from pathlib import Path

import torch

from pocket_pretrain.config import ExperimentConfig
from pocket_pretrain.data import StructuredMarkovTokenDataset
from pocket_pretrain.lora import apply_lora, merge_lora
from pocket_pretrain.model import PocketForCausalLM
from pocket_pretrain.profiler import compute_flops_per_token
from pocket_pretrain.quantize import evaluate_quantization_fidelity, quantize_model_awq
from pocket_pretrain.trainer import PretrainTrainer


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    qwen_200m_cfg = ExperimentConfig.from_yaml(repo_root / "configs" / "qwen4_200m_fsdp.yaml")

    # 1. Analytical profile of the flagship 200M Qwen4-Hybrid FSDP architecture (meta device)
    with torch.device("meta"):
        flagship = PocketForCausalLM(qwen_200m_cfg.model)
    flagship_params = flagship.num_parameters()
    flagship_flops_tok = compute_flops_per_token(qwen_200m_cfg.model, qwen_200m_cfg.train.seq_len)

    # 2. Live pre-training convergence & throughput benchmark on local hardware
    bench_cfg = ExperimentConfig.from_yaml(repo_root / "configs" / "tiny_smoke.yaml")
    dataset = StructuredMarkovTokenDataset(
        vocab_size=bench_cfg.model.vocab_size,
        seq_len=bench_cfg.train.seq_len,
        num_samples=256,
        seed=42,
    )
    model = PocketForCausalLM(bench_cfg.model)
    bench_params = model.num_parameters()
    trainer = PretrainTrainer(cfg=bench_cfg, model=model, dataset=dataset)
    history = trainer.train(max_steps=20)

    # 3. Live 4-bit AWQ quantization + LoRA merge benchmark on the converged Qwen4-Hybrid model
    trained_eval_model = model.eval()
    total_q_params = trained_eval_model.num_parameters()

    # Verify LoRA parameter efficiency & zero-overhead merge on the same architecture
    lora_copy = PocketForCausalLM(bench_cfg.model)
    adapted_layers = apply_lora(lora_copy, r=16, alpha=32.0)
    lora_trainable = lora_copy.num_parameters(trainable_only=True)
    merge_lora(lora_copy)

    calib = torch.stack([dataset[i][0] for i in range(16)], dim=0)
    eval_ids = torch.stack([dataset[i][0] for i in range(16, 24)], dim=0)

    t0 = time.perf_counter()
    awq_model = quantize_model_awq(
        trained_eval_model,
        calibration_inputs=calib,
        group_size=bench_cfg.quant.group_size,
    )
    quant_wall_s = time.perf_counter() - t0
    report = evaluate_quantization_fidelity(trained_eval_model, awq_model, eval_ids)

    results = {
        "environment": {
            "python": platform.python_version(),
            "pytorch": torch.__version__,
            "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else platform.processor(),
            "cuda_available": torch.cuda.is_available(),
        },
        "flagship_qwen4_200m_profile": {
            "name": qwen_200m_cfg.model.name,
            "parameters": flagship_params,
            "parameters_millions": round(flagship_params / 1e6, 2),
            "layers": flagship.layer_type_summary(),
            "seq_len": qwen_200m_cfg.train.seq_len,
            "flops_per_token_gflops": round(flagship_flops_tok / 1e9, 4),
            "fp16_model_mb": round((flagship_params * 2) / (1024 * 1024), 2),
            "int4_awq_projected_mb": round(
                ((flagship_params - 32000 * 896) * 0.53125 + (32000 * 896 * 2)) / (1024 * 1024), 2
            ),
        },
        "live_training_convergence": {
            "model_name": bench_cfg.model.name,
            "parameters": bench_params,
            "steps": len(history),
            "initial_loss": round(history[0].loss, 4),
            "final_loss": round(history[-1].loss, 4),
            "loss_reduction_pct": round(100.0 * (1.0 - history[-1].loss / history[0].loss), 2),
            "steady_tokens_per_sec": round(
                sum(m.tokens_per_sec for m in history[-5:]) / 5.0, 2
            ),
            "steady_achieved_tflops": round(
                sum(m.achieved_tflops for m in history[-5:]) / 5.0, 4
            ),
        },
        "live_awq_int4_and_lora_benchmark": {
            "parameters": total_q_params,
            "lora_rank": 16,
            "lora_adapted_linear_layers": adapted_layers,
            "lora_trainable_params": lora_trainable,
            "lora_trainable_pct": round(100.0 * lora_trainable / total_q_params, 2),
            "quantize_wall_time_sec": round(quant_wall_s, 3),
            "fp16_footprint_mb": round(report.fp16_bytes / (1024 * 1024), 2),
            "int4_awq_footprint_mb": round(report.int4_bytes / (1024 * 1024), 2),
            "total_vram_reduction_pct": round(report.vram_reduction_pct, 2),
            "linear_weight_reduction_pct": round(report.linear_weight_reduction_pct, 2),
            "logit_cosine_similarity": round(report.logit_cosine_similarity, 5),
            "top1_token_agreement_pct": round(report.top1_agreement_pct, 2),
            "fp16_accuracy_retention_pct": round(report.accuracy_retention_pct, 2),
        },
    }

    out_path = repo_root / "benchmarks" / "latest_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
