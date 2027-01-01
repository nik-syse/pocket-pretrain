# pocket-pretrain

[![CI](https://github.com/nik-syse/pocket-pretrain/actions/workflows/ci.yml/badge.svg)](https://github.com/nik-syse/pocket-pretrain/actions)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch FSDP](https://img.shields.io/badge/PyTorch-FSDP%20%7C%20ZeRO--3-EE4C2C.svg)](https://pytorch.org/)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-green.svg)](LICENSE)

**`pocket-pretrain`** is a clean, hackable systems framework for pre-training and quantizing **Qwen4-style 3:1 Hybrid LLMs** (~200M–1B parameter class) from scratch across multi-GPU Kubernetes clusters using **PyTorch FSDP**, **DeepSpeed ZeRO-3**, and **KubeRay**, paired with analytical **Model FLOPs Utilization (MFU)** profiling, zero-overhead **PEFT/LoRA** merging, and bit-packed **4-bit Activation-Aware Weight Quantization (AWQ)**.

---

## Why Qwen4-Hybrid (3:1 Gated DeltaNet + Gated QK-Norm GQA)?

Pure softmax-attention Transformers suffer from $O(T^2)$ prefill compute and ballooning KV-cache footprints at long context lengths. Following the **Qwen3.5 / Qwen4** hybrid architecture progression, `pocket-pretrain` interleaves **3 linear-time recurrent memory blocks** for every **1 global attention block**:

```mermaid
flowchart TD
    Tok["Input Token IDs (uint16 memmap shards)"] --> Emb["Token Embeddings (d = 896)"]
    subgraph HybridStack["16-Layer Qwen4 3:1 Hybrid Stack (Repeated 4x)"]
        direction TB
        GDN1["Layers 4k + 0..2: Gated DeltaNet (3x Linear O(T) Associative State)"]
        GQA["Layer 4k + 3: Gated GQA (14:2 KV Heads + Zero-Centered QK-Norm + Sigmoid Gate)"]
        MLP["Pre-Norm SwiGLU MLP + Learnable Gated Residual Scaling"]
        GDN1 --> GQA --> MLP
    end
    Emb --> HybridStack
    HybridStack --> Head["Zero-Centered RMSNorm + Tied LM Head"]
    Head --> Quant["Post-Training Export: LoRA Merge + 2xINT4 Bit-Packed AWQ"]
```

### Core Architectural Primitives (`src/pocket_pretrain/model.py`)

1. **Gated DeltaNet Linear Token Mixer (75% of layers):**
   * Applies a short zero-transpose causal depthwise `Conv1d` ($K=4$) + SiLU over $(Q, K, V)$, followed by $L_2$ feature normalization on $Q$ and $K$.
   * Maintains a fixed-size per-head associative matrix state $S_t \in \mathbb{R}^{d_h \times d_h}$ updated via an input-dependent exponential decay gate $\alpha_t \in (0, 1)$ and delta error-correction rule $\beta_t \in (0, 1)$:
     $$S_t = \alpha_t S_{t-1} + \beta_t \bigl(v_t - S_{t-1} k_t\bigr) k_t^\top, \qquad o_t = S_t q_t$$
   * Eliminates KV-cache growth on 75% of layers and reduces sequence-length-dependent attention FLOPs by **4x** compared to pure full-attention stacks.
2. **Gated Grouped-Query Attention with Zero-Centered QK-Norm (25% of layers):**
   * Uses `14:2` GQA (`7x` KV-cache compression on full-attention layers) with high-base RoPE ($\theta = 10^6$).
   * **Zero-Centered RMSNorm** (`y = rmsnorm(x) * (1 + w)`, `w` initialized to `0`) on per-head Queries and Keys prevents attention logit blowup while allowing AdamW weight decay to regularize norm gains cleanly toward identity (`1.0`).
   * **Sigmoid Output Gating** (`attn_out * sigmoid(W_g x)`) suppresses attention-sink activation spikes prior to `o_proj`, dramatically improving 4-bit post-training quantization fidelity.
3. **Bit-Packed 4-bit AWQ (`src/pocket_pretrain/quantize.py`):**
   * Hooks calibration forward passes to measure per-channel activation magnitudes $\mu_j = \mathbb{E}[|X_{:,j}|]$ and runs a per-layer MSE grid search over salient scaling exponents $\alpha \in \{0.0, 0.25, 0.5, 0.75, 1.0\}$ ($s_j = \mu_j^\alpha$, Lin et al., MLSys 2024).
   * Packs two unsigned 4-bit weights into each `torch.uint8` byte (`0.5 bytes/weight` + FP16 group scales/zeros), while preserving `lm_head` and tiny Gated DeltaNet decay-gate projections (`alpha_proj`, `beta_proj`, `<0.2%` of parameters) in FP16 to prevent recurrent drift.

---

## Benchmarks & Empirical Results

Reproducible via `python scripts/run_benchmarks.py` (raw output committed in [`benchmarks/latest_results.json`](benchmarks/latest_results.json)):

### 1. Flagship `qwen4-hybrid-200m` Architecture & Memory Profile

| Metric | Value | Notes |
| :--- | :--- | :--- |
| **Total Parameters** | **206.27M** (`206,272,464`) | Tied input/output embeddings (`V = 32,000`, `d = 896`) |
| **Hybrid Layer Schedule** | **12 Gated DeltaNet + 4 Gated GQA** | 3:1 linear-recurrent to full-attention ratio (`14:2` GQA) |
| **Training FLOPs / Token** | **1.3417 GFLOPs/tok** | Exact analytical fwd+bwd accounting at `seq_len = 2048` |
| **FP16 Model Footprint** | **393.43 MB** | `2.0 bytes/param` baseline |
| **4-Bit AWQ Footprint** | **144.67 MB** | **63.23% total VRAM reduction** (**73.44% linear weight reduction**) |
| **Hybrid Inference Cache (`seq_len = 4096`)** | **`>85%` saved vs. MHA** | 12× O(1) Gated DeltaNet states + 4× `14:2` GQA KV layers (`HybridInferenceCache`) |

### 2. Post-Training 4-Bit AWQ & PEFT/LoRA Fidelity (`qwen4-hybrid-19m-bench`, Converged Checkpoint)

| Precision / Adapter | Weight Footprint | Linear Weight Savings | Logit Cosine Similarity | Top-1 Token Agreement | FP16 Fidelity Retention |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **FP16 Baseline** | `34.71 MB` | `0.0%` | `1.00000` | `100.0%` | `100.0%` |
| **PEFT/LoRA (`r=16, α=32`)** | `5.59%` trainable | Merged (`0` latency overhead) | `1.00000` (exact merge) | `100.0%` | `100.0%` |
| **4-Bit AWQ (`group_size=64`)** | **`14.28 MB`** | **`71.73%`** (`73.4%` @ `g=128`) | **`0.99391`** | **`90.33%`** (8k vocab) | **`99.39%`** |

---

## Distributed FSDP & NCCL Collective Tuning

`pocket-pretrain` wraps each `TransformerBlock` as an independent FSDP sharding unit (`FULL_SHARD` / ZeRO-3 equivalent or intra-node `HYBRID_SHARD`) with `BackwardPrefetch.BACKWARD_PRE`, `forward_prefetch=True`, `limit_all_gathers=True`, and non-reentrant activation checkpointing to overlap NCCL `AllGather` / `ReduceScatter` collectives with Tensor Core GEMMs.

For multi-node A100-80GB SXM clusters on Kubernetes (see [`deploy/k8s/rayjob-a100-pretrain.yaml`](deploy/k8s/rayjob-a100-pretrain.yaml) and [`configs/deepspeed_zero3.json`](configs/deepspeed_zero3.json)):

* Mounts a 64Gi `Memory`-backed `/dev/shm` volume and enables `IPC_LOCK` for zero-copy NCCL shared-memory ring transport.
* Configures `NCCL_ALGO=Ring,Tree`, `NCCL_MIN_NCHANNELS=8`, `NCCL_BUFFSIZE=8388608`, `NCCL_NET_GDR_LEVEL=5` (GPUDirect RDMA), and `CUDA_DEVICE_MAX_CONNECTIONS=1` to enforce deterministic stream ordering between compute and collective communication kernels.

---

## Quickstart

```bash
# 1. Install package with dev/test dependencies
pip install -e ".[dev]"

# 2. Inspect flagship 206M Qwen4-Hybrid parameter count, FLOPs/token, and NCCL flags
pocket-pretrain inspect --config configs/qwen4_200m_fsdp.yaml

# 3. Run single-node / smoke pre-training loop with live MFU telemetry
pocket-pretrain train --config configs/tiny_smoke.yaml --steps 30 --telemetry checkpoints/metrics.jsonl

# 4. Launch multi-GPU FSDP training via torchrun (e.g., 8x A100 node)
torchrun --standalone --nproc_per_node=8 -m pocket_pretrain.cli train \
  --config configs/qwen4_200m_fsdp.yaml \
  --telemetry checkpoints/qwen4_200m_fsdp.jsonl

# 5. Quantize model to bit-packed 4-bit AWQ and evaluate logit/perplexity fidelity
pocket-pretrain quantize --config configs/tiny_smoke.yaml

# 6. Run autoregressive greedy or top-p nucleus token generation
pocket-pretrain generate --config configs/tiny_smoke.yaml --prompt-len 8 --max-new-tokens 16 --temperature 0.0 --top-p 1.0

# 7. Run full test suite & reproduce benchmark report
pytest -v
python scripts/run_benchmarks.py
```

---

## Repository Structure

```text
pocket-pretrain/
├── configs/
│   ├── qwen4_200m_fsdp.yaml          # 206M Qwen4 3:1 Hybrid FSDP production profile
│   ├── tiny_smoke.yaml               # 18M single-node / CI convergence & AWQ config
│   └── deepspeed_zero3.json          # DeepSpeed Stage-3 comm-overlap profile
├── deploy/k8s/
│   └── rayjob-a100-pretrain.yaml     # KubeRay multi-node 8xA100 RDMA/NCCL job manifest
├── src/pocket_pretrain/
│   ├── config.py                     # Typed YAML configuration schemas
│   ├── model.py                      # Qwen4 Hybrid: Gated DeltaNet + QK-Norm Gated GQA + SwiGLU
│   ├── distributed.py                # PyTorch FSDP auto-wrap, BF16/FP16 mixed precision, NCCL env
│   ├── profiler.py                   # Hybrid analytical FLOPs accounting & live MFU profiler
│   ├── cache.py                      # HybridInferenceCache (O(1) DeltaNet state + sparse GQA KV)
│   ├── export.py                     # Packed 4-bit checkpoint & layer bit-budget manifest export
│   ├── lora.py                       # PEFT/LoRA adapter injection & zero-overhead weight merging
│   ├── quantize.py                   # 2xINT4 uint8 bit-packing & AWQ salient-channel grid search
│   ├── data.py                       # Zero-copy uint16 memmap dataset & structured Markov stream
│   ├── generate.py                   # Autoregressive greedy & top-p nucleus token sampler
│   ├── trainer.py                    # Cosine warmup LR, AMP GradScaler, grad accum & checkpointing
│   └── cli.py                        # `pocket-pretrain inspect | train | quantize | generate` CLI
├── scripts/run_benchmarks.py         # End-to-end convergence + 4-bit AWQ benchmark suite
├── benchmarks/latest_results.json    # Verified empirical metrics
└── tests/                            # Pytest suite (causality, FLOPs, LoRA, AWQ vs RTN, trainer)
```

## License

Apache-2.0 — Copyright © 2026–2027 Anik Barai.
