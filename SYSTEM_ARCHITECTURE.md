# System Architecture

## High-level component diagram

```mermaid
flowchart TB
    subgraph Input
        X["Input hidden states<br/>(batch, seq_len, embed_dim)"]
    end

    subgraph Projection["Projection Layer (cuBLAS-backed, unfused — see RESEARCH_GAPS.md Gap rationale in README)"]
        QKV["QKVProjection (nn.Linear)"]
    end

    subgraph Autotune["Autotuning Layer (novelty)"]
        Probe["GPU capability probe<br/>(shared mem / SM, SM count, compute capability)"]
        Search["Config search<br/>(BLOCK_M, BLOCK_N, num_warps, num_stages)"]
        Cache["Config cache<br/>(JSON, keyed by GPU + shape + dtype)"]
        Probe --> Search --> Cache
    end

    subgraph Kernels["Fused Attention Kernel Variants"]
        Dense["Dense fused kernel (fp16)<br/>triton_fused_attention.py"]
        INT8["Quantized fused kernel (INT8 QK^T)<br/>triton_fused_attention_int8.py"]
        Sparse["Sparse fused kernel (local window + global tokens)<br/>triton_fused_attention_sparse.py"]
        CudaRef["Hand-written CUDA reference kernel<br/>cuda_ext/"]
        Decode["Decode fused-QKV kernel (batch=1)<br/>triton_fused_attention_qkv.py"]
    end

    subgraph Eval["Evaluation Layer"]
        Correctness["Correctness tests vs SDPA<br/>tests/test_correctness.py"]
        Bench["Latency / TFLOPS / memory benchmark<br/>benchmark.py"]
        Ablation["Full ablation matrix<br/>ablation_study.py"]
        Report["Results CSV + plots"]
    end

    X --> QKV --> Kernels
    Cache -.supplies tile config.-> Kernels
    Kernels --> Correctness --> Bench --> Ablation --> Report
```

## Data flow, end to end

1. Input hidden states are projected to Q, K, V via a standard dense GEMM
   (cuBLAS through `torch.nn.Linear`). This step is deliberately outside the
   fused kernel — see `RESEARCH_GAPS.md` for why.
2. Before any kernel runs, the **autotuner** checks its cache for a known-good
   tile configuration for this (GPU, seq_len bucket, head_dim, dtype). If none
   exists, it probes the GPU's shared-memory budget, enumerates only the
   configurations that fit, times each one, and caches the winner.
3. Depending on the workload, one of four kernel variants runs:
   - **Dense** (default; matches FlashAttention-style exact attention)
   - **INT8** (throughput-oriented inference path)
   - **Sparse** (long-context path, trades some accuracy for less compute)
   - **Decode fused-QKV** (batch=1 decode path; fuses the projection, which is
     only worth fusing in this regime — see README "Design decision" and
     `RESEARCH_GAPS.md` Gap 5)
4. Every kernel variant is checked for correctness against
   `scaled_dot_product_attention` before any performance numbers are trusted.
5. `benchmark.py` produces the headline numbers at two granularities (the
   end-to-end attention block, and the per-kernel attention core);
   `ablation_study.py` produces the full grid (kernel variant × sequence length,
   plus a decode-mode sweep) that the report/paper draws its plots from.

## File → responsibility map

| File | Responsibility |
|---|---|
| `baseline_attention.py` | Ground-truth reference + QKV projection module |
| `cpu_reference.py` | NumPy implementations of every variant (no-torch fallback) |
| `masks.py` | Sparsity keep-mask definitions (single source of truth) |
| `triton_fused_attention.py` | Primary dense fused kernel (forward pass) |
| `triton_fused_attention_int8.py` | INT8-quantized fused kernel (Gap 4) |
| `triton_fused_attention_sparse.py` | Local-window + global-token sparse fused kernel (Gap 3) |
| `triton_fused_attention_qkv.py` | Decode fused-QKV kernel (Gap 5): fuses QKV projection with attention at batch=1/seq=1 |
| `autotuner.py` | Hardware-aware tile-size search + cache (Gaps 1 & 2) |
| `cuda_ext/` | Hand-written CUDA C++ reference implementation + build script + lazy loader |
| `benchmark.py` | Headline latency/TFLOPS/memory comparison |
| `ablation_study.py` | Full ablation grid → CSV for the report |
| `plot_results.py` | CSV → `plots/*.png` figures for the report |
| `run_all.py` | One-command end-to-end pipeline with per-stage pass/skip reporting |
| `tests/test_correctness.py` | Numerical correctness gate (CPU pre-flight + GPU kernels) |
| `README.md` | How to build/run |
| `RESEARCH_GAPS.md` | Gap → contribution mapping (use this for your report's "Related Work" / "Motivation" section) |
| `PROJECT_PLAN.md` | Milestones, roles, timeline |

## Non-goals (state these explicitly in your report so scope is clear)

- No backward pass / training support — forward-pass inference only.
- No claim of beating FlashAttention-3 on Hopper hardware — out of scope and
  not falsifiable without that hardware.
- The sparse kernel is a research prototype: it is correctness-tested against
  a masked-reference implementation, not against a published sparse-attention
  library, so treat its numbers as directional, not definitive.
