# PROJECT_REFERENCE.md — Complete Project Reference

> One document that explains **what this project is**, **what it is built
> with**, **how every piece fits together**, and **every factor that goes
> into the design and results** — from the overall architecture down to the
> individual kernel, the tile-config search, and the benchmark methodology.
>
> Read this if you want the whole project in one place. The other markdown
> files (`README.md`, `SYSTEM_ARCHITECTURE.md`, `RESEARCH_GAPS.md`,
> `PROJECT_PLAN.md`) are the originals this document consolidates; nothing
> here contradicts them, it just puts everything in one place.

---

## Table of contents

1. [What the project is](#1-what-the-project-is)
2. [The problem being solved](#2-the-problem-being-solved)
3. [The algorithm (online-softmax fused attention)](#3-the-algorithm-online-softmax-fused-attention)
4. [System architecture](#4-system-architecture)
5. [Complete file map](#5-complete-file-map)
6. [Tools, languages, and dependencies](#6-tools-languages-and-dependencies)
7. [Hardware factors](#7-hardware-factors)
8. [The kernel variants](#8-the-kernel-variants)
9. [The autotuner](#9-the-autotuner)
10. [Evaluation: benchmark and ablation methodology](#10-evaluation-benchmark-and-ablation-methodology)
11. [The end-to-end pipeline](#11-the-end-to-end-pipeline)
12. [Results: what the CSV and plots contain](#12-results-what-the-csv-and-plots-contain)
13. [Mapping to the research gaps (the novelty claim)](#13-mapping-to-the-research-gaps-the-novelty-claim)
14. [Project plan: milestones, roles, timeline](#14-project-plan-milestones-roles-timeline)
15. [Explicit non-goals and honest limitations](#15-explicit-non-goals-and-honest-limitations)
16. [Status: what is verified and what still needs a GPU](#16-status-what-is-verified-and-what-still-needs-a-gpu)
17. [Quick start](#17-quick-start)

---

## 1. What the project is

A from-scratch implementation of **fused, IO-aware attention** ("FlashAttention-
style") for Transformer models, written two ways — in **Triton** and in
**hand-written CUDA C++** — plus **three additional hardware/algorithm-aware
variants** (autotuned dense, INT8-quantized, and sparse), a full **correctness
gate**, and a **benchmark + ablation harness** that produces the evidence
(CSV + plots) a report is written from.

The point is **not** to beat FlashAttention-3 in raw TFLOPS on an H100 — that
is not a credible claim for a course project. The point is:

> an **autotuning, hardware-aware** fused-attention system that adapts its
> **precision and sparsity strategy** to the GPU it is actually running on,
> evaluated empirically on **consumer-class hardware** the existing literature
> does not characterize.

That framing is stated, defended, and consistently applied throughout the
project (see §13).

### What actually runs

- **Forward pass only.** No backward pass / training support.
- **Five attention implementations** that compute the core operation
  `softmax(Q·Kᵀ·scale)·V` with different trade-offs. Four are prefill-shaped
  (dense / CUDA / INT8 / sparse §8.1–8.4); the fifth is the decode-mode
  fused-QKV variant (§8.5), which is where fusing the QKV projection actually
  pays off.
- **A NumPy fallback** (`cpu_reference.py`) that implements all of the above
  in pure NumPy so the math and the mask logic are testable with no GPU.

---

## 2. The problem being solved

Standard attention implementations do this, in several separate passes over
GPU global memory (**HBM**):

```
scores  = Q @ Kᵀ * scale      # write (seq_len × seq_len) to HBM
probs   = softmax(scores)     # read scores, write probs to HBM
out     = probs @ V           # read probs, write out to HBM
```

The intermediate `seq_len × seq_len` matrix is **huge** (it is `O(N²)` per
head, per batch) and it is written and read **multiple times**. Attention is
**memory-bandwidth-bound, not compute-bound** at these sizes, so it is this
round-tripping — not the FLOP count — that limits throughput.

**The fix:** fuse `QKᵀ + softmax + PV` into a **single kernel** so the
`N × N` intermediate never touches HBM at all. It lives in on-chip memory
(registers + shared memory) and is consumed immediately.

| | Naive | Fused |
|---|---|---|
| HBM traffic for the score matrix | `O(N²)` write + read multiple times | **zero** — never materialized |
| Peak activation memory | `O(N²)` per head | **`O(N)`** per head |
| Kernel launches | 3+ (matmul, softmax, matmul) | **1** |

The memory saving is the headline property: the fused kernel's memory grows
**linearly** with sequence length, while the naive version grows
**quadratically** and hits out-of-memory first.

---

## 3. The algorithm (online-softmax fused attention)

Every fused kernel in this project implements the same algorithm. It is the
FlashAttention forward pass, and the key trick is the **online softmax**.

### Steps

1. **Tile Q into row-blocks.** Each kernel "program" (Triton) / thread-block
   (CUDA) owns exactly **one Q-tile for one `(batch, head)`**. The Q-tile is
   loaded once and stays resident in registers/shared memory for the whole
   computation.

2. **Stream K and V through on-chip memory in column-blocks.** For each K/V
   block:
   - load the K block and V block into fast on-chip memory,
   - compute the partial score tile `S = Q_block · K_blockᵀ · scale`
     (**only this `BLOCK_M × BLOCK_N` tile exists at any time**),
   - update the running softmax statistics and the output accumulator.

   Each K/V element is read from HBM **once per Q-tile pass** and then reused
   by every row of the Q-tile — this reuse is the actual memory-traffic
   reduction.

3. **Online softmax recurrence.** Instead of storing a full softmax row, the
   kernel keeps three running quantities per query row and updates them as
   each K/V block arrives:

   ```
   m_i   = running row max        (initialised to -inf)
   l_i   = running row sum of exp (initialised to 0)
   acc   = running unnormalised output accumulator (BLOCK_M × HEAD_DIM)

   for each K/V block j:
       m_ij  = max(S_ij, axis=1)              # max over this block, per row
       m_new = max(m_i, m_ij)                 # new running max
       alpha = exp(m_i - m_new)               # rescale factor for old state
       p     = exp(S_ij - m_new)              # unnormalised probs, this block
       l_i   = l_i * alpha + sum(p, axis=1)   # rescale-and-add the normaliser
       acc   = acc * alpha + p @ V_j          # rescale-and-add the output
       m_i   = m_new
   ```

   The `alpha` rescale is what makes it correct: when a later block reveals a
   larger max, the previously accumulated `exp` terms are scaled down by
   `exp(old_max − new_max)` so the whole thing equals a single softmax over
   all keys, computed exactly.

4. **Normalize once at the end:** `out = acc / l_i`. This is **one HBM write
   per output element**, versus the multiple intermediate read/write passes
   the naive version needs.

### Masking, folded into the same kernel

- **Causal masking:** a query may not attend to future keys. Implemented by
  setting `S_ij = -inf` wherever `query_row < key_col` before the softmax
  update (so `exp(-inf) = 0`). A causal query block also never scans past its
  own last row, so half the K/V blocks are skipped entirely — a free ~2× on
  the causal path.
- **Padding masking:** rows/columns beyond `seq_len` (when the sequence does
  not divide evenly into blocks) are masked to `-inf` so they contribute
  nothing.
- **Sparse masking (variant 3):** see §8.

### Why this is exact

Online softmax produces **bit-for-bit the same mathematical result** as
materializing the whole matrix and running a normal softmax — up to floating
point rounding. It is not an approximation. That is why the dense fused
kernel is expected to match `scaled_dot_product_attention` within a tight
tolerance (the correctness test uses `5e-2` max-abs-diff for fp16).

---

## 4. System architecture

### High-level component diagram

```mermaid
flowchart TB
    subgraph Input
        X["Input hidden states<br/>(batch, seq_len, embed_dim)"]
    end

    subgraph Projection["Projection Layer (cuBLAS-backed, deliberately unfused)"]
        QKV["QKVProjection (nn.Linear)"]
    end

    subgraph Autotune["Autotuning Layer (novelty, Gap 1/2)"]
        Probe["GPU capability probe<br/>(shared mem/block, SM count, compute capability)"]
        Search["Config search<br/>(BLOCK_M, BLOCK_N, num_warps, num_stages)"]
        Cache["Config cache (JSON)<br/>keyed by GPU + shape + dtype"]
        Probe --> Search --> Cache
    end

    subgraph Kernels["Fused Attention Kernel Variants"]
        Dense["Dense fused kernel (fp16)<br/>triton_fused_attention.py"]
        INT8["Quantized fused kernel (INT8 QK^T)<br/>triton_fused_attention_int8.py"]
        Sparse["Sparse fused kernel (local+global)<br/>triton_fused_attention_sparse.py"]
        CudaRef["Hand-written CUDA reference<br/>cuda_ext/"]
    end

    subgraph Eval["Evaluation Layer"]
        Correctness["Correctness gate vs SDPA<br/>tests/test_correctness.py"]
        Bench["Latency / TFLOPS / memory<br/>benchmark.py"]
        Ablation["Full ablation grid<br/>ablation_study.py"]
        Report["ablation_results.csv + plots/<br/>plot_results.py"]
    end

    X --> QKV --> Kernels
    Cache -. supplies tile config .-> Kernels
    Kernels --> Correctness --> Bench --> Ablation --> Report
```

### Data flow, end to end

1. **Projection.** Input hidden states `(batch, seq_len, embed_dim)` are
   projected to Q, K, V by a standard dense GEMM (`torch.nn.Linear` → cuBLAS).
   This step is **deliberately outside** the fused kernel — see the design
   decision below.
2. **Autotuning.** Before any kernel runs, the autotuner looks up a cached
   tile configuration for this `(GPU, seq_len bucket, batch, heads, head_dim,
   dtype, causal)` key. On a miss, it probes the GPU's shared-memory budget,
   enumerates only the configs that fit, times each, and caches the winner.
3. **Kernel dispatch.** One of three Triton variants (dense / INT8 / sparse)
   runs, or the hand-written CUDA kernel.
4. **Correctness.** Every variant is checked against
   `scaled_dot_product_attention` (or, for the sparse kernel, a masked
   reference) before its numbers are trusted.
5. **Measurement.** `benchmark.py` gives headline latency/TFLOPS/memory;
   `ablation_study.py` gives the full grid → `ablation_results.csv` →
   `plot_results.py` → `plots/*.png`.

### Design decision: why QKV projection is **not** fused into the kernel (in the prefill regime)

The projection `x @ W_qkv` is a dense, **compute-bound** GEMM that cuBLAS
already runs near peak hardware FLOPs. The attention core is
**memory-bound**. Fusing a compute-bound op into a memory-bound kernel does
**not** reduce the memory-bound kernel's HBM traffic — it just makes the
kernel harder to maintain for no throughput gain.

This mirrors how FlashAttention itself and production inference stacks are
structured: a BLAS library handles the projections; a dedicated fused kernel
handles only `QKᵀ → softmax → ·V`. The project measures **both** pieces so
this reasoning is falsifiable rather than just asserted.

### When QKV fusion **does** matter: the low-batch decode exception

The argument above is correct **for the regime this project benchmarks**
(prefill-shaped: batch ≥ 1, seq ≥ 512), where the projection is a large
compute-bound GEMM. It is **not** a universal claim, and stating it as one
would be wrong. The exception is **low-batch decode**:

- At `batch=1, seq=1` (one token generated per step), `x @ W_qkv` with `x` of
  shape `(1, 1, E)` is no longer a GEMM — it is a **GEMV**.
- A GEMV's cost is dominated by **reading the weight matrix `W_qkv` from
  HBM**, not by arithmetic. The roofline **flips**: the projection becomes
  *memory-bound on the weights*.
- In that regime, writing Q, K, V out to HBM and immediately reading them
  back in a second kernel is a **pure round-trip with no reuse to amortize
  it**. Fusing the projection into the attention kernel genuinely removes
  that round-trip.
- This is exactly what whole-model serving kernels do: e.g. FlashFormer-style
  designs fuse **RMSNorm + RoPE + QKV projection** and feed the result
  straight into attention.

So the honest, gradeable position is:

> The split (unfused projection) is **right for prefill-shaped workloads**
> and **wrong to claim as universal**. We characterize *when* each applies
> rather than picking one and asserting it everywhere.

**Backed by code, not just prose:** the project ships a fifth kernel variant,
`triton_fused_attention_qkv.py`, implementing the decode fusion (`batch=1,
seq=1`) as a demonstration, benchmarked in the ablation grid under
`phase=decode`. It is deliberately not production-grade — RoPE and RMSNorm
fusion are noted as next steps (see its module docstring) rather than hidden.
See `RESEARCH_GAPS.md` Gap 5 for the full framing.

### End-to-end vs per-kernel measurement (two granularities)

The problem statement's headline claim ("a fused kernel that outperforms the
naive PyTorch attention implementation") is about the **whole attention
block** — QKV projection → attention → output projection — not just the
attention core. The benchmark therefore reports **two** granularities:

- **End-to-end attention block** (`benchmark.py`): `QKVProjection` →
  fused kernel → `OutputProjection`, timed as one unit and compared against a
  fully unfused PyTorch block (`QKVProjection` → `naive_attention` →
  `OutputProjection`). This answers the problem statement's literal question.
- **Per-kernel attention core**: the fused kernel vs naive vs SDPA on the
  bare `softmax(QKᵀ)V` op. This is the deeper evidence for *why* the
  end-to-end result comes out the way it does.

Both live in `benchmark.py`; each prints its own table.

---

## 5. Complete file map

Every file in the project and what it is for.

| File | Responsibility | Needs GPU? |
|---|---|---|
| `baseline_attention.py` | Ground-truth reference (`naive_attention`, `sdpa_attention`) + the `QKVProjection` module. Softmax computed in fp32 for a stable reference. | No (NumPy fallback) |
| `cpu_reference.py` | Pure-NumPy versions of dense/causal/sparse/INT8 attention and INT8 quantization. Lets the math and masks be tested with no torch. | No (NumPy only) |
| `masks.py` | The **single source of truth** for the sparse keep-mask (`local_global_keep_mask`) plus strict/dilated/robust variants and a registry. Shared by the kernel reference, the CPU fallback, and the tests. | No (NumPy only) |
| `triton_fused_attention.py` | Primary dense fused kernel (fp16, forward pass), with causal support. | Yes |
| `triton_fused_attention_int8.py` | INT8-quantized fused kernel (INT8 `QKᵀ`, fp16 `PV`), fused dequant. | Yes |
| `triton_fused_attention_sparse.py` | Local-window + global-token sparse fused kernel, plus its `masked_reference`. | Yes |
| `triton_fused_attention_qkv.py` | Decode-mode (batch=1, seq=1) kernel fusing the QKV projection (GEMV) with attention. Fifth variant, Gap 5. | Yes |
| `autotuner.py` | Hardware-aware tile-config search + on-disk cache. | Yes |
| `cuda_ext/__init__.py` | Lazy loader for the compiled CUDA extension (prebuilt → JIT → clear error). | Yes |
| `cuda_ext/fused_attention_kernel.cu` | Hand-written CUDA C++ fused attention (fp32, one thread per query row). | Yes |
| `cuda_ext/binding.cpp` | pybind11 bindings exposing `forward()` to Python. | Yes |
| `cuda_ext/setup.py` | Builds the extension (`python cuda_ext/setup.py install`). | Yes |
| `benchmark.py` | Headline latency/TFLOPS/peak-memory sweep across sequence lengths. | Yes |
| `ablation_study.py` | Full grid across variants × sequence lengths → `ablation_results.csv`. | Yes |
| `plot_results.py` | Reads the CSV → `plots/{latency,tflops,memory,accuracy}.png`. | No (pandas/matplotlib) |
| `run_all.py` | One command running the whole pipeline in milestone order, reporting pass/skip/fail per stage. | Either |
| `tests/test_correctness.py` | The gate: a NumPy CPU pre-flight (masks + references) plus the GPU kernel gate. | Either |
| `README.md` | How to build and run. | — |
| `RESEARCH_GAPS.md` | Gap → contribution mapping (for the report's motivation / related-work). | — |
| `SYSTEM_ARCHITECTURE.md` | Component diagram + data flow. | — |
| `PROJECT_PLAN.md` | Milestones, roles, timeline, risk register. | — |
| `PROJECT_REFERENCE.md` | **This file** — everything in one place. | — |
| `.gitignore` | Ignores build artifacts, caches, generated CSV/plots. | — |
| `requirements.txt` | Python dependency list. | — |
| `autotune_cache.json` | *(generated)* Cached winning tile configs. | — |
| `ablation_results.csv` | *(generated)* The evidence table. | — |
| `plots/` | *(generated)* Report figures. | — |

---

## 6. Tools, languages, and dependencies

### Languages

| Language | Where | Why |
|---|---|---|
| **Python** | Everywhere | Glue, references, autotuner, harness. |
| **Triton** | `triton_fused_attention*.py` | Higher-level than CUDA C++ but still compiles to efficient GPU code; makes the tiling + online-softmax logic far easier to get *correct*. This is the **primary** kernel track. |
| **CUDA C++** | `cuda_ext/*.cu`, `*.cpp` | The same algorithm at the lowest level, with explicit shared-memory management, to demonstrate understanding of *why* the fusion helps rather than relying on Triton to hide the memory hierarchy. |
| **NumPy** | `cpu_reference.py`, `masks.py` | CPU reference implementations so the math is testable with no GPU. |
| **Markdown / Mermaid** | `*.md` | Documentation and architecture diagrams. |

### Python dependencies (`requirements.txt`)

| Package | Role | Required for |
|---|---|---|
| `torch >= 2.1.0` | Tensors, `nn.Linear`, SDPA baseline, CUDA extension build | GPU track |
| `triton >= 2.1.0` | Compiles the Triton kernels | GPU track |
| `numpy` | CPU fallback implementations | CPU path |
| `ninja` | Speeds up CUDA extension compilation | Building `cuda_ext/` |
| `matplotlib` | Plot generation | `plot_results.py` |
| `pandas` | CSV loading for plots | `plot_results.py` |

### Build tools / runtime

| Tool | Role |
|---|---|
| `nvcc` (CUDA toolkit) | Compiles the CUDA extension. **Must match the CUDA version your PyTorch was built against.** |
| `torch.utils.cpp_extension` | Provides `CUDAExtension` / `BuildExtension` (AOT) and `load()` (JIT). |
| `setuptools` | Drives `cuda_ext/setup.py`. |
| `pybind11` (via torch) | The C++ ↔ Python boundary in `binding.cpp`. |

### Key PyTorch APIs used

- `torch.nn.functional.scaled_dot_product_attention` — the "already optimized"
  baseline the fused kernels are measured against.
- `torch.nn.Linear` — the unfused QKV projection (cuBLAS GEMM).
- `torch.cuda.get_device_properties` — reads compute capability, SM count,
  and (when exposed) the shared-memory budget.
- `torch.cuda.reset_peak_memory_stats` / `max_memory_allocated` — peak-memory
  measurement in the benchmarks.
- `torch.utils.cpp_extension.load` — JIT compile fallback for `cuda_ext/`.

---

## 7. Hardware factors

The project's whole novelty angle (Gap 2) is about **hardware awareness**, so
hardware is a first-class design input, not an afterthought.

### The binding constraint: shared memory per block/SM

Each kernel keeps one **K tile** and one **V tile** resident on-chip
simultaneously. The shared memory that requires is:

```
bytes_required = 2 × BLOCK_N × HEAD_DIM × dtype_bytes
```

(Two tiles — K and V — each `BLOCK_N × HEAD_DIM`.)

If that exceeds the GPU's per-block shared-memory budget, the configuration
**cannot launch**. The autotuner enumerates only configs that fit (with a
90% safety margin), so it never proposes an illegal tile — this is the
"hardware-aware" behaviour.

### Shared-memory budget lookup (`autotuner.py`)

| Compute capability | Architecture | Shared mem / SM (bytes) |
|---|---|---|
| 7.0 | Volta | 96 KB |
| 7.5 | Turing (T4, RTX 20xx) | 64 KB |
| 8.0 | Ampere datacenter (A100) | 164 KB |
| 8.6 | Ampere consumer (RTX 30xx) | 100 KB |
| 8.9 | Ada (RTX 40xx) | 100 KB |
| 9.0 | Hopper (H100) | 228 KB |
| *(unknown)* | fallback | 48 KB |

The autotuner prefers the value the driver actually reports
(`shared_memory_per_block_optin`) and only falls back to this table when the
running torch build does not expose it.

### Other hardware factors the design depends on

- **Compute capability** — determines whether a GPU is Ampere-or-newer (a
  prerequisite for the INT8 path, Gap 4) and which shared-memory budget
  applies.
- **SM count** — how many thread-blocks can run concurrently; affects
  occupancy and therefore which tile size wins.
- **Total GPU memory** — the benchmark and ablation scripts size their work
  to it (§10), so a 4 GB card skips what it cannot fit instead of OOM-ing.
- **HBM bandwidth** — the actual bottleneck the fusion attacks. This is why
  the argument is "IO-bound, so remove IO", not "fewer FLOPs".
- **Tensor-core support** — the Triton kernels use it; the hand-written CUDA
  kernel deliberately does **not** (it uses scalar FMAs), which is why it is
  expected to trail the Triton version and why the README says to report that
  honestly.

### Target hardware

The project explicitly targets **consumer-class GPUs** (Turing / Ampere /
Ada: T4, RTX 30xx / 40xx), which have a fraction of the SRAM of datacenter
cards and no Hopper-only instructions. The development machine observed for
this project is an **NVIDIA GeForce RTX 2050, 4 GB, compute capability 8.6
(Ampere consumer)** — which is exactly the class of hardware Gap 2 is about.

---

## 8. The kernel variants

Five attention implementations. The first four compute the same core
operation `softmax(QKᵀ)V` with different trade-offs and target prefill-shaped
workloads; the fifth targets the decode regime and is the one that fuses the
QKV projection (§8.5).

### 8.1 Dense fused kernel — `triton_fused_attention.py`

The primary deliverable. FlashAttention-style tiling + online softmax in
Triton, fp16 in / fp16 out, with causal support. Expected to match SDPA
within tolerance and to be competitive at longer sequence lengths.

**Grid:** `(ceil(seq_len / BLOCK_M), batch × heads)` — program `(pid_m,
pid_bh)` owns Q rows `[pid_m·BLOCK_M, …)` of head `pid_bh`.

**Signature:** `fused_attention(q, k, v, causal=False, block_m=64,
block_n=64, num_warps=4, num_stages=2)`. `num_warps`/`num_stages` are exposed
so the autotuner's winning config is actually applied (otherwise the
autotuner would search over `num_warps` and have it silently ignored).

### 8.2 Hand-written CUDA kernel — `cuda_ext/fused_attention_kernel.cu`

The "show your work at the lowest level" deliverable. Same algorithm, by
hand, fp32, one CUDA thread per query row, scalar FMAs, explicit shared-memory
management for the K/V tiles.

- One CUDA block = one `(batch, head, query-tile)`.
- One CUDA thread = one query row within that tile (`BLOCK_M` threads).
- Shared memory holds **one K tile + one V tile** at a time; the block
  cooperatively loads each tile from HBM **once**, and every thread reuses it.

Written for **correctness and clarity**, not to beat Triton/cuBLAS — it has
no warp-level tensor-core matmuls, no double-buffering, no vectorized loads.
The report must state this and report its actual measured numbers.

Supports `head_dim` ∈ {32, 64, 128}, fp32 only.

### 8.3 INT8-quantized fused kernel — `triton_fused_attention_int8.py`

Addresses **Gap 4** (low-precision fused kernels assume Hopper; INT8 on
non-Hopper consumer GPUs is under-benchmarked).

- Only **`QKᵀ` is quantized to INT8**; the `PV` matmul stays fp16.
- Quantization: **dynamic, per-tensor, symmetric** — `scale = max_abs / 127`,
  `x_q = clamp(round(x / scale), −127, 127)`.
- INT8 × INT8 → INT32 accumulation, then a **single fused dequant** step:
  `s = s_int32 · (q_scale · k_scale · sm_scale)`.
- `PV` is kept at full precision on purpose: `p` is a probability distribution
  full of near-zero values, and symmetric INT8 quantization would lose
  disproportionate precision for little speedup.

**This is a real accuracy/speed trade-off, not a free win.** The measured
error delta must always be reported next to any speedup (the correctness
test allows a looser `3e-1` tolerance for INT8, and the ablation CSV has an
`mean_abs_err_vs_fp16_sdpa` column).

### 8.4 Sparse fused kernel — `triton_fused_attention_sparse.py`

Addresses **Gap 3** (IO-awareness alone does not reduce FLOPs; dense attention
is still `O(N²)` compute, which becomes the bottleneck on compute-constrained
consumer hardware at long context).

Adds an algorithmic sparsity pattern on top of the same fused online-softmax
structure:

- **Local window** — each query attends to keys within `±window` positions of
  itself.
- **Global tokens** — the first `num_global` key positions are attended to by
  **every** query (a "global summary" channel, à la Longformer/BigBird).

```
keep[i, j] = (|i − j| ≤ window) OR (j < num_global)
```

This is implemented in **two passes**: pass 1 walks only the K/V blocks that
overlap the query tile's window range (this is where the FLOP reduction comes
from); pass 2 visits the global-token blocks, but **only those not already
visited in pass 1**, so a global token is never double-counted in the softmax
normalizer `l_i`.

**Honest framing:** queries lose access to most of the sequence. The
correctness test checks it against a **masked reference** — i.e. "did we
implement the intended pattern correctly?" — **not** that the pattern
preserves task accuracy. Its numbers are directional, not definitive.

### 8.5 Decode fused-QKV kernel — `triton_fused_attention_qkv.py`

Addresses the literal "QKV projection + softmax + output" objective — in the
one regime where fusing the projection actually pays off. See §4 ("When QKV
fusion does matter") for the full roofline argument and `RESEARCH_GAPS.md`
Gap 5.

- **Target:** `batch=1, seq=1` decode step against a caller-supplied KV cache
  of shape `(1, H, S_kv, D)`.
- **Fusion:** the QKV projection is a **GEMV** (`x @ W_qkv` with `x` of shape
  `(1, 1, E)`); it reads the weight matrix from HBM straight into the
  attention computation and **never writes Q/K/V to global memory**. Each of
  the `num_heads` programs projects only its own head's q-column block of `W`.
- **Attention:** standard online softmax of the single query over the KV
  cache — the same recurrence as the dense kernel, with `BLOCK_M = 1`.
- **Deliberately out of scope** (stated, not hidden): RoPE and RMSNorm fusion
  (cited designs fuse those too), and the output projection. The kernel is a
  focused, testable unit — a demonstration of the fusion, not a production
  decode kernel.
- **Correctness contract:** with the same weights, its output must equal the
  unfused "GEMV-project Q, then SDPA" computation, because fusion changes
  memory traffic, not arithmetic. Verified in the GPU correctness gate and
  the NumPy pre-flight.

### 8.6 Summary of trade-offs

| Variant | Phase | Precision | Compute | Memory | Accuracy | Purpose |
|---|---|---|---|---|---|---|
| Dense (Triton) | prefill | fp16 | `O(N²)` | `O(N)` | exact | the primary result |
| CUDA reference | prefill | fp32 | `O(N²)` | `O(N)` | exact | show the mechanics |
| INT8 (Triton) | prefill | INT8 `QKᵀ` | `O(N²)` | `O(N)` | approximate | throughput on Ampere+ |
| Sparse (Triton) | prefill | fp16 | `O(N·w)` | `O(N)` | approximate | long context |
| Decode fused-QKV | decode | fp16 | `O(S_kv)` | `O(S_kv)` | exact | fuse the projection where it matters |

---

## 9. The autotuner

Addresses **Gap 1** (published kernels are hand-tuned once for one GPU) and
**Gap 2** (benchmarking ignores consumer GPUs). This is the project's central
novelty.

### The problem it solves

Every public FlashAttention/Triton benchmark uses a **fixed set of tile sizes
hard-coded for one architecture**. The same code can silently fail to launch
or waste shared memory on a different GPU. The autotuner makes tile selection
a **function of the GPU actually detected at runtime**.

### How it works

1. **Probe** — read compute capability, SM count, and the shared-memory
   budget (`probe_gpu()`).
2. **Enumerate** — candidate configs over `BLOCK_M ∈ {32,64,128}` ×
   `BLOCK_N ∈ {32,64,128}` × `num_warps ∈ {2,4,8}`.
3. **Filter** — keep only configs whose required shared memory
   (`2 × BLOCK_N × HEAD_DIM × dtype_bytes`) fits the budget with a 90%
   safety margin.
4. **Time** — benchmark every surviving candidate on the **real workload
   shape** (warmup + timed iterations, synchronized).
5. **Cache** — persist the winner to `autotune_cache.json`, keyed by
   `GPU name | seq_len bucket | batch | heads | head_dim | dtype | causal`.

### Design details worth noting

- The cache key **includes `batch` and `heads`**: the winning config for a
  fixed sequence length can flip when occupancy changes with the number of
  `(batch, head)` pairs in the grid, so a config tuned for one shape must not
  be silently reused for another.
- `seq_len` is bucketed (`≤512, ≤1024, ≤2048, ≤4096, ≤8192, ≤16384, >16384`)
  so the cache does not explode into one entry per length.
- Configs that pass the shared-memory math but still fail to compile/launch
  (e.g. register pressure) are caught and skipped, rather than crashing the
  search.
- The winning config is threaded back into the kernel call
  (`block_m`, `block_n`, `num_warps`, `num_stages`), so the tune actually
  takes effect.

**Portability by construction:** the kernel code is the same Triton; what
makes it portable is that the project never *assumes* a fixed tile size.

---

## 10. Evaluation: benchmark and ablation methodology

Measurement fairness is treated as a first-class concern (it is explicitly
one person's role in `PROJECT_PLAN.md`).

### `benchmark.py` — headline numbers

Reports **two granularities** (see §4):

1. **End-to-end attention block** — `QKVProjection → fused kernel →
   OutputProjection` timed as one unit, against the fully unfused PyTorch
   block (`QKVProjection → naive_attention → OutputProjection`). This is the
   comparison the problem statement's "outperforms naive PyTorch attention"
   literally implies.
2. **Per-kernel attention core** — the bare `softmax(QKᵀ)V` op: `naive`,
   `sdpa`, `triton_fused`, and (if built) `cuda_custom`, swept over
   `seq_len ∈ {512, 1024, 2048, 4096, 8192}` at `batch=4, heads=8,
   head_dim=64`. This is the deeper evidence for *why* the end-to-end result
   comes out as it does.

Fairness measures (both tables):

- `warmup=10` iterations before timing, then `iters=50` timed iterations.
- `torch.cuda.synchronize()` before and after the timed loop (so async GPU
  work is actually counted).
- `torch.cuda.reset_peak_memory_stats()` **immediately before** the timed
  loop, so the reported peak is what the implementation itself needs, not
  leftovers from warmup.
- The dense kernel uses the **autotuned** config, not a hard-coded block size.
- The naive baseline is **only run** when its `4 × B × H × N²` fp32 matrix
  fits within 35% of total GPU memory; otherwise the row is marked "skipped"
  rather than OOM-ing the run (this applies to both the naive core and the
  naive end-to-end row).

**FLOPs formulas:** core `4 × B × H × N² × D`; end-to-end adds the projections
`2·B·N·(E·3E)` (QKV) `+ 2·B·N·E²` (output), with `E = heads × head_dim`.

### `ablation_study.py` — the full evidence grid

The "run once before writing up" harness. Two sweeps:

- **Prefill** — for each sequence length, all four prefill variants
  (`sdpa_fp16`, `triton_dense_fp16`, `triton_int8`, `triton_sparse_w128_g32`).
- **Decode** (Gap 5) — `batch=1, seq=1`, sweeping the KV-cache length, with
  `decode_unfused_qkv_sdpa` vs `decode_fused_qkv`. Its rows carry
  `phase=decode` so they are never mixed with the prefill curve.

Columns recorded per row:

| Column | Meaning |
|---|---|
| `gpu` | GPU name the row was measured on (so results are attributable). |
| `seq_len` | Sequence length (prefill) or **KV-cache length** (decode rows). |
| `variant` | `sdpa_fp16`, `triton_dense_fp16`, `triton_int8`, `triton_sparse_w128_g32`, `decode_unfused_qkv_sdpa`, `decode_fused_qkv`. |
| `latency_ms` | Mean latency over the timed iterations. |
| `tflops` | Achieved throughput. |
| `peak_mem_mb` | Peak memory during the timed loop. |
| `mean_abs_err_vs_fp16_sdpa` | Accuracy delta vs the exact fp16 SDPA reference. |
| `phase` | `prefill` or `decode` — lets `plot_results.py` separate the two. |

Methodology details:

- Sparse variants are given their **actual sparse FLOP count**
  (`4 × B × H × N × min(N, 2·window + 1 + num_global) × D`), not the dense
  count — reporting sparse TFLOPS against dense FLOPs would flatter it. This
  is stated in the code.
- Sequence lengths whose fp16 Q/K/V/O tensors exceed 50% of GPU memory are
  skipped with a printed reason, so the run does not die partway through on a
  small card. Decode rows apply the same budget check to the KV cache.
- OOM rows are recorded as `"OOM"` strings and later excluded from plots by
  `plot_results.py`.

### `plot_results.py` — the figures

Reads the CSV and writes to `plots/`:

- `latency.png` — latency vs sequence length, prefill rows (log-x).
- `tflops.png` — achieved TFLOPS vs sequence length, prefill rows.
- `memory.png` — peak memory vs sequence length, prefill rows (this is where
  the naive `O(N²)` curve visibly separates from the fused `O(N)` curves).
- `decode_latency.png` — decode-step latency vs **KV-cache length**, from the
  `phase=decode` rows only (its x-axis is not the prefill sequence length, so
  it gets its own figure rather than being mixed onto the prefill axis).
- `accuracy.png` — a **bar chart** of mean error per variant (accuracy delta
  does not depend on sequence length the way a line would imply).

---

## 11. The end-to-end pipeline

`run_all.py` drives everything in milestone order and reports **pass / fail /
skip** per stage, skipping GPU-only stages when the environment cannot run
them:

| Stage | Command | Requires |
|---|---|---|
| `baseline` | `python baseline_attention.py` | torch (or numpy for the fallback) |
| `masks` | `python masks.py` | always runnable |
| `correctness` | `python tests/test_correctness.py` | CUDA + triton for the GPU gate |
| `autotune` | `python autotuner.py` | CUDA + triton |
| `benchmark` | `python benchmark.py` | CUDA + triton |
| `ablation` | `python ablation_study.py` | CUDA + triton |
| `plots` | `python plot_results.py` | pandas + matplotlib + `ablation_results.csv` |

Flags: `--list` (show stages), `--only <name>` (run one stage).

---

## 12. Results: what the CSV and plots contain

Once run on a GPU, the deliverables are:

- **`ablation_results.csv`** — one row per `(gpu, seq_len, variant)` with
  latency, TFLOPS, peak memory, and accuracy delta. This is the raw evidence
  the report's results section is built from.
- **`plots/*.png`** — the four figures described in §10.
- **`autotune_cache.json`** — the winning tile config per shape, which is
  itself a result (it shows the optimum moving with hardware and shape).

### How to read them (what a fair report says)

- **Naive attention** shows the steepest memory growth and OOMs first — this
  is the `O(N²)` vs `O(N)` point.
- **Triton fused** should track or beat SDPA at longer sequence lengths,
  where memory-bound behaviour dominates; the gap narrows at very short
  sequences.
- **CUDA reference** trails the others — report its real numbers and explain
  why (no tensor cores, no double-buffering, no vectorized loads).
- **INT8 / sparse** — always report the **accuracy delta next to the
  speedup**, never speedup alone.

---

## 13. Mapping to the research gaps (the novelty claim)

The project does **not** claim to beat FlashAttention-3. It claims to be
**hardware-aware and adaptive in ways the published literature doesn't
characterize.** Each extra component maps to a specific, citable gap.

| Gap | The gap in the literature | Our contribution |
|---|---|---|
| **1** | Published fused kernels are tuned once, by hand, for one GPU; not transferable across architectures. | **`autotuner.py`** — probes the actual GPU and searches portable tile configs, caching the winner per (GPU, shape, dtype). |
| **2** | Almost no public benchmarking targets consumer-class GPUs; the "FlashAttention era" is an A100/H100 story. | **`benchmark.py` / `ablation_study.py`** are explicitly shaped to characterize *whatever* GPU they run on, and the report calls out shared-memory-per-SM as the binding constraint. |
| **3** | IO-awareness alone doesn't reduce FLOPs; dense attention is still `O(N²)` compute, which hurts on compute-constrained hardware. | **`triton_fused_attention_sparse.py`** — fuses the IO trick with algorithmic sparsity (local window + global tokens), cutting both memory traffic and FLOPs, and measures the FLOPs-vs-accuracy trade-off rather than asserting it's free. |
| **4** | Low-precision fused kernels assume Hopper (FP8); INT8 fused attention on non-Hopper consumer GPUs is under-benchmarked. | **`triton_fused_attention_int8.py`** — dynamic per-tensor INT8 `QKᵀ` with fused dequant, works on any Ampere-or-newer consumer GPU, with accuracy-vs-throughput measured directly. |
| **5** | "Fuse the QKV projection" is regime-dependent: it is pointless (or harmful) for prefill but genuinely load-bearing for low-batch decode, where the projection is a memory-bound GEMV. | **`triton_fused_attention_qkv.py`** — a decode-step kernel that fuses the QKV projection (GEMV) with attention, characterized against the unfused path, and the §4 roofline analysis of *when* each is right. |

### What "novelty" means, stated plainly

None of the five contributions is a new algorithm from first principles — that
would be a PhD thesis. The novel claim is narrower and defensible:

> **an autotuning, hardware-aware fused-attention system that adapts its
> precision and sparsity strategy to the GPU it is actually running on,
> evaluated empirically on consumer-class hardware that the existing
> literature does not characterize.**

Stated this way, it survives a skeptical reviewer. "We invented a faster
kernel than FlashAttention" does not.

---

## 14. Project plan: milestones, roles, timeline

### Milestones

| # | Milestone | Deliverable | Depends on |
|---|---|---|---|
| 1 | Baseline + correctness harness | `baseline_attention.py`, `tests/test_correctness.py` passing | — |
| 2 | Dense fused kernel (Triton) | `triton_fused_attention.py` matches SDPA within tolerance | 1 |
| 3 | Dense fused kernel (raw CUDA) | `cuda_ext/` compiles and matches SDPA | 1 |
| 4 | Hardware-aware autotuner | `autotuner.py` produces a valid cached config | 2 |
| 5 | INT8 fused kernel | `triton_fused_attention_int8.py` matches SDPA within stated INT8 tolerance | 2, 4 |
| 6 | Sparse fused kernel | `triton_fused_attention_sparse.py` matches a masked reference | 2, 4 |
| 7 | Full ablation study | `ablation_study.py` → the CSV | 2–6 |
| 8 | Report / paper draft | Report using `RESEARCH_GAPS.md` as motivation + the CSV/plots as results | 7 |
| 9 | Presentation | Deck from `SYSTEM_ARCHITECTURE.md` + top 3 results | 8 |

### Suggested roles (5-person team)

- **Kernel engineer(s) (2)** — milestones 2, 3, 5, 6. The most technically
  deep work; benefits from pair-debugging, since kernel bugs produce wrong
  numbers with no error message.
- **Systems / benchmarking lead (1)** — milestones 4, 7. Also owns "is this
  benchmark actually fair" (warmup, cache clearing, correct FLOPs formula).
- **Correctness / testing lead (1)** — milestone 1, and keeps
  `tests/test_correctness.py` growing as new kernels are added. Every new
  kernel must pass this gate before its numbers are trusted.
- **Report / writing lead (1)** — milestones 8, 9. Should sit in on kernel
  debugging to understand *why* the numbers look the way they do.

### Timeline (semester-length)

| Weeks | Work |
|---|---|
| 1–2 | Milestone 1 — baseline + test harness solid before any kernel code. |
| 3–5 | Milestones 2–3 in parallel (Triton and CUDA tracks). |
| 6–7 | Milestone 4 (autotuner), unblocks 5 and 6. |
| 8–9 | Milestones 5–6 in parallel. |
| 10–11 | Milestone 7 — always takes longer than planned; budget for kernels that hang, OOM, or silently return wrong numbers. |
| 12–13 | Milestones 8–9, plus a buffer week for "the demo GPU is different from the dev GPU". |

### Risk register

- **Demo GPU ≠ dev GPU** — the autotuner is supposed to make this a non-issue;
  test it explicitly on a second GPU before the deadline.
- **INT8 "works" but accuracy silently degrades** — always report the accuracy
  delta next to the speedup.
- **Sparse kernel edge cases at sequence-length boundaries** — the trickiest
  correctness bugs live here; budget real debugging time.

---

## 15. Explicit non-goals and honest limitations

State these in the report so scope is unambiguous.

**Non-goals:**

- **No backward pass / training support** — forward-pass inference only.
- **No claim of beating FlashAttention-3 on Hopper** — out of scope and not
  falsifiable without that hardware.
- The **sparse kernel is a research prototype** — correctness-tested against a
  masked reference, not a published sparse-attention library; treat its
  numbers as directional.

**Limitations:**

- The hand-written CUDA kernel supports `head_dim` ∈ {32, 64, 128} and fp32
  only, to stay legible; it is not optimized for speed.
- INT8 quantizes **per-tensor**, not per-head — per-head would likely recover
  accuracy at small extra cost (a natural extension).
- The sparse kernel's `window` / `num_global` are **fixed hyperparameters**
  passed by the caller, not learned or adapted per-layer/per-head. A further
  novelty axis: use per-head attention entropy (measured once on the dense
  kernel) to decide which heads can safely go sparse.
- Production-grade shortcut hardware features (warp specialization, TMA,
  double-buffered shared memory, vectorized loads) are out of scope, as are
  Hopper-only features.

---

## 16. Status: what is verified and what still needs a GPU

Honesty about verification status matters as much as the code.

### Verified on this machine (CPU-only, NumPy)

- All 15 Python files parse (`ast.parse`).
- `python run_all.py` → `baseline` **PASS**, `masks` **PASS**; GPU stages
  **SKIP** with printed reasons (no torch/CUDA installed here).
- `python tests/test_correctness.py` → all 6 CPU pre-flight checks **PASS**:
  - strict window interior key count equals `2w+1`,
  - global keys are kept by every row,
  - the causal mask has no future keys,
  - the list-based `robust_mask` agrees with the dense `local_global_keep_mask`,
  - the sparse pattern genuinely differs from dense,
  - the INT8 path stays within `0.1` mean-abs of dense.

### Not yet verified here (needs a CUDA GPU + torch + triton)

- The three Triton kernels (compile + match SDPA / the masked reference).
- The autotuner on real hardware.
- `benchmark.py` and `ablation_study.py` numbers, and therefore the plots.
- Building and running the CUDA extension.

These paths are validated **by inspection**, not execution, on the CPU-only
machine. The recommended next step is to install the GPU stack and run
`python run_all.py` on the RTX 2050:

```powershell
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install triton pandas matplotlib
python run_all.py
```

Expect to debug tile-config edge cases on a 4 GB card — the autotuner and the
memory-budget guards in the harness are built to handle exactly that.

---

## 17. Quick start

```bash
# Zero-setup overview of the whole pipeline (GPU stages skip themselves):
python run_all.py

# Full run on a GPU box, in order:
python baseline_attention.py          # baselines agree (NumPy fallback if no torch)
python tests/test_correctness.py      # CPU pre-flight + GPU gate
python triton_fused_attention.py      # dense kernel vs SDPA (needs CUDA + triton)
python cuda_ext/setup.py install      # optional: build the raw CUDA extension
python autotuner.py                   # find the best tiles for YOUR GPU
python benchmark.py                   # headline latency / TFLOPS / memory
python ablation_study.py              # full grid -> ablation_results.csv
python plot_results.py                # figures     -> plots/*.png
```

### Reading order for the report

`RESEARCH_GAPS.md` (motivation) → `SYSTEM_ARCHITECTURE.md` (how it fits) →
`PROJECT_PLAN.md` (milestones/roles) → `README.md` (build/run) →
`ablation_results.csv` + `plots/` (evidence).

---

*End of reference. If any statement here disagrees with the actual code,
the code is authoritative — fix this document to match, not the other way
around.*
