# Research Gap Analysis → Novel Contributions

This project does not claim to beat FlashAttention-3 in raw TFLOPS on an H100 —
that is not a credible claim for a course project and a reviewer/professor will
see through it immediately. Instead, the novelty here is about **where** the
existing literature has NOT looked, which is a legitimate and defensible axis
for a project of this scope.

## Gap 1 — Published fused kernels are tuned once, by hand, for one GPU

FlashAttention's own authors flag this as an open limitation: their approach
requires writing a new CUDA kernel by hand for each variant, and
implementations are not transferable across GPU architectures without
re-engineering. Every public FlashAttention/Triton benchmark you'll find is a
fixed set of tile sizes hard-coded for one specific architecture (A100, H100).

**Our contribution:** `autotuner.py` — a hardware-aware autotuner that
inspects the *actual* detected GPU's shared-memory budget and SM count at
runtime, searches only the tile configurations that legally fit that budget,
benchmarks them, and caches the winning configuration per (GPU model, shape,
dtype). The kernel is the same Triton code; what's novel is that the project
never assumes a fixed tile size, so it is portable by construction rather
than by re-tuning by hand.

## Gap 2 — Almost no public benchmarking targets consumer-class GPUs

FlashAttention-3 explicitly targets Hopper-specific hardware features (TMA,
FP8 tensor cores, warp specialization). The entire "FlashAttention era" of
benchmarking is implicitly a datacenter-GPU story (A100/H100). Academic labs
and most practitioners run Turing/Ampere/Ada consumer cards (T4, RTX 30xx/40xx)
with a fraction of the SRAM and no Hopper-only instructions.

**Our contribution:** the benchmark suite (`benchmark.py`, `ablation_study.py`)
is explicitly designed to characterize behavior on *whatever* GPU it's run on,
and the report calls out shared-memory-per-SM as the binding constraint,
rather than assuming datacenter-class SRAM headroom the way most published
numbers implicitly do.

## Gap 3 — IO-awareness alone doesn't reduce FLOPs; dense attention is still O(N²) compute

FlashAttention is explicitly IO-optimal, not FLOP-optimal — it doesn't reduce
the underlying quadratic computation, only the memory traffic around it.
That's fine for datacenter GPUs with abundant compute, but on
compute-constrained consumer hardware, the quadratic compute itself becomes
the bottleneck at long context lengths, which pure IO-awareness cannot fix.

**Our contribution:** `triton_fused_attention_sparse.py` — a fused kernel
that combines the IO-avoidance trick with an algorithmic sparsity pattern
(local sliding window + a small number of global tokens, in the spirit of
Longformer/BigBird), so it cuts *both* memory traffic and FLOPs at long
context, and we benchmark the actual FLOPs-vs-accuracy trade-off this
introduces rather than asserting it's free.

## Gap 4 — Low-precision fused kernels assume Hopper-class hardware

FlashAttention-3's FP8 path is a Hopper-only feature. There is very little
publicly benchmarked work on INT8 fused attention aimed at inference
throughput on non-Hopper (Turing/Ampere) consumer GPUs, which is exactly
the hardware most inference workloads on constrained budgets actually run on.

**Our contribution:** `triton_fused_attention_int8.py` — a dynamically
quantized (per-tensor symmetric INT8) fused QK^T path with fused dequantization,
that works on any Ampere-or-newer consumer GPU (no Hopper-specific instructions
required), with accuracy-vs-throughput trade-offs measured directly rather
than assumed.

## Gap 5 — "Fuse the QKV projection" is regime-dependent, and the decode regime is under-served

The problem statement asks for QKV projection, softmax, and output projection
to be fused. The standard engineering answer — and the one this project
adopts for its prefill-shaped benchmarks — is *don't*: the projection is a
large dense GEMM that is **compute-bound** and that cuBLAS already runs near
peak, while the attention core is **memory-bound**, so fusing a compute-bound
op into a memory-bound kernel removes no HBM traffic and only adds complexity.
This matches how production stacks (FlashAttention, FlashInfer) are built.

**But that argument is specific to the prefill regime** (batch ≥ 1, long
sequence). In **low-batch decode** (batch = 1, one token per step), the
projection `x @ W_qkv` degenerates from a GEMM into a **GEMV**: the cost is
dominated by *reading the weight matrix* from HBM, not by arithmetic. The
roofline flips — the projection becomes memory-bound on the weights, and
writing Q/K/V out to HBM and immediately reading them back in a second kernel
is a pure round-trip cost with no reuse to amortize it. This is exactly the
fusion that whole-model serving kernels perform (e.g. FlashFormer-style
designs fuse RMSNorm + RoPE + QKV projection and feed the result straight
into the attention kernel).

**Our contribution:** `triton_fused_attention_qkv.py` — a decode-step kernel
(batch = 1, seq = 1) that fuses the QKV projection (as a GEMV against the
weight matrix, straight from HBM into the attention computation, never
writing Q/K/V to global memory) with the single-query attention against the
KV cache. It is a **demonstration**, not a production decode kernel: RoPE and
RMSNorm fusion are noted as the next step rather than silently skipped
(see the module docstring). The contribution is the *characterization* —
showing where "don't fuse the projection" is right and where it is wrong —
and backing it with a fifth kernel variant in the ablation grid, rather than
asserting either position.

## What "novelty" means here, stated plainly

None of the contributions above are individually a new algorithm from
first principles — that would be a PhD thesis, not a semester project. The
actual novel claim is narrower and defensible: **an autotuning, hardware-aware
fused-attention system that adapts its precision and sparsity strategy to the
GPU it's actually running on, evaluated empirically on consumer-class
hardware that the existing literature does not characterize.** State it this
way in your report/paper — it survives a skeptical reviewer, whereas
"we invented a faster kernel than FlashAttention" does not.
