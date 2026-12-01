"""
benchmark.py

Sweeps sequence length and reports latency, throughput (TFLOPS), and peak
memory for each attention implementation, directly targeting the
"Expected Output" requirement: a fused kernel that outperforms naive
PyTorch attention on throughput benchmarks.

Run: python benchmark.py
Requires: torch with CUDA, triton. The raw CUDA extension (cuda_ext/) is
optional -- if it is not built, that row is simply skipped.

Measurement methodology:
  * every timing loops `iters` times after `warmup` iterations and syncs
    before/after, so one-off launch and autotune costs are excluded;
  * peak memory is reset *immediately before* the timed loop so the reported
    number is the memory the implementation itself needs, not leftovers;
  * the dense kernel uses the same tile config autotuner.py picked, rather
    than a hard-coded block size, so the comparison is the tuned kernel.
"""

import time

import torch

from baseline_attention import (
    naive_attention, sdpa_attention, QKVProjection, OutputProjection,
    naive_attention_module, fused_attention_module,
)
from triton_fused_attention import fused_attention

try:
    from autotuner import autotune, probe_gpu
    HAS_AUTOTUNE = True
except Exception:
    HAS_AUTOTUNE = False
    autotune = probe_gpu = None


def flops_for_attention(batch, heads, seq_len, head_dim):
    # QK^T and P@V are each 2 * B * H * N^2 * D FLOPs (multiply + add).
    return 4 * batch * heads * (seq_len ** 2) * head_dim


@torch.inference_mode()
def benchmark_fn(fn, *args, warmup=10, iters=50):
    for _ in range(warmup):
        fn(*args)
    torch.cuda.synchronize()
    baseline_bytes = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()

    start = time.perf_counter()
    for _ in range(iters):
        fn(*args)
    torch.cuda.synchronize()
    elapsed = (time.perf_counter() - start) / iters

    peak_mem_mb = (torch.cuda.max_memory_allocated() - baseline_bytes) / (1024 ** 2)
    return elapsed, peak_mem_mb


def run():
    # Detect the optional hand-written CUDA extension lazily -- resolving
    # cuda_ext.HAS_EXT can trigger a JIT build, which we only want to pay
    # for on a real GPU run, not at import time.
    try:
        import cuda_ext
        has_cuda_ext = bool(cuda_ext.HAS_EXT)
    except Exception:
        has_cuda_ext = False

    assert torch.cuda.is_available(), "Benchmark requires a CUDA GPU."
    device = "cuda"
    batch, heads = 4, 8
    head_dim = 64
    seq_lens = [512, 1024, 2048, 4096, 8192]

    # Naive attention materializes a (B, H, N, N) fp32 matrix: 4*B*H*N^2 bytes.
    # On a 4 GB card that blows up quickly, so cap the sizes we even try.
    total_bytes = torch.cuda.get_device_properties(0).total_memory
    naive_budget = int(0.35 * total_bytes)

    if HAS_AUTOTUNE:
        gpu = probe_gpu()
        print(f"GPU: {gpu.name} (sm_{gpu.compute_capability[0]}{gpu.compute_capability[1]}), "
              f"{gpu.sm_count} SMs, {total_bytes / 1024**3:.1f} GiB total")
    else:
        print(f"GPU total memory: {total_bytes / 1024**3:.1f} GiB")

    print(f"{'seq_len':>8} | {'impl':>14} | {'latency(ms)':>12} | {'TFLOPS':>8} | {'peak_mem(MB)':>12}")
    print("-" * 70)

    # End-to-end block: QKV projection -> attention -> output projection.
    # The per-kernel rows below show *why* fusion helps; this block answers
    # the problem statement's literal "outperforms the naive PyTorch
    # attention implementation" at the granularity it implies. Built once
    # (embed_dim = heads * head_dim) and reused across sequence lengths.
    embed_dim = heads * head_dim
    qkv_proj = QKVProjection(embed_dim, heads).to(device=device, dtype=torch.float16)
    out_proj = OutputProjection(embed_dim).to(device=device, dtype=torch.float16)

    def flops_e2e(batch, seq_len, heads, head_dim, embed_dim):
        # QKV projection: 2 * B * N * (E * 3E); output projection: 2 * B * N * E^2;
        # attention core: 4 * B * H * N^2 * D. (Multiply-add counted as 2.)
        proj = 2 * batch * seq_len * (embed_dim * 3 * embed_dim)
        out = 2 * batch * seq_len * (embed_dim * embed_dim)
        attn = flops_for_attention(batch, heads, seq_len, head_dim)
        return proj + out + attn

    print("\n--- end-to-end attention block (projection -> attention -> projection) ---")
    print(f"{'seq_len':>8} | {'impl':>16} | {'latency(ms)':>12} | {'peak_mem(MB)':>12}")
    print("-" * 62)

    for n in seq_lens:
        torch.manual_seed(0)
        x = torch.randn(batch, n, embed_dim, device=device, dtype=torch.float16)

        if HAS_AUTOTUNE:
            # Autotune on a representative q/k/v for this shape.
            qq = torch.randn(batch, heads, n, head_dim, device=device, dtype=torch.float16)
            cfg = autotune(fused_attention, qq, qq, qq, head_dim=head_dim)
            del qq; torch.cuda.empty_cache()
            fused_kernel = (lambda q, k, v, causal=False, c=cfg:
                            fused_attention(q, k, v, causal=causal, block_m=c.block_m,
                                            block_n=c.block_n, num_warps=c.num_warps,
                                            num_stages=c.num_stages))
        else:
            fused_kernel = lambda q, k, v, causal=False: fused_attention(q, k, v, causal=causal)

        e2e_impls = [
            ("naive e2e",
             lambda x=x: naive_attention_module(x, qkv_proj, naive_attention, out_proj)),
            ("fused e2e (fp16)",
             lambda x=x: fused_attention_module(x, qkv_proj, fused_kernel, out_proj)),
        ]

        # Naive e2e materializes an N x N fp32 matrix too; skip huge sizes.
        if 4 * batch * heads * n * n > naive_budget:
            e2e_impls = e2e_impls[1:]

        for name, fn in e2e_impls:
            try:
                latency, peak_mem = benchmark_fn(fn)
                print(f"{n:>8} | {name:>16} | {latency*1000:>12.3f} | {peak_mem:>12.1f}")
            except torch.cuda.OutOfMemoryError:
                print(f"{n:>8} | {name:>16} | {'OOM':>12} | {'-':>12}")
                torch.cuda.empty_cache()
        print("-" * 62)

    print("\n--- per-kernel attention core (shows *why* fusion helps) ---")
    print(f"{'seq_len':>8} | {'impl':>14} | {'latency(ms)':>12} | {'TFLOPS':>8} | {'peak_mem(MB)':>12}")
    print("-" * 70)

    for n in seq_lens:
        torch.manual_seed(0)
        q16 = torch.randn(batch, heads, n, head_dim, device=device, dtype=torch.float16)
        k16 = torch.randn(batch, heads, n, head_dim, device=device, dtype=torch.float16)
        v16 = torch.randn(batch, heads, n, head_dim, device=device, dtype=torch.float16)

        total_flops = flops_for_attention(batch, heads, n, head_dim)

        # Autotune the dense kernel once per shape and reuse the config.
        if HAS_AUTOTUNE:
            cfg = autotune(fused_attention, q16, k16, v16, head_dim=head_dim)
            triton_fn = (lambda qq=q16, kk=k16, vv=v16, c=cfg:
                         fused_attention(qq, kk, vv, block_m=c.block_m,
                                         block_n=c.block_n, num_warps=c.num_warps,
                                         num_stages=c.num_stages))
        else:
            triton_fn = lambda qq=q16, kk=k16, vv=v16: fused_attention(qq, kk, vv)

        impls = [
            ("sdpa (fp16)", sdpa_attention, (q16, k16, v16)),
            ("triton_fused", triton_fn, ()),
        ]

        # Only show naive attention for sizes whose N x N fp32 matrix fits.
        naive_matrix_bytes = 4 * batch * heads * n * n
        if naive_matrix_bytes <= naive_budget:
            q32, k32, v32 = q16.float(), k16.float(), v16.float()
            impls.insert(0, ("naive (fp32)", naive_attention, (q32, k32, v32)))
        else:
            print(f"{n:>8} | {'naive (fp32)':>14} | {'skipped':>12} | "
                  f"{'-':>8} | {'>GPU budget':>12}")

        if has_cuda_ext and head_dim in (32, 64, 128):
            q32, k32, v32 = q16.float(), k16.float(), v16.float()
            impls.append(("cuda_custom", cuda_ext.forward, (q32, k32, v32, False)))

        for name, fn, args in impls:
            try:
                latency, peak_mem = benchmark_fn(fn, *args)
                tflops = total_flops / latency / 1e12
                print(f"{n:>8} | {name:>14} | {latency*1000:>12.3f} | {tflops:>8.2f} | {peak_mem:>12.1f}")
            except torch.cuda.OutOfMemoryError:
                print(f"{n:>8} | {name:>14} | {'OOM':>12} | {'-':>8} | {'-':>12}")
                torch.cuda.empty_cache()

        del q16, k16, v16
        torch.cuda.empty_cache()
        print("-" * 70)


if __name__ == "__main__":
    run()
