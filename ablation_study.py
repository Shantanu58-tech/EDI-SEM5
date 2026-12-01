"""
ablation_study.py

Produces the full results grid the report/paper draws its plots and tables
from: (kernel variant) x (sequence length), reporting latency, TFLOPS,
peak memory, and -- for the approximate variants -- accuracy delta vs the
fp16 SDPA reference. This is deliberately separate from benchmark.py, which
is the quick headline-numbers script; this one is the "full evidence" run,
meant to take longer and be run once before writing up results.

Run: python ablation_study.py
Output: ablation_results.csv in the current directory.
        Feed that CSV to plot_results.py to build the report's figures.
"""

import csv
import os
import time

import torch
import torch.nn.functional as F

from triton_fused_attention import fused_attention
from autotuner import autotune, probe_gpu

# The approximate/extension kernels are imported lazily inside run() so a
# missing or partially-working variant cannot prevent the rest of the grid
# (or even importing this module) from working.


def flops_dense(batch, heads, seq_len, head_dim):
    return 4 * batch * heads * (seq_len ** 2) * head_dim


def flops_sparse(batch, heads, seq_len, head_dim, window, num_global):
    """
    Count effective FLOPs from valid query-key pairs. The GPU also
    computes masked entries within the tiles it visits.
    """
    global_end = min(num_global, seq_len)
    pairs = sum(
        global_end + max(0, min(seq_len, row + window + 1) - max(global_end, row - window))
        for row in range(seq_len)
    )
    return 4 * batch * heads * pairs * head_dim


@torch.inference_mode()
def time_fn(fn, *args, warmup=10, iters=30):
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
    assert torch.cuda.is_available()
    device = "cuda"
    gpu = probe_gpu()

    # Import the optional variants here (not at module import) so one broken
    # variant degrades to a skipped row instead of killing the whole run.
    try:
        from triton_fused_attention_int8 import fused_attention_int8
    except Exception:
        fused_attention_int8 = None
    try:
        from triton_fused_attention_sparse import fused_attention_sparse
    except Exception:
        fused_attention_sparse = None
    try:
        from triton_fused_attention_qkv import fused_qkv_attention_decode
    except Exception:
        fused_qkv_attention_decode = None

    total_gib = torch.cuda.get_device_properties(0).total_memory / 1024 ** 3
    print(f"Running ablation on: {gpu.name} ({total_gib:.1f} GiB total)")

    batch, heads, head_dim = 4, 8, 64
    window, num_global = 128, 32

    # Skip sequence lengths whose dense fp16 tensors + workspace won't fit.
    # Rule of thumb: Q/K/V/O are 4 * B*H*N*D * 2 bytes; the dense kernel also
    # keeps tile scratch, and torch caches allocations. Cap at ~2 GiB of
    # tensors on a 4 GiB card so the run doesn't die partway through.
    seq_lens = [512, 1024, 2048, 4096, 8192]
    byte_budget = int(0.5 * torch.cuda.get_device_properties(0).total_memory)

    rows = []
    for n in seq_lens:
        tensor_bytes = 4 * batch * heads * n * head_dim * 2  # q,k,v,out fp16
        if tensor_bytes > byte_budget:
            print(f"seq_len={n:>5} | skipped: {tensor_bytes/1024**2:.0f} MiB of "
                  f"tensors exceeds the {byte_budget/1024**2:.0f} MiB budget on this GPU")
            continue

        torch.manual_seed(0)
        q = torch.randn(batch, heads, n, head_dim, device=device, dtype=torch.float16)
        k = torch.randn(batch, heads, n, head_dim, device=device, dtype=torch.float16)
        v = torch.randn(batch, heads, n, head_dim, device=device, dtype=torch.float16)

        ref = F.scaled_dot_product_attention(q, k, v)
        total_flops = flops_dense(batch, heads, n, head_dim)
        sparse_flops = flops_sparse(batch, heads, n, head_dim, window, num_global)

        # Use the autotuner's best config for the dense kernel at this shape.
        cfg = autotune(fused_attention, q, k, v, head_dim=head_dim)
        dense_kwargs = dict(block_m=cfg.block_m, block_n=cfg.block_n,
                            num_warps=cfg.num_warps, num_stages=cfg.num_stages)

        variants = {
            "sdpa_fp16": (lambda: F.scaled_dot_product_attention(q, k, v), total_flops),
            "triton_dense_fp16": (lambda: fused_attention(q, k, v, **dense_kwargs), total_flops),
        }
        if fused_attention_int8 is not None:
            variants["triton_int8"] = (
                lambda: fused_attention_int8(q, k, v), total_flops)
        if fused_attention_sparse is not None:
            # TFLOPS is reported against the *sparse* FLOP count (keys actually
            # attended), not the dense count -- see flops_sparse().
            variants["triton_sparse_w128_g32"] = (
                lambda: fused_attention_sparse(q, k, v, window=window,
                                               num_global=num_global),
                sparse_flops)

        for name, (fn, flops) in variants.items():
            try:
                latency, peak_mem = time_fn(fn)
                out = fn()
                acc_err = (out.float() - ref.float()).abs().mean().item()
                tflops = flops / latency / 1e12
                rows.append({
                    "gpu": gpu.name,
                    "seq_len": n,
                    "variant": name,
                    "latency_ms": round(latency * 1000, 4),
                    "tflops": round(tflops, 3),
                    "peak_mem_mb": round(peak_mem, 1),
                    "mean_abs_err_vs_fp16_sdpa": round(acc_err, 5),
                })
                print(f"seq_len={n:>5} | {name:25s} | {latency*1000:8.3f} ms | "
                      f"{tflops:7.2f} TFLOPS | {peak_mem:7.1f} MB | err={acc_err:.5f}")
            except torch.cuda.OutOfMemoryError:
                rows.append({"gpu": gpu.name, "seq_len": n, "variant": name,
                             "latency_ms": "OOM", "tflops": "-", "peak_mem_mb": "OOM",
                             "mean_abs_err_vs_fp16_sdpa": "-"})
                print(f"seq_len={n:>5} | {name:25s} | OOM")
                torch.cuda.empty_cache()

        del q, k, v, ref
        torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # Decode-mode sweep (Gap 5): batch=1, seq=1, fusing QKV projection into
    # the attention kernel. This is a different workload shape from the
    # prefill sweep above, so it gets its own section; its `seq_len` column
    # is the KV-cache length (the context the single decode token attends
    # over), and every row is tagged `phase=decode` so the report and
    # plot_results.py can separate it from the prefill rows.
    # ------------------------------------------------------------------
    print("\n--- decode mode (batch=1, seq=1, fused QKV projection) ---")
    embed_dim = 8 * 32                       # num_heads * head_dim
    dec_heads, dec_head_dim = 8, 32
    w_qkv = (torch.randn(embed_dim, 3 * embed_dim, device=device,
                         dtype=torch.float16) * 0.02)
    x = torch.randn(1, 1, embed_dim, device=device, dtype=torch.float16)

    for klen in [512, 1024, 2048, 4096]:
        kv_bytes = 2 * dec_heads * klen * dec_head_dim * 2  # K+V, fp16
        if kv_bytes > byte_budget:
            print(f"kv_len={klen:>5} | skipped: KV cache exceeds GPU budget")
            continue

        k_cache = torch.randn(1, dec_heads, klen, dec_head_dim, device=device,
                              dtype=torch.float16)
        v_cache = torch.randn(1, dec_heads, klen, dec_head_dim, device=device,
                              dtype=torch.float16)

        # Reference: unfused GEMV projection + SDPA for the single query.
        def unfused_decode():
            q = (x @ w_qkv[:, :embed_dim]).view(1, dec_heads, 1, dec_head_dim)
            return F.scaled_dot_product_attention(q, k_cache, v_cache)

        def fused_decode():
            return fused_qkv_attention_decode(
                x, w_qkv, k_cache, v_cache, dec_heads, dec_head_dim)

        # Decode attention FLOPs: query projection (2 * E * E) + attention
        # (2 * 2 * H * klen * D). Batch is 1 and query length is 1.
        dec_flops = 2 * embed_dim ** 2 + 4 * dec_heads * klen * dec_head_dim

        ref_dec = unfused_decode()
        decode_variants = [("decode_unfused_qkv_sdpa", unfused_decode)]
        if fused_qkv_attention_decode is not None:
            decode_variants.append(("decode_fused_qkv", fused_decode))
        for name, fn in decode_variants:
            try:
                latency, peak_mem = time_fn(fn)
                out = fn()
                acc_err = (out.float() - ref_dec.float()).abs().mean().item()
                tflops = dec_flops / latency / 1e12
                rows.append({
                    "gpu": gpu.name, "seq_len": klen, "variant": name,
                    "latency_ms": round(latency * 1000, 4),
                    "tflops": round(tflops, 3),
                    "peak_mem_mb": round(peak_mem, 1),
                    "mean_abs_err_vs_fp16_sdpa": round(acc_err, 5),
                    "phase": "decode",
                })
                print(f"kv_len={klen:>5} | {name:25s} | {latency*1000:8.3f} ms | "
                      f"{tflops:7.2f} TFLOPS | {peak_mem:7.1f} MB | err={acc_err:.5f}")
            except torch.cuda.OutOfMemoryError:
                rows.append({"gpu": gpu.name, "seq_len": klen, "variant": name,
                             "latency_ms": "OOM", "tflops": "-", "peak_mem_mb": "OOM",
                             "mean_abs_err_vs_fp16_sdpa": "-", "phase": "decode"})
                print(f"kv_len={klen:>5} | {name:25s} | OOM")
                torch.cuda.empty_cache()

        del k_cache, v_cache
        torch.cuda.empty_cache()

    # Ensure every row has the phase column (prefill rows added above lack it),
    # so the CSV has a uniform schema.
    for r in rows:
        r.setdefault("phase", "prefill")

    if not rows:
        print("\nNo rows produced -- this GPU is too small for every configured "
              "sequence length. Lower `seq_lens` / `batch` / `heads` at the top "
              "of run() and retry.")
        return

    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "ablation_results.csv")
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nWrote {out_path}")
    print("Next: python plot_results.py  ->  plots/ (latency, TFLOPS, memory, accuracy)")


if __name__ == "__main__":
    run()
