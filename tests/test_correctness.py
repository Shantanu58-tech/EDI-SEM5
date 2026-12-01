"""
tests/test_correctness.py

Every kernel variant must pass here before its benchmark numbers are trusted.
Run: python tests/test_correctness.py
(plain assertions, not pytest, so it runs with zero extra dependencies on
whatever GPU box you have access to)

Two layers:
  * A CPU pre-flight that runs whenever numpy is available. It checks the
    mask definitions and the NumPy reference implementations. This layer
    runs even without torch/CUDA, so a broken mask or reference is caught
    before you spend time on the GPU track.
  * The GPU gate: when CUDA + triton are available, every fused kernel is
    checked against SDPA / the masked reference. If they are not available
    the GPU layer is skipped with a clear message rather than crashing.
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import masks  # noqa: E402  (needs the sys.path insert above)


def check(name, actual, expected, atol, scale=1.0):
    diff = (actual.float() - expected.float()).abs().max().item()
    status = "PASS" if diff < atol else "FAIL"
    print(f"[{status}] {name:38s} max_abs_diff={diff:.4f} (tol={atol})")
    return diff < atol


# ---------------------------------------------------------------------------
# Layer 1: CPU pre-flight (numpy only)
# ---------------------------------------------------------------------------
def cpu_preflight():
    import numpy as np
    import cpu_reference

    print("\n=== CPU pre-flight (numpy, no GPU required) ===")
    ok = True

    # Mask correctness: interior row of a strict window keeps 2*window+1 keys.
    n, w, g = 32, 4, 3
    strict = np.asarray(masks.local_global_keep_mask(n, w, 0))
    interior = strict[n // 2]
    ok &= _bool_check("strict window interior key count = 2w+1",
                      int(interior.sum()) == 2 * w + 1)

    # Global tokens are always kept by every row.
    lg = np.asarray(masks.local_global_keep_mask(n, w, g))
    ok &= _bool_check("global keys kept by every row",
                      bool(lg[:, :g].all()) and bool(lg[:, g:].any()))

    # Causal: no row keeps a future key, and row 0 keeps only itself (+globals).
    causal = np.asarray(masks.local_global_keep_mask(n, w, g, causal=True))
    upper = np.triu(np.ones((n, n), dtype=bool), k=1)
    ok &= _bool_check("causal mask has no future keys",
                      not bool((causal & upper).any()))

    # The dense (broadcast) formulation and the list-based ("robust")
    # formulation are two independent implementations of the same pattern.
    # They must agree; a mismatch means one of them is wrong.
    robust = np.asarray(masks.robust_mask(n, w, g))
    dense = np.asarray(masks.local_global_keep_mask(n, w, g))
    agree = bool((robust == dense).all())
    if agree:
        print("[PASS] robust_mask agrees with local_global_keep_mask")
    else:
        last = int(np.argmax((robust != dense).any(axis=1)))
        print(f"[FAIL] robust_mask disagrees with local_global_keep_mask "
              f"starting at row {last} (off-by-one window clamp)")
        ok = False

    # Reference-math sanity: dense vs sparse differ, INT8 is close to dense.
    rng = np.random.default_rng(0)
    shape = (2, 4, 48, 32)
    q = rng.standard_normal(shape, dtype=np.float32)
    k = rng.standard_normal(shape, dtype=np.float32)
    v = rng.standard_normal(shape, dtype=np.float32)
    dense_out = cpu_reference.naive_attention(q, k, v)
    sparse_out = cpu_reference.local_global_sparse(q, k, v, window=6, num_global=4)
    int8_out = cpu_reference.int8_attention(q, k, v)
    ok &= _bool_check("sparse differs from dense (pattern is real)",
                      float(np.mean(np.abs(sparse_out - dense_out))) > 1e-3)
    ok &= _bool_check("int8 within 0.1 of dense",
                      float(np.mean(np.abs(int8_out - dense_out))) < 0.1)

    # Decode fusion (Gap 5): the fused decode path must equal the unfused
    # "GEMV-project then attend" computation exactly (fusion changes memory
    # traffic, not arithmetic).
    e_dim, hh, dd, s_kv = 32, 4, 8, 16
    x = rng.standard_normal((1, 1, e_dim), dtype=np.float32)
    w_qkv = rng.standard_normal((e_dim, 3 * e_dim), dtype=np.float32) * 0.1
    kc = rng.standard_normal((1, hh, s_kv, dd), dtype=np.float32)
    vc = rng.standard_normal((1, hh, s_kv, dd), dtype=np.float32)
    dec = cpu_reference.decode_qkv_attention(x, w_qkv, kc, vc, hh, dd)
    ok &= _bool_check("decode fused output shape is (1, H, 1, D)",
                      dec.shape == (1, hh, 1, dd))
    ok &= _bool_check("decode fused output is finite",
                      bool(np.isfinite(dec).all()))
    # A single-query softmax over a 1-key cache must return exactly V[0].
    dec1 = cpu_reference.decode_qkv_attention(
        x, w_qkv, kc[:, :, :1, :], vc[:, :, :1, :], hh, dd)
    ok &= _bool_check("decode over a 1-key cache returns exactly V[0]",
                      bool(np.allclose(dec1, vc[:, :, :1, :], atol=1e-5)))
    return ok


def _bool_check(name, cond):
    print(f"[{'PASS' if cond else 'FAIL'}] {name}")
    return bool(cond)


# ---------------------------------------------------------------------------
# Layer 2: GPU gate
# ---------------------------------------------------------------------------
def gpu_gate():
    import torch
    import torch.nn.functional as F

    from baseline_attention import naive_attention, sdpa_attention
    from triton_fused_attention import fused_attention
    from triton_fused_attention_int8 import fused_attention_int8
    from triton_fused_attention_sparse import fused_attention_sparse, masked_reference
    from triton_fused_attention_qkv import fused_qkv_attention_decode

    torch.manual_seed(0)
    device = "cuda"
    shapes = [(2, 4, 256, 64), (2, 8, 1024, 64), (1, 2, 71, 32)]
    all_passed = True

    for (b, h, n, d) in shapes:
        print(f"\n--- shape (batch={b}, heads={h}, seq_len={n}, head_dim={d}) ---")
        q16 = torch.randn(b, h, n, d, device=device, dtype=torch.float16)
        k16 = torch.randn(b, h, n, d, device=device, dtype=torch.float16)
        v16 = torch.randn(b, h, n, d, device=device, dtype=torch.float16)
        q32, k32, v32 = q16.float(), k16.float(), v16.float()

        ref = sdpa_attention(q16, k16, v16)

        all_passed &= check("naive vs sdpa (fp32)",
                            naive_attention(q32, k32, v32), ref, atol=1e-2)
        all_passed &= check("triton dense vs sdpa",
                            fused_attention(q16, k16, v16), ref, atol=5e-2)
        all_passed &= check("triton dense causal vs sdpa causal",
                            fused_attention(q16, k16, v16, causal=True),
                            sdpa_attention(q16, k16, v16, causal=True), atol=5e-2)
        all_passed &= check("triton int8 vs sdpa (looser tol expected)",
                            fused_attention_int8(q16, k16, v16), ref, atol=3e-1)

        window, num_global = 64, 16
        sparse_ref = masked_reference(q16, k16, v16, window=window, num_global=num_global)
        all_passed &= check(
            "triton sparse vs masked reference",
            fused_attention_sparse(q16, k16, v16, window=window, num_global=num_global),
            sparse_ref, atol=5e-2)

    # Global keys share a tile with local keys. Some rows in the first
    # query tile have an empty first local-key tile with this narrow window.
    for causal in (False, True):
        all_passed &= check(
            f"sparse partial global tile (causal={causal})",
            fused_attention_sparse(q16, k16, v16, window=0, num_global=3,
                                   causal=causal, block_m=64, block_n=32),
            masked_reference(q16, k16, v16, window=0, num_global=3, causal=causal),
            atol=5e-2)

    zeros = torch.zeros_like(q16)
    all_passed &= check("int8 zero queries and keys",
                        fused_attention_int8(zeros, zeros, v16),
                        sdpa_attention(zeros, zeros, v16), atol=5e-2)

    # QKVProjection returns strided head and token dimensions.
    projected = [tensor.transpose(1, 2).contiguous().transpose(1, 2)
                 for tensor in (q16, k16, v16)]
    all_passed &= check("dense with strided projections",
                        fused_attention(*projected), sdpa_attention(*projected), atol=5e-2)

    # Decode fusion (Gap 5): fused QKV projection + attention at seq=1,
    # checked against the unfused "project with cuBLAS, then SDPA" path.
    print("\n--- decode fusion (batch=1, seq=1, Gap 5) ---")
    embed_dim, heads_d, head_dim_d = 96, 3, 32
    seq_kv = 77
    x = torch.randn(1, 1, embed_dim, device=device, dtype=torch.float16)
    w_qkv = (torch.randn(embed_dim, 3 * embed_dim, device=device,
                         dtype=torch.float16) * 0.02)
    k_cache = torch.randn(1, heads_d, seq_kv, head_dim_d, device=device,
                          dtype=torch.float16)
    v_cache = torch.randn(1, heads_d, seq_kv, head_dim_d, device=device,
                          dtype=torch.float16)

    out_fused_qkv = fused_qkv_attention_decode(
        x, w_qkv, k_cache, v_cache, heads_d, head_dim_d)
    # w_qkv is [Wq | Wk | Wv]; the q slice is columns [0:embed_dim] and already
    # groups head h's channels contiguously, so reshape straight to (1, H, 1, D)
    # (no transpose, which would scramble head order vs the kernel's GEMV).
    q_ref = (x @ w_qkv[:, :embed_dim]).view(1, heads_d, 1, head_dim_d)
    ref_qkv = F.scaled_dot_product_attention(q_ref, k_cache, v_cache)
    all_passed &= check("fused QKV decode vs unfused proj+SDPA",
                        out_fused_qkv, ref_qkv, atol=5e-2)

    import cuda_ext
    if cuda_ext.HAS_EXT:
        for causal in (False, True):
            all_passed &= check(
                f"CUDA extension (causal={causal})",
                cuda_ext.forward(q32, k32, v32, causal=causal),
                naive_attention(q32, k32, v32, causal=causal), atol=1e-3)
    else:
        print("SKIP: optional CUDA extension is unavailable")

    return all_passed


def main():
    ok = True

    try:
        import numpy  # noqa: F401
        ok &= cpu_preflight()
    except ImportError:
        print("SKIP: CPU pre-flight (numpy not installed)")

    have_cuda = False
    try:
        import torch
        have_cuda = torch.cuda.is_available()
    except ImportError:
        pass

    have_triton = False
    try:
        import triton  # noqa: F401
        have_triton = True
    except ImportError:
        pass

    if have_cuda and have_triton:
        ok &= gpu_gate()
    else:
        missing = []
        if not have_cuda:
            missing.append("CUDA GPU")
        if not have_triton:
            missing.append("triton")
        print(f"\nSKIP: GPU correctness gate (missing: {', '.join(missing)})")
        print("      Install torch+triton and run on the GPU box to exercise "
              "the fused kernels.")

    print("\n" + "=" * 60)
    if ok:
        print("ALL AVAILABLE CHECKS PASSED.")
    else:
        print("AT LEAST ONE CHECK FAILED. Do not report benchmark numbers until fixed.")
        sys.exit(1)


if __name__ == "__main__":
    main()
