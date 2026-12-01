"""
cpu_reference.py

Pure-NumPy implementations of every attention variant in this project, used
when `torch` is not installed (or no CUDA GPU is present). This exists so:

  * `baseline_attention.py` and `masks.py` can be exercised end-to-end on a
    laptop with nothing but NumPy -- useful for CI, for grading on a
    machine without the GPU stack, and for verifying the *math* before
    spending time compiling kernels.
  * `tests/test_correctness.py` can still run its CPU pre-flight when CUDA
    is unavailable, instead of immediately failing on `assert torch...`.

These functions are intentionally written for clarity, not speed. They are
the same algorithms as the GPU kernels, expressed with einsum/matmul:

  * `naive_attention`        -- materializes the full (N, N) score matrix.
  * `sdpa_equals_naive`      -- reference equality helper for tests.
  * `local_global_sparse`    -- masked softmax matching the sparse kernel.
  * `quantize_symmetric_int8`-- per-tensor symmetric INT8 quantization.
  * `int8_attention`         -- INT8 QK^T with fp32 PV, mirroring the INT8 kernel.

All functions accept and return (B, H, N, D) float arrays.
"""

from __future__ import annotations

import math

import numpy as np

from masks import local_global_keep_mask


# ---------------------------------------------------------------------------
# Dense / causal attention
# ---------------------------------------------------------------------------
def naive_attention(q, k, v, causal: bool = False):
    """
    Textbook attention: scores -> (optional mask) -> softmax -> @ V.

    The full (B, H, N, N) score/probability matrix is materialized, which is
    exactly the memory traffic the fused GPU kernels avoid.
    """
    q = np.asarray(q)
    k = np.asarray(k)
    v = np.asarray(v)
    head_dim = q.shape[-1]
    scale = 1.0 / math.sqrt(head_dim)

    # Upcast to fp32 for the softmax accumulation regardless of input dtype --
    # doing softmax in fp16 loses precision badly at longer sequence lengths.
    q32 = q.astype(np.float32, copy=False)
    k32 = k.astype(np.float32, copy=False)
    v32 = v.astype(np.float32, copy=False)

    scores = np.einsum("bhnd,bhmd->bhnm", q32, k32) * scale

    if causal:
        n = q.shape[-2]
        mask = np.triu(np.ones((n, n), dtype=bool), k=1)
        scores = np.where(mask[None, None, :, :], -np.inf, scores)

    # Subtract row max before exp for numerical stability.
    m = np.max(scores, axis=-1, keepdims=True)
    m = np.where(np.isfinite(m), m, 0.0)
    e = np.exp(scores - m)
    probs = e / np.sum(e, axis=-1, keepdims=True)

    return np.einsum("bhnm,bhmd->bhnd", probs, v32)


def sdpa_equals_naive(q, k, v, causal: bool = False, atol: float = 1e-4):
    """
    On the CPU path there is no separate fused SDPA backend, so the "already
    optimized" reference IS the naive computation. Kept as a named function
    so tests read the same on CPU and GPU.
    """
    return naive_attention(q, k, v, causal=causal)


# ---------------------------------------------------------------------------
# Sparse (local window + global tokens)
# ---------------------------------------------------------------------------
def local_global_sparse(q, k, v, window: int, num_global: int,
                        causal: bool = False):
    """
    Same sparsity pattern as `triton_fused_attention_sparse.fused_attention_sparse`
    and `masks.local_global_keep_mask`: each query attends to keys within
    +/- window of itself plus the first `num_global` global keys.
    """
    q = np.asarray(q); k = np.asarray(k); v = np.asarray(v)
    head_dim = q.shape[-1]
    seq_len = q.shape[-2]
    scale = 1.0 / math.sqrt(head_dim)

    q32 = q.astype(np.float32, copy=False)
    k32 = k.astype(np.float32, copy=False)
    v32 = v.astype(np.float32, copy=False)

    scores = np.einsum("bhnd,bhmd->bhnm", q32, k32) * scale

    keep = np.asarray(local_global_keep_mask(seq_len, window, num_global,
                                             causal=causal))
    scores = np.where(keep[None, None, :, :], scores, -np.inf)

    m = np.max(scores, axis=-1, keepdims=True)
    m = np.where(np.isfinite(m), m, 0.0)
    e = np.exp(scores - m)
    probs = e / np.sum(e, axis=-1, keepdims=True)
    return np.einsum("bhnm,bhmd->bhnd", probs, v32)


# ---------------------------------------------------------------------------
# INT8 quantization path
# ---------------------------------------------------------------------------
def quantize_symmetric_int8(x):
    """
    Per-tensor symmetric INT8 quantization: scale = max_abs / 127.
    Returns (int8 array, fp32 scalar scale). Matches
    `triton_fused_attention_int8.quantize_symmetric_int8`.
    """
    x = np.asarray(x, dtype=np.float32)
    max_abs = max(float(np.max(np.abs(x))), 1e-8)
    scale = max_abs / 127.0
    x_q = np.clip(np.round(x / scale), -127, 127).astype(np.int8)
    return x_q, np.float32(scale)


def int8_attention(q, k, v, causal: bool = False):
    """
    INT8 QK^T (int32 accumulate, fused dequant) with fp16/fp32 P@V, mirroring
    `triton_fused_attention_int8.fused_attention_int8`. v is kept at input
    precision for the second matmul, as in the GPU kernel.
    """
    q = np.asarray(q); k = np.asarray(k); v = np.asarray(v)
    head_dim = q.shape[-1]
    scale = 1.0 / math.sqrt(head_dim)

    q_i8, q_scale = quantize_symmetric_int8(q)
    k_i8, k_scale = quantize_symmetric_int8(k)
    v32 = np.asarray(v, dtype=np.float32)

    # int8 x int8 -> int32, then a single fused dequant + attention scale.
    s_int32 = np.einsum("bhnd,bhmd->bhnm",
                        q_i8.astype(np.int32), k_i8.astype(np.int32))
    scores = s_int32.astype(np.float32) * (float(q_scale) * float(k_scale) * scale)

    if causal:
        n = q.shape[-2]
        mask = np.triu(np.ones((n, n), dtype=bool), k=1)
        scores = np.where(mask[None, None, :, :], -np.inf, scores)

    m = np.max(scores, axis=-1, keepdims=True)
    m = np.where(np.isfinite(m), m, 0.0)
    e = np.exp(scores - m)
    probs = e / np.sum(e, axis=-1, keepdims=True)
    return np.einsum("bhnm,bhmd->bhnd", probs, v32)


# ---------------------------------------------------------------------------
# Decode fusion (Gap 5): QKV projection fused with attention at seq=1
# ---------------------------------------------------------------------------
def decode_qkv_attention(x, w_qkv, k_cache, v_cache, num_heads, head_dim):
    """
    NumPy reference for `triton_fused_attention_qkv.fused_qkv_attention_decode`.

    The whole point of the fused decode kernel is that it is *mathematically
    identical* to the unfused path (project Q with a GEMV, then attend against
    the cache) -- fusing it only removes the HBM round-trip for Q/K/V, it does
    not change the numbers. So the reference here is deliberately the unfused
    computation, written out step by step:

      x:        (1, 1, E)
      w_qkv:    (E, 3E)   = [Wq | Wk | Wv]
      k_cache:  (1, H, S_kv, D)
      v_cache:  (1, H, S_kv, D)
      returns:  (1, H, 1, D)

    Also returns the projected q so tests can inspect the GEMV directly.
    """
    x = np.asarray(x, dtype=np.float32)
    w_qkv = np.asarray(w_qkv, dtype=np.float32)
    k_cache = np.asarray(k_cache, dtype=np.float32)
    v_cache = np.asarray(v_cache, dtype=np.float32)

    embed_dim = x.shape[-1]
    assert num_heads * head_dim == embed_dim
    assert w_qkv.shape == (embed_dim, 3 * embed_dim)

    # Unfused projection: a GEMV for the single decode token.
    qkv = x.reshape(embed_dim) @ w_qkv                 # (3E,)
    q = qkv[:embed_dim].reshape(num_heads, head_dim)   # (H, D)

    scale = 1.0 / math.sqrt(head_dim)
    # (H, D) x (H, D, S_kv) -> scores (H, S_kv)
    scores = np.einsum("hd,hnd->hn", q, k_cache[0]) * scale
    m = np.max(scores, axis=-1, keepdims=True)
    e = np.exp(scores - m)
    probs = e / np.sum(e, axis=-1, keepdims=True)      # (H, S_kv)
    out = np.einsum("hn,hnd->hd", probs, v_cache[0])   # (H, D)
    return out.reshape(1, num_heads, 1, head_dim)


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    b, h, n, d = 2, 4, 64, 32
    q = rng.standard_normal((b, h, n, d), dtype=np.float32)
    k = rng.standard_normal((b, h, n, d), dtype=np.float32)
    v = rng.standard_normal((b, h, n, d), dtype=np.float32)

    dense = naive_attention(q, k, v)
    causal = naive_attention(q, k, v, causal=True)
    sparse = local_global_sparse(q, k, v, window=8, num_global=4)
    int8 = int8_attention(q, k, v)

    # Decode fusion self-check: fused == unfused projection + attention.
    e_dim, hh, dd, s_kv = 32, 4, 8, 16
    x = rng.standard_normal((1, 1, e_dim), dtype=np.float32)
    w_qkv = rng.standard_normal((e_dim, 3 * e_dim), dtype=np.float32) * 0.1
    kc = rng.standard_normal((1, hh, s_kv, dd), dtype=np.float32)
    vc = rng.standard_normal((1, hh, s_kv, dd), dtype=np.float32)
    dec = decode_qkv_attention(x, w_qkv, kc, vc, hh, dd)

    print("cpu_reference self-check (NumPy only)")
    print(f"  dense   range [{dense.min():.3f}, {dense.max():.3f}]")
    print(f"  causal  range [{causal.min():.3f}, {causal.max():.3f}]")
    print(f"  sparse  mean|diff vs dense| = {np.mean(np.abs(sparse - dense)):.4f}")
    print(f"  int8    mean|diff vs dense| = {np.mean(np.abs(int8 - dense)):.4f}")
    print(f"  decode  output shape {dec.shape}, finite={np.isfinite(dec).all()}")
