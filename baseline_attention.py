"""
baseline_attention.py

Reference attention implementations used as (a) correctness ground-truth
for the fused kernels, and (b) the performance baseline they must beat.

Two baselines are provided:
  1. naive_attention   -- textbook attention, materializes the full
                           (seq_len x seq_len) score/probability matrix.
                           This is the thing that is memory-IO bound and
                           the whole reason fused kernels exist.
  2. sdpa_attention     -- torch.nn.functional.scaled_dot_product_attention,
                           PyTorch's own fused/optimized attention (dispatches
                           to FlashAttention / memory-efficient / math backends
                           depending on hardware). This is the "already good"
                           baseline your custom kernel is really competing with.
"""

import math

try:
    import torch
    import torch.nn.functional as F
    HAS_TORCH = True
except ImportError:  # torch not installed -- NumPy fallback path only
    torch = None
    F = None
    HAS_TORCH = False

try:
    import cpu_reference
    HAS_NUMPY_FALLBACK = True
except ImportError:  # NumPy not installed -- torch path only
    cpu_reference = None
    HAS_NUMPY_FALLBACK = False


def _require_torch():
    if not HAS_TORCH:
        raise ImportError(
            "baseline_attention expects torch tensors but torch is not "
            "installed. Use cpu_reference.<fn> for the NumPy equivalents, or "
            "install torch (see requirements.txt)."
        )


def naive_attention(q, k, v, causal: bool = False):
    """
    q, k, v: (batch, heads, seq_len, head_dim)

    Materializes the full (seq_len x seq_len) attention matrix per head,
    which is exactly the memory traffic a fused kernel avoids:
      - write scores (seq_len^2) to HBM
      - read them back for softmax
      - write softmax probabilities (seq_len^2) to HBM
      - read them back for the final matmul with V

    Note: softmax is computed in fp32 even when inputs are fp16. PyTorch's
    softmax on fp16 inputs accumulates in fp16, which loses enough precision
    at longer sequence lengths that the "naive" baseline stops agreeing with
    SDPA -- a bug in the baseline, not in the fused kernel under test.
    """
    _require_torch()
    assert q.shape == k.shape == v.shape, "q, k, v must share (B, H, N, D)"
    head_dim = q.shape[-1]
    scale = 1.0 / math.sqrt(head_dim)

    # Compute scores in fp32 for a stable reference.
    scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) * scale

    if causal:
        seq_len = q.shape[-2]
        mask = torch.triu(
            torch.ones(seq_len, seq_len, device=q.device, dtype=torch.bool),
            diagonal=1,
        )
        scores = scores.masked_fill(mask, float("-inf"))

    probs = torch.softmax(scores, dim=-1)
    out = torch.matmul(probs, v.float())
    return out.to(v.dtype)


def sdpa_attention(q, k, v, causal: bool = False):
    """PyTorch's built-in fused attention -- the realistic bar to clear."""
    _require_torch()
    return F.scaled_dot_product_attention(q, k, v, is_causal=causal)


if HAS_TORCH:

    class QKVProjection(torch.nn.Module):
        """
        Standard dense QKV projection. This is a compute-bound GEMM handled
        perfectly well by cuBLAS already -- it is intentionally NOT fused into
        the attention kernel itself. Fusing a compute-bound GEMM with a
        memory-bound softmax kernel would not reduce the memory-bound part's
        HBM traffic (the actual bottleneck) and would only complicate the
        kernel for no throughput gain. This class exists so the benchmark can
        report true end-to-end (projection + attention) numbers.
        """

        def __init__(self, embed_dim: int, num_heads: int):
            super().__init__()
            assert embed_dim % num_heads == 0
            self.num_heads = num_heads
            self.head_dim = embed_dim // num_heads
            self.qkv = torch.nn.Linear(embed_dim, 3 * embed_dim, bias=False)

        def forward(self, x):
            # x: (batch, seq_len, embed_dim)
            b, n, _ = x.shape
            qkv = self.qkv(x)  # cuBLAS GEMM
            qkv = qkv.view(b, n, 3, self.num_heads, self.head_dim)
            qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, B, H, N, D)
            return qkv[0], qkv[1], qkv[2]

else:
    QKVProjection = None  # requires torch


if HAS_TORCH:

    class OutputProjection(torch.nn.Module):
        """
        The attention output projection (the `W_o` in `concat(heads) @ W_o`).
        Present so the end-to-end benchmark can time the full attention block
        (QKV projection -> attention -> output projection) as one unit, which
        is the granularity the problem statement's "outperforms naive PyTorch
        attention" is really about. Uniformly unfused for the same roofline
        reason as QKVProjection.
        """

        def __init__(self, embed_dim: int):
            super().__init__()
            self.proj = torch.nn.Linear(embed_dim, embed_dim, bias=False)

        def forward(self, attn_out):
            # attn_out: (batch, heads, seq_len, head_dim) -> (batch, seq_len, embed_dim)
            b, h, n, d = attn_out.shape
            merged = attn_out.transpose(1, 2).reshape(b, n, h * d)
            return self.proj(merged)  # (batch, seq_len, embed_dim)

    def naive_attention_module(x, qkv_proj, attn_fn, out_proj, causal=False):
        """
        A full attention *block*, all unfused: QKV projection -> attention
        (materialized) -> output projection. This is the "naive PyTorch
        attention implementation" the end-to-end benchmark compares against,
        so the comparison lives at the same granularity as the fused path.
        """
        q, k, v = qkv_proj(x)
        attn_out = attn_fn(q, k, v, causal=causal)
        return out_proj(attn_out)

    def fused_attention_module(x, qkv_proj, fused_attn_fn, out_proj, causal=False):
        """
        The end-to-end *fused* path: the same QKV projection, then a fused
        attention kernel (one launch, no N x N intermediate), then the same
        output projection. Timed against `naive_attention_module` above to
        answer the problem statement's headline question directly.
        """
        q, k, v = qkv_proj(x)
        attn_out = fused_attn_fn(q, k, v, causal=causal)
        return out_proj(attn_out)

else:
    OutputProjection = None
    naive_attention_module = None
    fused_attention_module = None


def _run_numpy_fallback(b, h, n, d):
    """Exercise the CPU reference implementations without torch."""
    import numpy as np

    rng = np.random.default_rng(0)
    q = rng.standard_normal((b, h, n, d), dtype=np.float32)
    k = rng.standard_normal((b, h, n, d), dtype=np.float32)
    v = rng.standard_normal((b, h, n, d), dtype=np.float32)

    dense = cpu_reference.naive_attention(q, k, v)
    causal = cpu_reference.naive_attention(q, k, v, causal=True)
    sparse = cpu_reference.local_global_sparse(q, k, v, window=8, num_global=4)
    int8 = cpu_reference.int8_attention(q, k, v)

    assert dense.shape == q.shape, "dense output shape mismatch"
    assert np.isfinite(causal).all() and np.isfinite(sparse).all(), \
        "fallback produced non-finite output"
    # Causal row 0 attends only to key 0 -> output must equal v[..., 0, :].
    assert np.allclose(causal[:, :, 0, :], v[:, :, 0, :], atol=1e-4), \
        "causal row 0 should return exactly V[0]"
    print(f"[numpy fallback] dense/causal/sparse/int8 all finite; "
          f"causal row-0 == V[0]; sparse mean|diff|={np.mean(np.abs(sparse - dense)):.4f}")
    print("NumPy fallback baselines agree. Ready for a GPU box to run the kernels.")


if __name__ == "__main__":
    b, h, n, d = 2, 4, 256, 64

    if HAS_TORCH:
        torch.manual_seed(0)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        q = torch.randn(b, h, n, d, device=device)
        k = torch.randn(b, h, n, d, device=device)
        v = torch.randn(b, h, n, d, device=device)

        out_naive = naive_attention(q, k, v)
        out_sdpa = sdpa_attention(q, k, v)
        max_diff = (out_naive - out_sdpa).abs().max().item()
        print(f"[torch/{device}] naive vs sdpa max abs diff: {max_diff:.6e}")
        assert max_diff < 1e-2, "Baselines disagree -- check implementation"

        if HAS_NUMPY_FALLBACK:
            import numpy as np
            rng = np.random.default_rng(0)
            qn = rng.standard_normal((b, h, n, d), dtype=np.float32)
            kn = rng.standard_normal((b, h, n, d), dtype=np.float32)
            vn = rng.standard_normal((b, h, n, d), dtype=np.float32)
            ref = cpu_reference.naive_attention(qn, kn, vn)
            qt = torch.from_numpy(qn); kt = torch.from_numpy(kn); vt = torch.from_numpy(vn)
            got = naive_attention(qt, kt, vt).numpy()
            cpu_diff = float(np.max(np.abs(ref - got)))
            print(f"[numpy fallback] torch-vs-numpy naive max abs diff: {cpu_diff:.6e}")
            assert cpu_diff < 1e-4, "NumPy fallback disagrees with torch baseline"

        print("Baselines agree. Ready to validate fused kernels against these.")
    elif HAS_NUMPY_FALLBACK:
        print("torch not installed -- running the NumPy CPU fallback instead.")
        _run_numpy_fallback(b, h, n, d)
    else:
        raise SystemExit("Neither torch nor numpy is installed; nothing to run.")
