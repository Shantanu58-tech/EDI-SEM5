"""
triton_fused_attention_sparse.py

Addresses Gap 3 in RESEARCH_GAPS.md: FlashAttention-style fusion is IO-aware
but not FLOP-aware -- it still computes the full O(N^2) score matrix, it just
never writes it to HBM. On compute-constrained hardware at long context
lengths, the FLOPs themselves become the bottleneck, which pure IO-awareness
cannot fix.

This kernel adds an algorithmic sparsity pattern on top of the same fused,
online-softmax structure:
  - LOCAL WINDOW: each query only attends to keys within `window` positions
    of itself (both directions, or causal-left-only if CAUSAL=True).
  - GLOBAL TOKENS: the first `num_global` key positions are always attended
    to by every query, regardless of window -- this preserves a
    "global summary" channel, the same idea used in Longformer/BigBird.

This is a genuine trade-off, not a free lunch: queries lose access to most
of the sequence. Validate the accuracy impact on your actual downstream task
before treating this as a drop-in replacement for dense attention -- the
correctness test here only checks that it matches a MASKED reference
(i.e. "did we implement the intended sparsity pattern correctly"), not that
the sparsity pattern itself preserves task accuracy.
"""

import math
import torch
import triton
import triton.language as tl


@triton.jit
def _fused_attn_sparse_fwd_kernel(
    Q_ptr, K_ptr, V_ptr, O_ptr,
    stride_qb, stride_qh, stride_qm, stride_qd,
    stride_kb, stride_kh, stride_kn, stride_kd,
    stride_vb, stride_vh, stride_vn, stride_vd,
    stride_ob, stride_oh, stride_om, stride_od,
    num_heads, seq_len,
    sm_scale,
    window, num_global,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    CAUSAL: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    batch_id = pid_bh // num_heads
    head_id = pid_bh % num_heads

    q_offset = batch_id * stride_qb + head_id * stride_qh
    k_offset = batch_id * stride_kb + head_id * stride_kh
    v_offset = batch_id * stride_vb + head_id * stride_vh
    o_offset = batch_id * stride_ob + head_id * stride_oh

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)

    q_ptrs = Q_ptr + q_offset + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qd
    q_mask = offs_m[:, None] < seq_len
    q = tl.load(q_ptrs, mask=q_mask, other=0.0)

    m_i = tl.full((BLOCK_M,), value=float("-inf"), dtype=tl.float32)
    l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)

    # This query tile's local window spans keys in
    # [tile_start - window, tile_end + window] (clipped to sequence bounds,
    # and to "no future" if causal). We only iterate this reduced range
    # instead of the full sequence -- this is where the FLOPs reduction
    # comes from, not just the memory-traffic reduction FlashAttention
    # already gives.
    #
    # These must be plain Python ints: `window`, `pid_m` and the BLOCK_*
    # sizes are known at compile time, and `seq_len` is a runtime int, so
    # the min/max below are evaluated on the host before the loop is
    # unrolled. Passing tile bounds through `tl.*` would make them device
    # values and the `range()` below would fail to materialize.
    tile_start = pid_m * BLOCK_M
    tile_end = tile_start + BLOCK_M
    window_lo = max(0, tile_start - window)
    window_hi = min(seq_len, tile_end + window)
    if CAUSAL:
        window_hi = min(window_hi, tile_end)

    # --- pass 1: the local window range ---
    # Only iterate the blocks that can overlap [window_lo, window_hi); this
    # skips the (mostly empty) far-away K/V blocks entirely. `window`, the
    # BLOCK_* sizes and `seq_len` are all Python ints here (seq_len is a
    # runtime scalar passed as a plain int), so `range` iterates on the host
    # and every block starting offset is a compile-time-known Python int --
    # do NOT wrap `start_n` in tl.multiple_of()/tl.arange-based ops, which
    # would turn it into a device tensor and break `range`.
    # Pass 1 visits only blocks at/after `first_global_block`. Global tokens
    # occupy positions [0, num_global); any global block that starts before
    # `first_global_block` would overlap a window block, and keeping the two
    # passes strictly disjoint is what guarantees each global key is seen
    # exactly once (visiting it in both passes would double-count it in the
    # softmax normalizer l_i and skew every row).
    first_global_block = ((min(num_global, seq_len) + BLOCK_N - 1) // BLOCK_N) * BLOCK_N
    first_block = max((window_lo // BLOCK_N) * BLOCK_N, first_global_block)

    # --- pass 1: the local window range (non-global blocks only) ---
    for start_n in range(first_block, window_hi, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        k_ptrs = K_ptr + k_offset + offs_n[:, None] * stride_kn + offs_d[None, :] * stride_kd
        v_ptrs = V_ptr + v_offset + offs_n[:, None] * stride_vn + offs_d[None, :] * stride_vd
        kv_mask = offs_n[:, None] < seq_len
        k = tl.load(k_ptrs, mask=kv_mask, other=0.0)
        v = tl.load(v_ptrs, mask=kv_mask, other=0.0)

        s = tl.dot(q, tl.trans(k)) * sm_scale

        in_window = (offs_n[None, :] >= (offs_m[:, None] - window)) & \
                    (offs_n[None, :] <= (offs_m[:, None] + window))
        keep = in_window
        if CAUSAL:
            keep = keep & (offs_m[:, None] >= offs_n[None, :])
        keep = keep & (offs_n[None, :] < seq_len)

        s = tl.where(keep, s, float("-inf"))

        m_ij = tl.max(s, axis=1)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(s - m_new[:, None])

        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None]
        acc += tl.dot(p.to(v.dtype), v)
        m_i = m_new

    # --- pass 2: the global-token block(s) ---
    # Covers every block fully below `first_global_block`, i.e. exactly the
    # global blocks pass 1 skipped; disjoint by construction, so each global
    # key is counted once. A query whose window never reaches the globals
    # still attends to them here.
    global_hi = min(num_global, seq_len)
    for start_n in range(0, global_hi, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        k_ptrs = K_ptr + k_offset + offs_n[:, None] * stride_kn + offs_d[None, :] * stride_kd
        v_ptrs = V_ptr + v_offset + offs_n[:, None] * stride_vn + offs_d[None, :] * stride_vd
        kv_mask = offs_n[:, None] < seq_len
        k = tl.load(k_ptrs, mask=kv_mask, other=0.0)
        v = tl.load(v_ptrs, mask=kv_mask, other=0.0)

        s = tl.dot(q, tl.trans(k)) * sm_scale

        is_global = offs_n[None, :] < num_global
        keep = is_global
        if CAUSAL:
            keep = keep & (offs_m[:, None] >= offs_n[None, :])
        keep = keep & (offs_n[None, :] < seq_len)

        s = tl.where(keep, s, float("-inf"))

        m_ij = tl.max(s, axis=1)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(s - m_new[:, None])

        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None]
        acc += tl.dot(p.to(v.dtype), v)
        m_i = m_new

    l_i_safe = tl.where(l_i == 0, 1.0, l_i)
    acc = acc / l_i_safe[:, None]

    o_ptrs = O_ptr + o_offset + offs_m[:, None] * stride_om + offs_d[None, :] * stride_od
    tl.store(o_ptrs, acc.to(tl.float16), mask=q_mask)


def fused_attention_sparse(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                            window: int = 128, num_global: int = 32,
                            causal: bool = False,
                            block_m: int = 64, block_n: int = 64) -> torch.Tensor:
    """
    Local-window + global-token sparse fused attention.
    window:     each query attends to keys within +/- `window` positions.
    num_global: the first `num_global` keys are attended to by every query.
    """
    assert q.is_cuda and q.dtype == torch.float16
    assert q.dtype == k.dtype == v.dtype, "q, k, v must share a dtype"
    assert q.shape == k.shape == v.shape, "q, k, v must share (B, H, N, D)"
    batch, heads, seq_len, head_dim = q.shape
    assert head_dim in (32, 64, 128)

    o = torch.empty_like(q)
    # Zero first: rows past seq_len in the last Q tile are not stored.
    o.zero_()
    sm_scale = 1.0 / math.sqrt(head_dim)
    grid = (triton.cdiv(seq_len, block_m), batch * heads)

    _fused_attn_sparse_fwd_kernel[grid](
        q, k, v, o,
        q.stride(0), q.stride(1), q.stride(2), q.stride(3),
        k.stride(0), k.stride(1), k.stride(2), k.stride(3),
        v.stride(0), v.stride(1), v.stride(2), v.stride(3),
        o.stride(0), o.stride(1), o.stride(2), o.stride(3),
        heads, seq_len,
        sm_scale, window, num_global,
        BLOCK_M=block_m, BLOCK_N=block_n, HEAD_DIM=head_dim, CAUSAL=causal,
        num_warps=4, num_stages=2,
    )
    return o


def masked_reference(q, k, v, window, num_global, causal=False):
    """Reference implementation used ONLY for correctness testing -- computes
    the identical sparsity pattern with the naive materialized-matrix approach,
    so the fused kernel can be checked against it directly.

    The keep-mask itself comes from `masks.local_global_keep_mask`, the single
    source of truth shared with the CPU fallback and the mask unit tests, so
    the kernel is checked against one definition of the pattern rather than a
    second copy that could drift.
    """
    from masks import local_global_keep_mask

    head_dim = q.shape[-1]
    scale = 1.0 / math.sqrt(head_dim)
    seq_len = q.shape[-2]

    # Compute the scores and the mask fill in fp32: q.float() is fp32, and
    # fp16 cannot represent -inf for the fill value, so masking before the
    # upcast would silently produce -65504 and corrupt the reference. Build
    # the scores in fp32, mask there, then softmax in fp32.
    scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) * scale
    keep = local_global_keep_mask(seq_len, window, num_global,
                                  causal=causal, device=q.device)

    scores = scores.masked_fill(~keep[None, None, :, :], float("-inf"))
    probs = torch.softmax(scores, dim=-1)
    return torch.matmul(probs, v.float()).to(v.dtype)


if __name__ == "__main__":
    torch.manual_seed(0)
    assert torch.cuda.is_available()
    device = "cuda"

    b, h, n, d = 2, 8, 1024, 64
    window, num_global = 64, 32
    q = torch.randn(b, h, n, d, device=device, dtype=torch.float16)
    k = torch.randn(b, h, n, d, device=device, dtype=torch.float16)
    v = torch.randn(b, h, n, d, device=device, dtype=torch.float16)

    out_sparse = fused_attention_sparse(q, k, v, window=window, num_global=num_global)
    out_ref = masked_reference(q, k, v, window=window, num_global=num_global)

    max_diff = (out_sparse.float() - out_ref.float()).abs().max().item()
    print(f"sparse kernel vs masked reference -- max abs diff: {max_diff:.4f}")
    assert max_diff < 5e-2, "Sparse fused kernel does not match the intended sparsity pattern"
    print("Sparse fused kernel matches the intended local-window + global-token pattern.")
