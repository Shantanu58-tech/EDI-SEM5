"""
triton_fused_attention.py

Custom fused attention kernel written in Triton.

Why Triton, and not hand-written CUDA, for the primary deliverable:
Triton is a higher-level language than CUDA C++ but still compiles down to
efficient GPU code, which makes it far more practical to get the tiling /
online-softmax logic *correct* than starting directly in raw CUDA. The
from-scratch CUDA C++ version lives in cuda_ext/ and implements the same
algorithm at a lower level, to demonstrate the underlying mechanics.

Algorithm (FlashAttention-style forward pass):
  1. Split Q into blocks of BLOCK_M rows. Each Triton program instance
     ("thread block" equivalent) owns one Q block for one (batch, head).
  2. Loop over K/V in blocks of BLOCK_N rows. For each K/V block:
       a. Load K, V block into fast on-chip memory (registers / shared mem,
          managed automatically by Triton) -- never write full N x N scores
          to HBM.
       b. Compute the partial score block S_ij = Q_i @ K_j^T * scale.
       c. Update the running row max (m_i) and running row sum (l_i) using
          the "online softmax" recurrence, and rescale the accumulator
          (acc) that holds the not-yet-normalized output so far. This is
          the trick that avoids ever storing the full softmax row.
       d. Accumulate acc += softmax(S_ij) @ V_j.
  3. After the K/V loop, divide acc by l_i to get the final normalized
     output for this Q block -- exactly one write to HBM per output
     element, versus O(N) intermediate writes in the naive version.

This fuses: QK^T matmul + (masking) + softmax + PV matmul into ONE kernel
launch, which is precisely the "reduce memory reads/writes" objective in
the problem statement.
"""

import math
import torch
import triton
import triton.language as tl


@triton.jit
def _fused_attn_fwd_kernel(
    Q_ptr, K_ptr, V_ptr, O_ptr,
    stride_qb, stride_qh, stride_qm, stride_qd,
    stride_kb, stride_kh, stride_kn, stride_kd,
    stride_vb, stride_vh, stride_vn, stride_vd,
    stride_ob, stride_oh, stride_om, stride_od,
    num_heads, seq_len,
    sm_scale,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    CAUSAL: tl.constexpr,
):
    # Which Q-block, and which (batch, head), this program instance owns.
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    batch_id = pid_bh // num_heads
    head_id = pid_bh % num_heads

    q_offset = batch_id * stride_qb + head_id * stride_qh
    k_offset = batch_id * stride_kb + head_id * stride_kh
    v_offset = batch_id * stride_vb + head_id * stride_vh
    o_offset = batch_id * stride_ob + head_id * stride_oh

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)   # query row indices
    offs_d = tl.arange(0, HEAD_DIM)                     # head-dim indices

    # Load this Q block once -- it stays resident for the whole K/V loop.
    q_ptrs = Q_ptr + q_offset + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qd
    q_mask = offs_m[:, None] < seq_len
    q = tl.load(q_ptrs, mask=q_mask, other=0.0)

    # Running softmax statistics (online softmax), and the output accumulator.
    m_i = tl.full((BLOCK_M,), value=float("-inf"), dtype=tl.float32)  # running row max
    l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)                       # running row sum
    acc = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)              # running (unnormalized) output

    # A causal query block never needs to look past its own last row.
    # `hi` is a Python int when CAUSAL is a compile-time constexpr -- the
    # kernel is re-specialized per CAUSAL value, so this branch is resolved
    # at compile time rather than producing a masked scalar.
    if CAUSAL:
        hi = min(seq_len, (pid_m + 1) * BLOCK_M)
    else:
        hi = seq_len

    for start_n in range(0, hi, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)

        k_ptrs = K_ptr + k_offset + offs_n[:, None] * stride_kn + offs_d[None, :] * stride_kd
        v_ptrs = V_ptr + v_offset + offs_n[:, None] * stride_vn + offs_d[None, :] * stride_vd
        kv_mask = offs_n[:, None] < seq_len
        k = tl.load(k_ptrs, mask=kv_mask, other=0.0)
        v = tl.load(v_ptrs, mask=kv_mask, other=0.0)

        # Partial scores for this (Q block, K block) tile only.
        s = tl.dot(q, tl.trans(k)) * sm_scale  # (BLOCK_M, BLOCK_N)

        if CAUSAL:
            causal_mask = offs_m[:, None] >= offs_n[None, :]
            s = tl.where(causal_mask, s, float("-inf"))

        pad_mask = offs_n[None, :] < seq_len
        s = tl.where(pad_mask, s, float("-inf"))

        # --- online softmax update ---
        m_ij = tl.max(s, axis=1)
        m_new = tl.maximum(m_i, m_ij)

        alpha = tl.exp(m_i - m_new)          # rescale factor for old accumulator
        p = tl.exp(s - m_new[:, None])       # unnormalized probs for this block

        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None]
        acc += tl.dot(p.to(v.dtype), v)

        m_i = m_new

    # Final normalization -- the one and only division per output row.
    l_i_safe = tl.where(l_i == 0, 1.0, l_i)
    acc = acc / l_i_safe[:, None]

    o_ptrs = O_ptr + o_offset + offs_m[:, None] * stride_om + offs_d[None, :] * stride_od
    tl.store(o_ptrs, acc.to(tl.float16), mask=q_mask)


def fused_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                     causal: bool = False,
                     block_m: int = 64, block_n: int = 64,
                     num_warps: int = 4, num_stages: int = 2) -> torch.Tensor:
    """
    q, k, v: (batch, heads, seq_len, head_dim), fp16, contiguous, CUDA.
    Returns: (batch, heads, seq_len, head_dim), fp16.

    `num_warps`/`num_stages` are exposed so autotuner.py's winning config is
    actually applied when the kernel is called -- otherwise the autotuner
    would search over num_warps and then have it silently ignored.
    """
    assert q.is_cuda and q.dtype == torch.float16
    assert q.shape == k.shape == v.shape, "q, k, v must share (B, H, N, D)"
    assert q.is_contiguous() and k.is_contiguous() and v.is_contiguous(), \
        "inputs must be contiguous (call .contiguous() first)"
    batch, heads, seq_len, head_dim = q.shape
    assert head_dim in (32, 64, 128), "pick a power-of-2 head_dim for this kernel"

    o = torch.empty_like(q)
    sm_scale = 1.0 / math.sqrt(head_dim)

    # Rows past seq_len within the last Q tile are never stored (q_mask guards
    # the store), but zero the buffer up front so a non-multiple-of-BLOCK_M
    # sequence length can never surface uninitialized memory.
    o.zero_()

    grid = (triton.cdiv(seq_len, block_m), batch * heads)

    _fused_attn_fwd_kernel[grid](
        q, k, v, o,
        q.stride(0), q.stride(1), q.stride(2), q.stride(3),
        k.stride(0), k.stride(1), k.stride(2), k.stride(3),
        v.stride(0), v.stride(1), v.stride(2), v.stride(3),
        o.stride(0), o.stride(1), o.stride(2), o.stride(3),
        heads, seq_len,
        sm_scale,
        BLOCK_M=block_m, BLOCK_N=block_n, HEAD_DIM=head_dim, CAUSAL=causal,
        num_warps=num_warps, num_stages=num_stages,
    )
    return o


if __name__ == "__main__":
    import torch.nn.functional as F

    torch.manual_seed(0)
    assert torch.cuda.is_available(), "This kernel requires a CUDA GPU."
    device = "cuda"

    b, h, n, d = 2, 8, 1024, 64
    q = torch.randn(b, h, n, d, device=device, dtype=torch.float16)
    k = torch.randn(b, h, n, d, device=device, dtype=torch.float16)
    v = torch.randn(b, h, n, d, device=device, dtype=torch.float16)

    for causal in (False, True):
        out_triton = fused_attention(q, k, v, causal=causal)
        out_ref = F.scaled_dot_product_attention(q, k, v, is_causal=causal)
        max_diff = (out_triton.float() - out_ref.float()).abs().max().item()
        print(f"[causal={causal}] max abs diff vs SDPA: {max_diff:.4f}")
        assert max_diff < 5e-2, "Triton fused kernel does not match reference"

    print("Triton fused attention kernel matches PyTorch SDPA. Correctness verified.")
