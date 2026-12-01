"""
triton_fused_attention_int8.py

Addresses Gap 4 in PROJECT_REFERENCE.md: FlashAttention-3's low-precision path
(FP8) is Hopper-only. This kernel quantizes the QK^T matmul to INT8 -- which
runs efficiently on any Ampere-or-newer consumer GPU, not just Hopper -- and
fuses the dequantization directly into the same kernel that does tiling and
online softmax, so there is no separate dequantize-then-reload pass.

Design choice: only QK^T is quantized to INT8. The second matmul (P @ V) is
kept in fp16. Rationale, stated plainly rather than hidden:
  - QK^T is the matmul most benchmarks show benefiting most from INT8 tensor
    cores at long sequence length, since it scales with seq_len^2.
  - P (the softmax output) is a probability distribution in [0, 1] with a lot
    of near-zero values; quantizing it symmetrically to INT8 loses a
    disproportionate amount of precision for very little further speedup,
    since P @ V is the smaller of the two matmuls in most shapes tested here.
  - This is a deliberate accuracy/complexity trade-off, not an oversight --
    say so explicitly in the report, and report the measured accuracy delta
    from tests/test_correctness.py next to any speedup claim.

Quantization scheme: dynamic, per-tensor, symmetric (scale = max_abs / 127).
Per-tensor (not per-channel/per-head) is used for simplicity; per-head
quantization is a natural extension noted in README.md's "next steps".
"""

import math
import torch
import triton
import triton.language as tl


def quantize_symmetric_int8(x: torch.Tensor):
    """x: fp16/fp32 tensor. Returns (int8 tensor, fp32 scalar scale)."""
    x = x.float()
    max_abs = x.abs().max().clamp(min=1e-8)
    scale = max_abs / 127.0
    x_q = torch.clamp(torch.round(x / scale), -127, 127).to(torch.int8)
    return x_q.contiguous(), scale.float()


@triton.jit
def _fused_attn_int8_fwd_kernel(
    Q_ptr, K_ptr, V_ptr, O_ptr,
    stride_qb, stride_qh, stride_qm, stride_qd,
    stride_kb, stride_kh, stride_kn, stride_kd,
    stride_vb, stride_vh, stride_vn, stride_vd,
    stride_ob, stride_oh, stride_om, stride_od,
    num_heads, seq_len,
    sm_scale,
    Q_scale_ptr, K_scale_ptr,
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

    # Q is loaded as int8; the matmul with int8 K produces int32 accumulation.
    q_ptrs = Q_ptr + q_offset + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qd
    q_mask = offs_m[:, None] < seq_len
    q = tl.load(q_ptrs, mask=q_mask, other=0).to(tl.int8)

    m_i = tl.full((BLOCK_M,), value=float("-inf"), dtype=tl.float32)
    l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)

    # Combined dequant scale applied once per score tile: int32 raw dot
    # product * (q_scale * k_scale) recovers the fp32 QK^T value, then the
    # usual 1/sqrt(d) attention scale is folded in alongside it.
    dequant_scale = tl.load(Q_scale_ptr) * tl.load(K_scale_ptr) * sm_scale

    # Compile-time branch (CAUSAL is a constexpr): keep `hi` a plain int.
    hi = min(seq_len, (pid_m + 1) * BLOCK_M) if CAUSAL else seq_len

    for start_n in range(0, hi, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)

        k_ptrs = K_ptr + k_offset + offs_n[:, None] * stride_kn + offs_d[None, :] * stride_kd
        v_ptrs = V_ptr + v_offset + offs_n[:, None] * stride_vn + offs_d[None, :] * stride_vd
        kv_mask = offs_n[:, None] < seq_len
        k = tl.load(k_ptrs, mask=kv_mask, other=0).to(tl.int8)
        v = tl.load(v_ptrs, mask=kv_mask, other=0.0)  # v stays fp16 -- see module docstring

        # INT8 x INT8 -> INT32 accumulation, then fused dequant in one step.
        s_int32 = tl.dot(q, tl.trans(k), out_dtype=tl.int32)
        s = s_int32.to(tl.float32) * dequant_scale

        if CAUSAL:
            causal_mask = offs_m[:, None] >= offs_n[None, :]
            s = tl.where(causal_mask, s, float("-inf"))
        pad_mask = offs_n[None, :] < seq_len
        s = tl.where(pad_mask, s, float("-inf"))

        m_ij = tl.max(s, axis=1)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(s - m_new[:, None])

        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None]
        acc += tl.dot(p.to(v.dtype), v)  # fp16 matmul, per module docstring

        m_i = m_new

    l_i_safe = tl.where(l_i == 0, 1.0, l_i)
    acc = acc / l_i_safe[:, None]

    o_ptrs = O_ptr + o_offset + offs_m[:, None] * stride_om + offs_d[None, :] * stride_od
    tl.store(o_ptrs, acc.to(tl.float16), mask=q_mask)


def fused_attention_int8(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                          causal: bool = False,
                          block_m: int = 64, block_n: int = 64) -> torch.Tensor:
    """
    q, k: any float tensor (quantized to int8 internally, dynamically).
    v: fp16, kept at full precision for the second matmul.
    Returns fp16 output, same shape as q.
    """
    assert q.is_cuda and q.device == k.device == v.device
    assert q.shape == k.shape == v.shape, "q, k, v must share (B, H, N, D)"
    batch, heads, seq_len, head_dim = q.shape
    assert head_dim in (32, 64, 128)

    o = torch.empty(q.shape, device=q.device, dtype=torch.float16)
    if o.numel() == 0:
        return o

    q_int8, q_scale = quantize_symmetric_int8(q)
    k_int8, k_scale = quantize_symmetric_int8(k)
    v_fp16 = v.to(torch.float16).contiguous()

    sm_scale = 1.0 / math.sqrt(head_dim)
    grid = (triton.cdiv(seq_len, block_m), batch * heads)

    _fused_attn_int8_fwd_kernel[grid](
        q_int8, k_int8, v_fp16, o,
        q_int8.stride(0), q_int8.stride(1), q_int8.stride(2), q_int8.stride(3),
        k_int8.stride(0), k_int8.stride(1), k_int8.stride(2), k_int8.stride(3),
        v_fp16.stride(0), v_fp16.stride(1), v_fp16.stride(2), v_fp16.stride(3),
        o.stride(0), o.stride(1), o.stride(2), o.stride(3),
        heads, seq_len,
        sm_scale,
        q_scale, k_scale,
        BLOCK_M=block_m, BLOCK_N=block_n, HEAD_DIM=head_dim, CAUSAL=causal,
        num_warps=4, num_stages=2,
    )
    return o


if __name__ == "__main__":
    import torch.nn.functional as F

    torch.manual_seed(0)
    assert torch.cuda.is_available(), "This kernel requires a CUDA GPU with INT8 tensor-core support (Ampere+)."
    device = "cuda"

    b, h, n, d = 2, 8, 1024, 64
    q = torch.randn(b, h, n, d, device=device, dtype=torch.float16)
    k = torch.randn(b, h, n, d, device=device, dtype=torch.float16)
    v = torch.randn(b, h, n, d, device=device, dtype=torch.float16)

    out_int8 = fused_attention_int8(q, k, v, causal=False)
    out_ref = F.scaled_dot_product_attention(q, k, v, is_causal=False)

    abs_err = (out_int8.float() - out_ref.float()).abs()
    print(f"INT8 kernel vs fp16 SDPA -- mean abs err: {abs_err.mean().item():.4f}, "
          f"max abs err: {abs_err.max().item():.4f}")
    print("Report this error alongside any throughput number -- INT8 quantization "
          "is a real accuracy/speed trade-off, not a free win.")
