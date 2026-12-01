"""Fused single-token query projection and attention over a supplied KV cache.

The public function accepts combined [Wq | Wk | Wv] weights for compatibility.
It reads Wq and uses the caller's existing K/V tensors. Cache updates and
output projection are performed by the caller.
"""

import math
import torch
import triton
import triton.language as tl


@triton.jit
def _fused_qkv_attn_decode_kernel(
    X_ptr,        # (1, 1, E)        input hidden state for this decode step
    W_ptr,        # (E, 3E)          combined QKV weight (row-major)
    K_ptr,        # (1, H, S_kv, D)  cached keys
    V_ptr,        # (1, H, S_kv, D)  cached values
    O_ptr,        # (1, H, 1, D)     attention output (pre output-projection)
    stride_w_e, stride_w_c,
    stride_kh, stride_kn, stride_kd,
    stride_vh, stride_vn, stride_vd,
    stride_oh, stride_od,
    seq_kv,
    sm_scale,
    HEAD_DIM: tl.constexpr,
    EMBED_DIM: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    head = tl.program_id(0)
    offs_d = tl.arange(0, HEAD_DIM)
    offs_n = tl.arange(0, BLOCK_N)
    proj_rows = tl.arange(0, 32)
    q_cols = head * HEAD_DIM + offs_d

    q = tl.zeros((HEAD_DIM,), dtype=tl.float32)
    for start_e in range(0, EMBED_DIM, 32):
        rows = start_e + proj_rows
        x = tl.load(X_ptr + rows, rows < EMBED_DIM, other=0).to(tl.float32)
        w = tl.load(W_ptr + rows[:, None] * stride_w_e + q_cols[None, :] * stride_w_c,
                    rows[:, None] < EMBED_DIM, other=0).to(tl.float32)
        q += tl.sum(x[:, None] * w, axis=0)
    q = q.to(tl.float16).to(tl.float32)

    m_i = float("-inf")
    l_i = 0.0
    acc = tl.zeros((HEAD_DIM,), dtype=tl.float32)
    k_base = K_ptr + head * stride_kh
    v_base = V_ptr + head * stride_vh

    for start_n in range(0, seq_kv, BLOCK_N):
        cols = start_n + offs_n
        keep = cols < seq_kv
        k = tl.load(k_base + cols[:, None] * stride_kn + offs_d[None, :] * stride_kd,
                    keep[:, None], other=0).to(tl.float32)
        v = tl.load(v_base + cols[:, None] * stride_vn + offs_d[None, :] * stride_vd,
                    keep[:, None], other=0).to(tl.float32)
        scores = tl.sum(k * q[None, :], axis=1) * sm_scale
        scores = tl.where(keep, scores, float("-inf"))

        m_new = tl.maximum(m_i, tl.max(scores, axis=0))
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(scores - m_new)
        l_i = l_i * alpha + tl.sum(p, axis=0)
        acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
        m_i = m_new

    tl.store(O_ptr + head * stride_oh + offs_d * stride_od, acc / l_i)


def fused_qkv_attention_decode(x, w_qkv, k_cache, v_cache, num_heads: int,
                               head_dim: int, block_n: int = 64,
                               num_warps: int = 4, num_stages: int = 2):
    """
    Decode-step fused query projection and attention.

    x:        (1, 1, E)       fp16, CUDA  -- the single new token's hidden state
    w_qkv:    (E, 3E)         fp16, CUDA  -- combined QKV weight, [Wq | Wk | Wv]
    k_cache:  (1, H, S_kv, D) fp16, CUDA  -- keys so far (incl. this step's)
    v_cache:  (1, H, S_kv, D) fp16, CUDA
    num_heads, head_dim: must satisfy num_heads * head_dim == E.

    Returns: (1, H, 1, D) fp16 attention output, before the output projection.
    """
    assert x.is_cuda and x.device == w_qkv.device == k_cache.device == v_cache.device
    assert x.dtype == w_qkv.dtype == k_cache.dtype == v_cache.dtype == torch.float16
    assert x.ndim == 3 and x.shape[:2] == (1, 1), "this kernel is the seq=1 decode step"
    embed_dim = x.shape[-1]
    assert num_heads > 0 and head_dim > 0 and head_dim & (head_dim - 1) == 0
    assert block_n > 0 and block_n & (block_n - 1) == 0
    assert num_heads * head_dim == embed_dim, "num_heads * head_dim must equal embed_dim"
    assert w_qkv.shape == (embed_dim, 3 * embed_dim), "w_qkv must be (E, 3E)"
    assert k_cache.ndim == 4 and k_cache.shape == v_cache.shape
    assert k_cache.shape[:2] == (1, num_heads) and k_cache.shape[-1] == head_dim
    seq_kv = k_cache.shape[2]

    x = x.contiguous()
    w_qkv = w_qkv.contiguous()
    k_cache = k_cache.contiguous()
    v_cache = v_cache.contiguous()

    o = torch.empty((1, num_heads, 1, head_dim), device=x.device, dtype=torch.float16)
    if seq_kv == 0:
        return o.zero_()
    sm_scale = 1.0 / math.sqrt(head_dim)

    grid = (num_heads,)
    _fused_qkv_attn_decode_kernel[grid](
        x, w_qkv, k_cache, v_cache, o,
        w_qkv.stride(0), w_qkv.stride(1),
        k_cache.stride(1), k_cache.stride(2), k_cache.stride(3),
        v_cache.stride(1), v_cache.stride(2), v_cache.stride(3),
        o.stride(1), o.stride(3),
        seq_kv,
        sm_scale,
        HEAD_DIM=head_dim, EMBED_DIM=embed_dim, BLOCK_N=block_n,
        num_warps=num_warps, num_stages=num_stages,
    )
    return o


if __name__ == "__main__":
    import torch.nn.functional as F

    torch.manual_seed(0)
    assert torch.cuda.is_available(), "This kernel requires a CUDA GPU."
    device = "cuda"

    embed_dim, num_heads, head_dim = 256, 8, 32
    seq_kv = 512

    x = torch.randn(1, 1, embed_dim, device=device, dtype=torch.float16)
    w_qkv = torch.randn(embed_dim, 3 * embed_dim, device=device, dtype=torch.float16) * 0.02
    k_cache = torch.randn(1, num_heads, seq_kv, head_dim, device=device, dtype=torch.float16)
    v_cache = torch.randn(1, num_heads, seq_kv, head_dim, device=device, dtype=torch.float16)

    out_fused = fused_qkv_attention_decode(x, w_qkv, k_cache, v_cache, num_heads, head_dim)

    # Unfused reference: project Q the cuBLAS way, then SDPA for the single query.
    #
    # NOTE on the reshape: w_qkv is [Wq | Wk | Wv] column-wise, so the q slice
    # is columns [0:embed_dim] and already groups head h's channels
    # contiguously (columns h*D .. (h+1)*D) -- exactly the layout the kernel's
    # GEMV produces. Reshape straight to (1, H, 1, D); do NOT transpose
    # through (H, 1, D), which would scramble head order and compare the
    # wrong heads against each other.
    q = (x @ w_qkv[:, :embed_dim]).view(1, num_heads, 1, head_dim)
    ref = F.scaled_dot_product_attention(q, k_cache, v_cache)

    diff = (out_fused.float() - ref.float()).abs().max().item()
    print(f"fused QKV-decode vs unfused-projection+SDPA: max abs diff = {diff:.4f}")
    assert diff < 5e-2, "fused QKV decode kernel does not match the unfused reference"
    print("Fused QKV-projection decode kernel matches the unfused reference.")
