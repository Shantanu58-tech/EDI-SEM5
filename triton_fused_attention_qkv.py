"""
triton_fused_attention_qkv.py

Addresses the literal "QKV projection + softmax + output" objective in the
problem statement -- specifically the ONE regime where fusing QKV projection
into the attention kernel genuinely pays off, and where leaving it as a
separate cuBLAS GEMM (the design decision made everywhere else in this
project) is the wrong call.

Why the split is right for prefill but wrong for decode
-------------------------------------------------------
The rest of this project keeps QKV projection as a separate, unfused GEMM
(see baseline_attention.QKVProjection and README "Design decision"). That is
correct for **prefill-shaped** workloads (batch >= 1, seq >= 512): the
projection is a large dense GEMM that is compute-bound and that cuBLAS already
runs near peak, while the attention core is memory-bound. Fusing a
compute-bound op into a memory-bound kernel removes no HBM traffic, so there
is nothing to gain.

**Low-batch decode (batch=1, seq=1) is the exception.** During autoregressive
generation each step projects a *single* token: `x @ W_qkv` with x of shape
(1, 1, E) degenerates from a GEMM into a **GEMV**, and the cost is dominated
by *reading the weight matrix* W_qkv from HBM -- not by the arithmetic. The
roofline flips: the projection is now memory-bound on the weights, and the
attention itself is trivially cheap (one query against a KV cache). Writing
Q/K/V out to HBM and immediately reading them back in a second kernel is a
pure round-trip cost with no reuse to amortize it. This is the same fusion
that whole-model serving kernels (e.g. FlashFormer-style designs) perform:
they fuse RMSNorm + RoPE + QKV projection and feed the result straight into
the attention kernel.

Scope of this kernel (be honest about it)
-----------------------------------------
This is a **demonstration** of the decode fusion, not a production decode
kernel. Concretely:

  * It targets the batch=1, seq_len=1 decode step with a KV cache supplied
    by the caller as K, V of shape (1, H, S_kv, D) (S_kv = prompt + generated
    length so far).
  * QKV projection is fused in as an `x @ W` GEMV using tl.dot on a
    (1, E) x (E, 3E) reduction, with W_qkv passed as a (E, 3E) weight matrix.
  * It does NOT implement RoPE or RMSNorm (the cited designs fuse those too);
    those are noted as the natural next step, not silently skipped.
  * It writes the attention *output* projection as a second fused GEMV is NOT
    done here either -- output projection is left to the caller so this kernel
    stays a focused, testable unit. See RESEARCH_GAPS.md Gap 5.

Correctness contract: with the same weights, this kernel's output must match
`QKVProjection -> attention -> (no output proj)` computed the unfused way,
within fp16 tolerance.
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
    stride_oh, stride_om, stride_od,
    num_heads, seq_kv,
    sm_scale,
    HEAD_DIM: tl.constexpr,
    EMBED_DIM: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """
    One program per (head). Grid = (num_heads,).

    Step 1: compute this head's q, k_new, v_new by a GEMV against W_qkv.
            W_qkv is laid out (E, 3E) = [Wq | Wk | Wv], each (E, E).
            q  = x @ Wq            (1, D) for head h: rows h*D..(h+1)*D of the
                                     (E,) result, i.e. columns h*D..(h+1)*D of Wq.
            k_new, v_new are this step's K/V, appended logically to the cache.
            We only need q for the attention; k_new/v_new are written back by
            the caller's cache update (left out of scope here -- see docstring).
    Step 2: online-softmax attention of the single q row against the cached
            K, V (this is the seq=1 decode attention).
    Step 3: write the (1, D) result for this head.
    """
    head = tl.program_id(0)

    offs_e = tl.arange(0, EMBED_DIM)          # embedding index for the GEMV
    offs_d = tl.arange(0, HEAD_DIM)           # head-dim index
    offs_n = tl.arange(0, BLOCK_N)            # key index within a K/V block

    # --- Step 1: fused QKV projection (GEMV) for this head ---
    # x is (1, E); Wq column block for head h is rows (all E) x cols
    # [head*HEAD_DIM : (head+1)*HEAD_DIM]. Compute q = x @ W[:, q_slice].
    x = tl.load(X_ptr + offs_e)               # (E,)
    q_col0 = head * HEAD_DIM
    wq_ptrs = W_ptr + offs_e[:, None] * stride_w_e + (q_col0 + offs_d)[None, :] * stride_w_c
    wq = tl.load(wq_ptrs)                      # (E, HEAD_DIM)
    # GEMV via a (1, E) x (E, HEAD_DIM) dot so Triton uses the tensor-core path.
    q = tl.dot(x[None, :], wq)                # (1, HEAD_DIM)
    q = q * sm_scale

    # --- Step 2: decode attention of this single query vs the KV cache ---
    m_i = tl.full((1,), value=float("-inf"), dtype=tl.float32)
    l_i = tl.zeros((1,), dtype=tl.float32)
    acc = tl.zeros((1, HEAD_DIM), dtype=tl.float32)

    k_base = K_ptr + head * stride_kh
    v_base = V_ptr + head * stride_vh

    for start_n in range(0, seq_kv, BLOCK_N):
        start_n = tl.multiple_of(start_n, BLOCK_N)
        cols = start_n + offs_n
        kv_mask = cols[:, None] < seq_kv

        k = tl.load(k_base + cols[:, None] * stride_kn + offs_d[None, :] * stride_kd,
                    mask=kv_mask, other=0.0)   # (BLOCK_N, D)
        v = tl.load(v_base + cols[:, None] * stride_vn + offs_d[None, :] * stride_vd,
                    mask=kv_mask, other=0.0)

        s = tl.dot(q, tl.trans(k))             # (1, BLOCK_N)
        s = tl.where(cols[None, :] < seq_kv, s, float("-inf"))

        m_ij = tl.max(s, axis=1)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(s - m_new[:, None])

        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None]
        acc += tl.dot(p.to(v.dtype), v)
        m_i = m_new

    l_safe = tl.where(l_i == 0, 1.0, l_i)
    acc = acc / l_safe[:, None]

    o_base = O_ptr + head * stride_oh
    o_ptrs = o_base + offs_d[None, :] * stride_od
    tl.store(o_ptrs, acc.to(tl.float16))


def fused_qkv_attention_decode(x, w_qkv, k_cache, v_cache, num_heads: int,
                               head_dim: int, block_n: int = 64,
                               num_warps: int = 4, num_stages: int = 2):
    """
    Decode-step fused QKV-projection + attention.

    x:        (1, 1, E)       fp16, CUDA  -- the single new token's hidden state
    w_qkv:    (E, 3E)         fp16, CUDA  -- combined QKV weight, [Wq | Wk | Wv]
    k_cache:  (1, H, S_kv, D) fp16, CUDA  -- keys so far (incl. this step's)
    v_cache:  (1, H, S_kv, D) fp16, CUDA
    num_heads, head_dim: must satisfy num_heads * head_dim == E.

    Returns: (1, H, 1, D) fp16 attention output, before the output projection.
    """
    assert x.is_cuda and w_qkv.is_cuda and k_cache.is_cuda and v_cache.is_cuda
    assert x.dtype == torch.float16 and w_qkv.dtype == torch.float16
    assert x.shape[0] == 1 and x.shape[1] == 1, "this kernel is the seq=1 decode step"
    embed_dim = x.shape[-1]
    assert num_heads * head_dim == embed_dim, "num_heads * head_dim must equal embed_dim"
    assert w_qkv.shape == (embed_dim, 3 * embed_dim), "w_qkv must be (E, 3E)"
    assert k_cache.shape[0] == 1 and k_cache.shape[1] == num_heads
    seq_kv = k_cache.shape[2]

    x = x.contiguous()
    w_qkv = w_qkv.contiguous()
    k_cache = k_cache.contiguous()
    v_cache = v_cache.contiguous()

    o = torch.empty((1, num_heads, 1, head_dim), device=x.device, dtype=torch.float16)
    o.zero_()
    sm_scale = 1.0 / math.sqrt(head_dim)

    grid = (num_heads,)
    _fused_qkv_attn_decode_kernel[grid](
        x, w_qkv, k_cache, v_cache, o,
        w_qkv.stride(0), w_qkv.stride(1),
        k_cache.stride(1), k_cache.stride(2), k_cache.stride(3),
        v_cache.stride(1), v_cache.stride(2), v_cache.stride(3),
        o.stride(1), o.stride(2), o.stride(3),
        num_heads, seq_kv,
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
