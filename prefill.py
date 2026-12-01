"""Dense FP16 prefill from hidden states to projected output."""

import math

import torch
import torch.nn.functional as F

HEAD_DIM = 32
EMBED_DIMS = (32, 64, 128)


def _validate(x, wqkv, wo):
    if x.ndim != 3 or not 1 <= x.shape[0] <= 32 or not 1 <= x.shape[1] <= 2048:
        raise ValueError("X must have shape [B,N,E] with B=1..32 and N=1..2048")
    e = x.shape[-1]
    if e not in EMBED_DIMS or wqkv.shape != (e, 3 * e) or wo.shape != (e, e):
        raise ValueError("Use E in {32,64,128}, Wqkv [E,3E] and Wo [E,E]")
    for tensor in (x, wqkv, wo):
        if tensor.dtype != torch.float16 or not tensor.is_contiguous():
            raise ValueError("X, Wqkv and Wo must be contiguous FP16 tensors")
        if tensor.device != x.device:
            raise ValueError("All inputs must be on the same device")


def _qkv(x, wqkv):
    b, n, e = x.shape
    packed = torch.mm(x.view(b * n, e), wqkv)
    q, k, v = packed.view(b, n, 3, e // HEAD_DIM, HEAD_DIM).unbind(dim=2)
    return q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)


def _project_output(context, wo):
    b, h, n, d = context.shape
    return torch.mm(context.transpose(1, 2).reshape(b * n, h * d), wo).view(b, n, h * d)


def _causal_mask(x):
    positions = torch.arange(x.shape[1], device=x.device)
    return positions[None, :] > positions[:, None]


def _explicit(x, wqkv, wo, mask):
    q, k, v = _qkv(x, wqkv)
    scores = torch.matmul(q, k.transpose(-1, -2)).mul_(1 / math.sqrt(HEAD_DIM))
    if mask is not None:
        scores.masked_fill_(mask, -math.inf)
    probs = torch.softmax(scores, dim=-1)
    return _project_output(torch.matmul(probs, v), wo)


@torch.inference_mode()
def naive_prefill(x, wqkv, wo, causal=False, *, causal_mask=None):
    """Explicit PyTorch FP16 projection, scores, softmax, aggregation and Wo."""
    _validate(x, wqkv, wo)
    mask = causal_mask if causal else None
    if causal and mask is None:
        mask = _causal_mask(x)
    return _explicit(x, wqkv, wo, mask)


@torch.inference_mode()
def reference_prefill(x, wqkv, wo, causal=False):
    """Independent FP32 error reference, using the original FP16 inputs."""
    _validate(x, wqkv, wo)
    b, n, e = x.shape
    h = e // HEAD_DIM
    q, k, v = (x.float() @ wqkv.float()).split(e, dim=-1)
    q, k, v = (tensor.reshape(b, n, h, HEAD_DIM).transpose(1, 2) for tensor in (q, k, v))
    scores = (q @ k.transpose(-1, -2)) / math.sqrt(HEAD_DIM)
    if causal:
        scores = scores.masked_fill(_causal_mask(x), -math.inf)
    output = torch.softmax(scores, dim=-1) @ v
    return output.transpose(1, 2).reshape(b, n, e) @ wo.float()


@torch.inference_mode()
def sdpa_prefill(x, wqkv, wo, causal=False):
    """PyTorch SDPA with the same input and output projection GEMMs."""
    _validate(x, wqkv, wo)
    q, k, v = _qkv(x, wqkv)
    context = F.scaled_dot_product_attention(q, k, v, is_causal=causal, dropout_p=0.0)
    return _project_output(context, wo)


@torch.inference_mode()
def strict_prefill(x, wqkv, wo, causal=False):
    """Handwritten CUDA C++ with one kernel launch and one global output."""
    _validate(x, wqkv, wo)
    if not x.is_cuda:
        raise ValueError("Strict prefill requires CUDA")
    from cuda_ext import strict_prefill as cuda_prefill

    return cuda_prefill(x, wqkv, wo, causal)


@torch.inference_mode()
def triton_prefill(x, wqkv, wo, causal=False):
    """Practical prefill with two PyTorch GEMMs and one Triton kernel."""
    _validate(x, wqkv, wo)
    if not x.is_cuda:
        raise ValueError("Triton prefill requires CUDA")
    from triton_fused_attention import fused_attention

    b, n, e = x.shape
    with torch.cuda.device(x.device):
        q, k, v = _qkv(x, wqkv)
        # Store the result in token order so Wo can consume it as a view.
        context = torch.empty((b, n, e // HEAD_DIM, HEAD_DIM), device=x.device, dtype=x.dtype)
        fused_attention(q, k, v, causal=causal, block_m=32, block_n=32,
                        out=context.transpose(1, 2))
        return torch.mm(context.view(b * n, e), wo).view(b, n, e)
