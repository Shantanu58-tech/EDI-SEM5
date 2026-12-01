"""
autotuner.py

Addresses Gap 1 / Gap 2 in PROJECT_REFERENCE.md: published fused kernels hard-code
tile sizes for one specific (usually datacenter) GPU. This module makes tile
selection a function of the GPU actually detected at runtime, so the same
kernel code stays fast (or at least valid) across very different SRAM
budgets, instead of silently failing to launch or wasting shared memory on
a smaller GPU.

Approach:
  1. Probe the current GPU's compute capability and shared-memory-per-block
     budget (using a lookup table by compute capability, since PyTorch does
     not expose this directly).
  2. Enumerate candidate (BLOCK_M, BLOCK_N, num_warps) configs, filter out
     any that would request more shared memory than the GPU actually has.
  3. Benchmark every surviving candidate on the real workload shape.
  4. Cache the winner to disk, keyed by (GPU name, seq_len bucket, head_dim,
     dtype), so repeated runs on the same hardware skip the search.
"""

import json
import os
import time
from dataclasses import dataclass, asdict
from typing import Optional

try:
    import torch
except ImportError:  # CPU-only box: the module must still import cleanly so
    torch = None     # `from autotuner import autotune` in benchmark.py does not crash

CACHE_PATH = os.path.join(os.path.dirname(__file__), "autotune_cache.json")

# Shared memory per SM (bytes), by (major, minor) compute capability.
# torch.cuda.get_device_properties() does not expose this directly, so we
# maintain a lookup table -- this is exactly the "hardware-aware" part.
# Values are the documented max *opt-in* shared memory per block for each
# architecture generation; conservative (non-opt-in) defaults are used
# where opt-in requires extra driver calls Triton may not issue itself.
SHARED_MEM_PER_SM_BYTES = {
    (7, 0): 96 * 1024,    # Volta
    (7, 5): 64 * 1024,    # Turing (T4, RTX 20xx)
    (8, 0): 164 * 1024,   # Ampere datacenter (A100)
    (8, 6): 100 * 1024,   # Ampere consumer (RTX 30xx)
    (8, 9): 100 * 1024,   # Ada (RTX 40xx)
    (9, 0): 228 * 1024,   # Hopper (H100)
}
DEFAULT_SHARED_MEM_BYTES = 48 * 1024  # conservative fallback for unknown GPUs


@dataclass
class TileConfig:
    block_m: int
    block_n: int
    num_warps: int
    num_stages: int = 2


@dataclass
class GPUProfile:
    name: str
    compute_capability: tuple
    sm_count: int
    shared_mem_per_block_bytes: int


def probe_gpu() -> GPUProfile:
    if torch is None:
        raise RuntimeError(
            "Autotuner requires torch: `pip install torch` (CUDA build) and "
            "run on a machine with a CUDA GPU."
        )
    if not torch.cuda.is_available():
        raise RuntimeError("Autotuner requires a CUDA GPU; none is available.")
    props = torch.cuda.get_device_properties(0)
    cc = (props.major, props.minor)

    # Prefer the budget the driver actually reports; fall back to the lookup
    # table only when the attribute is missing (older torch builds do not
    # expose shared_memory_per_block_optin).
    shared_mem = None
    for attr in ("shared_memory_per_block_optin",
                 "shared_memory_per_block",
                 "sharedMemPerBlock"):
        if hasattr(props, attr):
            shared_mem = int(getattr(props, attr))
            break
    if not shared_mem:
        shared_mem = SHARED_MEM_PER_SM_BYTES.get(cc, DEFAULT_SHARED_MEM_BYTES)

    return GPUProfile(
        name=props.name,
        compute_capability=cc,
        sm_count=props.multi_processor_count,
        shared_mem_per_block_bytes=shared_mem,
    )


def _candidate_configs():
    for block_m in (32, 64, 128):
        for block_n in (32, 64, 128):
            for num_warps in (2, 4, 8):
                yield TileConfig(block_m, block_n, num_warps)


def _fits_shared_memory(cfg: TileConfig, head_dim: int, dtype_bytes: int,
                         gpu: GPUProfile, safety_margin: float = 0.9) -> bool:
    # K tile + V tile resident in shared memory at once (see kernel comments
    # in triton_fused_attention.py for why: this is the on-chip reuse that
    # avoids re-reading K/V from HBM per query row).
    required = 2 * cfg.block_n * head_dim * dtype_bytes
    return required <= gpu.shared_mem_per_block_bytes * safety_margin


def _seq_len_bucket(seq_len: int) -> str:
    for edge in (512, 1024, 2048, 4096, 8192, 16384):
        if seq_len <= edge:
            return f"<= {edge}"
    return "> 16384"


def _load_cache() -> dict:
    if os.path.exists(CACHE_PATH):
        with open(CACHE_PATH, "r") as f:
            return json.load(f)
    return {}


def _save_cache(cache: dict):
    with open(CACHE_PATH, "w") as f:
        json.dump(cache, f, indent=2)


def autotune(attention_fn, q, k, v, head_dim: int, causal: bool = False,
             force: bool = False, iters: int = 20) -> TileConfig:
    """
    attention_fn must accept (q, k, v, causal=..., block_m=..., block_n=...)
    and return the attention output -- matches fused_attention()'s signature
    in triton_fused_attention.py.
    """
    gpu = probe_gpu()
    batch, heads, seq_len, _ = q.shape
    dtype_bytes = q.element_size()
    # batch/heads are part of the key: the winning tile config for a given
    # sequence length can flip when occupancy changes with the number of
    # (batch, head) pairs in the grid, so a config tuned for one shape must
    # not silently be reused for another.
    key = (f"{gpu.name}|{_seq_len_bucket(seq_len)}|B{batch}|H{heads}"
           f"|hd{head_dim}|{q.dtype}|causal{causal}")

    cache = _load_cache()
    if not force and key in cache:
        c = cache[key]
        return TileConfig(**c)

    best_cfg: Optional[TileConfig] = None
    best_time = float("inf")
    skipped = 0

    for cfg in _candidate_configs():
        if not _fits_shared_memory(cfg, head_dim, dtype_bytes, gpu):
            skipped += 1
            continue
        try:
            kwargs = dict(causal=causal, block_m=cfg.block_m, block_n=cfg.block_n,
                          num_warps=cfg.num_warps, num_stages=cfg.num_stages)
            for _ in range(3):  # warmup
                attention_fn(q, k, v, **kwargs)
            torch.cuda.synchronize()

            start = time.perf_counter()
            for _ in range(iters):
                attention_fn(q, k, v, **kwargs)
            torch.cuda.synchronize()
            elapsed = (time.perf_counter() - start) / iters

            if elapsed < best_time:
                best_time = elapsed
                best_cfg = cfg
        except Exception:
            # Some configs are legal per the shared-memory math above but
            # still fail to compile/launch for other hardware-specific
            # reasons (e.g. register pressure) -- skip and keep searching
            # rather than crashing the whole autotune run.
            skipped += 1
            continue

    if best_cfg is None:
        raise RuntimeError(
            f"No candidate tile configuration ran successfully on '{gpu.name}' "
            f"(head_dim={head_dim}, dtype_bytes={dtype_bytes}, shared-mem budget "
            f"{gpu.shared_mem_per_block_bytes // 1024} KB/block; {skipped} configs "
            "skipped). This usually means head_dim is too large for the detected "
            "budget -- call the kernel with a smaller BLOCK_N by hand."
        )

    cache[key] = asdict(best_cfg)
    _save_cache(cache)
    return best_cfg


if __name__ == "__main__":
    from triton_fused_attention import fused_attention

    if torch is None or not torch.cuda.is_available():
        raise SystemExit("Autotuner needs torch with a CUDA GPU; none detected "
                         "on this machine.")
    gpu = probe_gpu()
    print(f"Detected GPU: {gpu.name} (sm_{gpu.compute_capability[0]}{gpu.compute_capability[1]}), "
          f"{gpu.sm_count} SMs, ~{gpu.shared_mem_per_block_bytes // 1024} KB shared mem/block budget")

    torch.manual_seed(0)
    b, h, n, d = 2, 8, 2048, 64
    q = torch.randn(b, h, n, d, device="cuda", dtype=torch.float16)
    k = torch.randn(b, h, n, d, device="cuda", dtype=torch.float16)
    v = torch.randn(b, h, n, d, device="cuda", dtype=torch.float16)

    best = autotune(fused_attention, q, k, v, head_dim=d, force=True)
    print(f"Best config for seq_len={n}, head_dim={d}: {best}")
