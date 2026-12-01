"""
cuda_ext/__init__.py

Lazy loader for the hand-written CUDA fused-attention extension.

Importing this package does NOT require a GPU or a compiled extension. The
extension is resolved on first access to `.forward` (or an explicit
`.load()` call), in this order:

  1. an already-built `fused_attention_cuda` module (e.g. installed with
     `python cuda_ext/setup.py install`), or
  2. a JIT build via torch.utils.cpp_extension.load() from the .cu/.cpp
     sources in this directory (requires a CUDA toolkit + ninja), or
  3. a clear ImportError explaining how to build it.

`benchmark.py` does `import cuda_ext` and checks `cuda_ext.HAS_EXT` before
using `cuda_ext.forward`, so a missing extension degrades gracefully instead
of crashing the whole benchmark.

Usage:
    from cuda_ext import forward, HAS_EXT
    if HAS_EXT:
        out = forward(q32, k32, v32, causal=False)   # fp32 tensors
"""

from __future__ import annotations

import os

# AOT-installed module name (see setup.py: name="fused_attention_cuda").
_AOT_MODULE_NAME = "fused_attention_cuda"

_EXT = None
_error = None
_resolved = False


def _resolve():
    """Try to obtain the compiled extension module. Returns (module|None, err|None)."""
    global _EXT, _error, _resolved
    if _resolved:
        return _EXT, _error
    _resolved = True

    # 1. A prebuilt/installed module.
    try:
        import importlib

        _EXT = importlib.import_module(_AOT_MODULE_NAME)
        return _EXT, None
    except ImportError:
        pass

    # 2. JIT build from source. Requires torch with CUDA support.
    try:
        from torch.utils.cpp_extension import load

        here = os.path.dirname(os.path.abspath(__file__))
        _EXT = load(
            name=_AOT_MODULE_NAME,
            sources=[
                os.path.join(here, "fused_attention_kernel.cu"),
                os.path.join(here, "prefill_kernel.cu"),
                os.path.join(here, "binding.cpp"),
            ],
            extra_cuda_cflags=["-O3"],
            extra_cflags=["/O2" if os.name == "nt" else "-O3"],
            verbose=False,
        )
        return _EXT, None
    except Exception as exc:  # torch missing, no nvcc, no GPU, compile error, ...
        _error = exc
        _EXT = None
        return None, _error


def load():
    """Force resolution and return the extension module, raising if unavailable."""
    ext, err = _resolve()
    if ext is None:
        raise ImportError(
            "The CUDA extension 'fused_attention_cuda' is not built and could "
            "not be JIT-compiled.\n"
            "Build it with:\n"
            "    python cuda_ext/setup.py install\n"
            "(requires a CUDA toolkit + nvcc matching your PyTorch CUDA build).\n"
            f"Underlying error: {err!r}"
        )
    return ext


def forward(q, k, v, causal: bool = False):
    """Fused attention forward. q/k/v: fp32, contiguous, CUDA, (B, H, N, D)."""
    return load().forward(q, k, v, causal)


def strict_prefill(x, wqkv, wo, causal: bool = False):
    """Run the handwritten X-to-output prefill kernel on the current stream."""
    ext = load()
    if not hasattr(ext, "strict_prefill"):
        raise RuntimeError("Rebuild fused_attention_cuda from this checkout for strict prefill.")
    return ext.strict_prefill(x, wqkv, wo, causal)


def __getattr__(name):
    # PEP 562 module-level __getattr__: only pay the build cost when someone
    # actually reaches for the extension, not on plain `import cuda_ext`.
    if name == "HAS_EXT":
        return _resolve()[0] is not None
    if name == "ext":
        return _resolve()[0]
    if name == "error":
        return _resolve()[1]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(["forward", "strict_prefill", "load", "HAS_EXT", "ext", "error"])
