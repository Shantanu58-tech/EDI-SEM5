"""
masks.py

Sparsity-mask helpers for the sparse fused attention kernel
(`triton_fused_attention_sparse.py`) and its masked reference.

The sparse kernel's correctness contract is: "given a keep-mask, does the
kernel compute exactly softmax over the kept keys?" To test that we need a
reference mask built with plain tensor ops, independent of the kernel. This
module is that reference, plus a few mask variants (strict window, dilated
window) and a small registry so new patterns can be added without touching
the test harness.

Everything here is written against the `torch` API but degrades to NumPy when
torch is unavailable, so the mask logic can be unit-tested on a CPU-only box.
`ARRAY_MODULE` records which backend is in use.
"""

from __future__ import annotations

import math
from typing import Callable, Dict, List, Optional

try:
    import torch

    ARRAY_MODULE = "torch"
except ImportError:  # pragma: no cover - exercised on CPU-only machines
    torch = None
    ARRAY_MODULE = "numpy"


# ---------------------------------------------------------------------------
# Mask builders
# ---------------------------------------------------------------------------
# A "keep mask" is a boolean (seq_len, seq_len) tensor `keep` where
# keep[i, j] is True iff query i is allowed to attend to key j.
#
# For a batched use the caller broadcasts; the builders below return a single
# (seq_len, seq_len) mask so they can be unit-tested without allocating a
# (B, H, N, N) tensor.

_MASK_REGISTRY: Dict[str, Callable[..., "object"]] = {}


def register_mask(name: str):
    """Decorator: add a mask builder to the registry under `name`."""

    def _wrap(fn):
        _MASK_REGISTRY[name] = fn
        return fn

    return _wrap


def registered_masks() -> List[str]:
    return sorted(_MASK_REGISTRY)


def local_global_keep_mask(seq_len: int, window: int, num_global: int,
                           causal: bool = False,
                           device=None):
    """
    The pattern the sparse kernel implements:

      keep[i, j] = (|i - j| <= window) OR (j < num_global)

    i.e. each query attends to every key within +/- `window` positions of
    itself, plus always to the first `num_global` "global" keys.

    `causal=True` additionally forbids attending to future keys, so
    keep[i, j] also requires j <= i.
    """
    if window < 0:
        raise ValueError("window must be >= 0")
    if num_global < 0:
        raise ValueError("num_global must be >= 0")

    idx = _arange(seq_len, device=device)
    row = idx.reshape(seq_len, 1)   # query index i
    col = idx.reshape(1, seq_len)   # key index j

    in_window = _abs(row - col) <= window
    is_global = col < num_global
    keep = in_window | is_global

    if causal:
        keep = keep & (row >= col)
    return keep


@register_mask("sliding_window")
def strict_sliding_window_mask(seq_len: int, window: int, causal: bool = False,
                               device=None):
    """
    Pure sliding window, no global tokens. Same shape/contract as
    `local_global_keep_mask` with num_global=0.

    Note: a query at row 0 with the default (non-causal) setting and a small
    window has fewer than `window` visible keys on the LEFT and no keys on the
    right beyond the window, so early rows are legitimately sparse. Callers
    must not assume every row has 2*window+1 kept columns; only the interior
    rows do. Tests should assert the count for a known interior row, not for
    row 0.
    """
    return local_global_keep_mask(seq_len, window, 0, causal=causal, device=device)


@register_mask("dilated_window")
def dilated_sliding_window_mask(seq_len: int, window: int, dilation: int = 1,
                                causal: bool = False, device=None):
    """
    Sliding window with a dilation stride: query i attends to key j when
    |i - j| <= window and (i - j) is a multiple of `dilation`. dilation=1
    recovers the strict window.
    """
    if dilation < 1:
        raise ValueError("dilation must be >= 1")

    idx = _arange(seq_len, device=device)
    row = idx.reshape(seq_len, 1)
    col = idx.reshape(1, seq_len)

    delta = _abs(row - col)
    in_window = (delta <= window) & (_mod(delta, dilation) == 0)

    if causal:
        in_window = in_window & (row >= col)
    return in_window


@register_mask("robust")
def robust_mask(seq_len: int, window: int, num_global: int,
                causal: bool = False, device=None):
    """
    `local_global_keep_mask` re-expressed through an index-list formulation:
    instead of broadcasting the whole (N, N) comparison, each row builds the
    explicit list of key indices it keeps, clamps that list into range, and
    scatters it into the mask. This is O(N * window) memory and is used as a
    second, independent implementation of the same pattern, cross-checked
    against the dense (broadcast) formulation in tests/test_correctness.py.
    """
    keep = _zeros_bool((seq_len, seq_len), device=device)

    for i in range(seq_len):
        lo = max(0, i - window)
        hi = min(seq_len - 1, i + window)
        if causal:
            hi = min(hi, i)
        cols = set(range(lo, hi + 1))
        # Global keys are kept by every query regardless of the window.
        if num_global > 0:
            cols |= set(range(0, min(num_global, seq_len)))
        for j in sorted(cols):
            if causal and j > i:
                continue
            if j < num_global or (lo <= j <= hi):
                _set(keep, i, j, True)
    return keep


# ---------------------------------------------------------------------------
# Backend shims
# ---------------------------------------------------------------------------
def _arange(n: int, device=None):
    if ARRAY_MODULE == "torch":
        return torch.arange(n, device=device)
    import numpy as np

    return np.arange(n)


def _abs(x):
    return x.abs() if ARRAY_MODULE == "torch" else abs(x)


def _mod(x, m):
    return x % m


def _zeros_bool(shape, device=None):
    if ARRAY_MODULE == "torch":
        return torch.zeros(shape, dtype=torch.bool, device=device)
    import numpy as np

    return np.zeros(shape, dtype=bool)


def _set(tensor, i, j, value):
    tensor[i, j] = value


def as_dense_mask(mask, seq_len: int, device=None):
    """Normalize a (N, N) or broadcastable mask into a (1, 1, N, N) bool mask."""
    if ARRAY_MODULE == "torch":
        m = mask.to(torch.bool)
        if m.dim() == 2:
            m = m.reshape(1, 1, seq_len, seq_len)
        return m
    return mask.reshape(1, 1, seq_len, seq_len)


def _row(mask, i):
    r = mask[i]
    return [int(v) for v in r]


def _count(row_list):
    return sum(int(v) for v in row_list)


def _rows_equal(a, b):
    if ARRAY_MODULE == "torch":
        return bool((a == b).all().item())
    import numpy as np

    return bool((np.asarray(a) == np.asarray(b)).all())


if __name__ == "__main__":
    # Tiny self-check that needs neither torch nor a GPU.
    n, w, g = 8, 2, 1
    keep = local_global_keep_mask(n, w, g)
    print(f"backend={ARRAY_MODULE}")
    print(f"registered masks: {registered_masks()}")
    print(f"local_global window={w} global={g} -> keep[0]={_row(keep, 0)}")
    print(f"                                       keep[4]={_row(keep, 4)}")

    strict = strict_sliding_window_mask(n, w)
    robust = robust_mask(n, w, g)
    dense = local_global_keep_mask(n, w, g)
    print(f"interior row 4 keeps {_count(_row(strict, 4))} keys in the strict "
          f"window (expected {2 * w + 1})")
    print(f"robust_mask agrees with local_global_keep_mask? "
          f"{_rows_equal(robust, dense)}")

