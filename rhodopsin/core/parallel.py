"""Row-stripe parallelism for per-pixel operations.

NumPy releases the GIL inside element-wise kernels, so splitting a frame into
horizontal stripes and processing them on a thread pool scales across CPU
cores.  Only pixel-local operations are parallelised, so results are
bit-identical to single-threaded processing.  Set RHODOPSIN_THREADS=1 to
disable.
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, TypeVar

T = TypeVar("T")

_N = max(1, int(os.environ.get("RHODOPSIN_THREADS", "0") or 0) or min(8, os.cpu_count() or 1))
_POOL: ThreadPoolExecutor | None = None
MIN_PIXELS = 400_000      # below this a single stripe is faster


def n_threads() -> int:
    return _N


def _pool() -> ThreadPoolExecutor:
    global _POOL
    if _POOL is None:
        _POOL = ThreadPoolExecutor(max_workers=_N, thread_name_prefix="rhodopsin-px")
    return _POOL


def row_slices(h: int, w: int, align: int = 2) -> list[slice]:
    """Stripe boundaries (multiples of ``align`` rows) for an h x w frame."""
    if _N <= 1 or h * w < MIN_PIXELS:
        return [slice(0, h)]
    n = min(_N, max(1, h // (16 * align)))
    step = -(-h // n)
    step += (-step) % align
    return [slice(r, min(h, r + step)) for r in range(0, h, step)]


def map_rows(fn: Callable[[slice], T], h: int, w: int, align: int = 2) -> list[T]:
    sl = row_slices(h, w, align)
    if len(sl) == 1:
        return [fn(sl[0])]
    return list(_pool().map(fn, sl))
