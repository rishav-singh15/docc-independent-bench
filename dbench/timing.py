"""The timing loop. One policy for every implementation."""

from __future__ import annotations

import gc
import statistics
import time
from collections.abc import Callable
from typing import Any


def _quantile(sorted_x: list[float], q: float) -> float:
    pos = q * (len(sorted_x) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(sorted_x) - 1)
    return sorted_x[lo] + (pos - lo) * (sorted_x[hi] - sorted_x[lo])


def measure(call: Callable[[], Any], warmup: int = 3, min_repeats: int = 20, max_repeats: int = 200,
            min_total_s: float = 0.5, setup: Callable[[], None] | None = None) -> dict:
    """Time `call` until there are at least `min_repeats` samples and `min_total_s` seconds of them.

    `setup`, if given, runs before every call and is not timed; it restores inputs that the kernel
    modifies. The garbage collector is off while the clock runs.
    """
    samples: list[int] = []
    clock = time.perf_counter_ns
    was_enabled = gc.isenabled()
    gc.collect()
    gc.disable()
    try:
        for _ in range(warmup):
            if setup:
                setup()
            call()
        total = 0
        while len(samples) < max_repeats and (len(samples) < min_repeats or total < min_total_s * 1e9):
            if setup:
                setup()
            t0 = clock()
            call()
            dt = clock() - t0
            samples.append(dt)
            total += dt
    finally:
        if was_enabled:
            gc.enable()
    s = sorted(x * 1e-9 for x in samples)
    return {
        "median_s": statistics.median(s),
        "iqr_s": _quantile(s, 0.75) - _quantile(s, 0.25),
        "min_s": s[0],
        "mean_s": statistics.fmean(s),
        "n_repeats": len(s),
        "samples_s": [x * 1e-9 for x in samples],
    }
