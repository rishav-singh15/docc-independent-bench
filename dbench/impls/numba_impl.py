"""Numba: strict, fastmath, and parallel.

The parallel sources are the canonical ones with a single loop header changed from range to prange (see
prange.py), so the loop bodies cannot drift apart.
"""

import numba
import numpy as np

from ..kernels import VARIANTS
from . import BuiltImpl
from .prange import PARALLEL_LOOP, prange_source


def prange_function(variant: str):
    namespace = {"np": np, "prange": numba.prange}
    exec(compile(prange_source(variant), f"<{variant} with prange>", "exec"), namespace)
    return namespace[VARIANTS[variant].fn.__name__]


def build(variant: str, impl: str, threads: int) -> BuiltImpl:
    fn = VARIANTS[variant].fn
    if impl == "numba":
        return BuiltImpl(numba.njit(cache=False)(fn), impl, variant, notes="njit")
    if impl == "numba_fast":
        return BuiltImpl(numba.njit(cache=False, fastmath=True)(fn), impl, variant, notes="njit(fastmath=True)")
    if variant in PARALLEL_LOOP:
        fn, note = prange_function(variant), "njit(parallel=True), prange on the outer loop"
    else:
        note = "njit(parallel=True), array expressions parallelised by Numba"
    return BuiltImpl(numba.njit(cache=False, parallel=True)(fn), impl, variant, notes=note)
