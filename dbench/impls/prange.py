"""Derive the parallel sources by text, without importing Numba (the app shows them on a machine without it)."""

import inspect
import textwrap

from ..kernels import VARIANTS

# variant -> the header of its parallel-safe outer loop
PARALLEL_LOOP = {
    "ba_residual_jacobian": "for o in range(n_obs):",
    "stencil_loop": "for i in range(1, N - 1):",
    "matmul_loop": "for i in range(N):",
    "fir_bank": "for f in range(F):",
}


def prange_source(variant: str) -> str:
    """The canonical source with its outer loop turned into a prange loop."""
    header = PARALLEL_LOOP[variant]
    src = textwrap.dedent(inspect.getsource(VARIANTS[variant].fn))
    if header not in src:
        raise ValueError(f"{variant}: loop header {header!r} not found; the canonical source changed")
    return src.replace(header, header.replace("range(", "prange(", 1))
