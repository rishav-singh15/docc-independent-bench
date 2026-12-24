"""Vectorised NumPy/SciPy: what a careful user would write without a compiler."""

from ..kernels import bundle_adjust, fir, matmul, stencil
from . import BuiltImpl

VECTORISED = {
    "ba_residual_jacobian": (bundle_adjust.ba_vectorised, "batched matrix products"),
    "stencil_loop": (stencil.stencil_slices, "slice expressions"),
    "stencil_slices": (stencil.stencil_slices, "the canonical source, run by NumPy"),
    "matmul_loop": (matmul.matmul_numpy, "np.matmul (NumPy's bundled OpenBLAS)"),
    "matmul_at": (matmul.matmul_at, "np.matmul (NumPy's bundled OpenBLAS)"),
    "fir_bank": (fir.fir_scipy, "scipy.signal.lfilter per filter"),
}


def build(variant: str, impl: str, threads: int) -> BuiltImpl:
    fn, note = VECTORISED[variant]
    return BuiltImpl(fn, impl, variant, notes=note)
