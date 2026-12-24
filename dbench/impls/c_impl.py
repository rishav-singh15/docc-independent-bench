"""Hand-written C, compiled ahead of time by csrc/build_c.py and called through ctypes."""

from __future__ import annotations

import ctypes
import json

import numpy as np

from .. import BUILD_DIR
from ..kernels import VARIANTS
from . import BuiltImpl, Unavailable

F64 = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
I64 = np.ctypeslib.ndpointer(dtype=np.int64, flags="C_CONTIGUOUS")
LONG, DBL = ctypes.c_long, ctypes.c_double

# variant -> (library, symbol, return type, argument types)
SIGNATURES = {
    "hawkes_indexed": ("hawkes", "hawkes_indexed", DBL, [F64, LONG, DBL, DBL, DBL, DBL]),
    "hawkes_carried": ("hawkes", "hawkes_carried", DBL, [F64, LONG, DBL, DBL, DBL, DBL]),
    "hawkes_twopass": ("hawkes", "hawkes_twopass", DBL, [F64, LONG, DBL, DBL, DBL, DBL, F64]),
    "hawkes_multi": ("hawkes_multi", "hawkes_multi", DBL, [F64, LONG, DBL, DBL, F64, F64, LONG, F64]),
    "ba_residual_jacobian": ("ba", "ba_residual_jacobian", None,
                             [F64, F64, I64, I64, F64, LONG, F64, F64, F64]),
    "stencil_loop": ("stencil", "stencil_loop", None, [F64, F64, LONG, LONG]),
    "matmul_loop": ("matmul", "matmul_loop", None, [F64, F64, F64, LONG]),
    "matmul_at": ("matmul", "matmul_blas", None, [F64, F64, F64, LONG]),
    "fir_bank": ("fir", "fir_bank", None, [F64, F64, F64, LONG, LONG, LONG]),
}


def build(variant: str, impl: str, threads: int) -> BuiltImpl:
    lib, symbol, restype, argtypes = SIGNATURES[variant]
    manifest_path = BUILD_DIR / "manifest.json"
    entry = json.loads(manifest_path.read_text()).get(f"{lib}_{impl}") if manifest_path.exists() else None
    if entry is None:
        raise Unavailable("C libraries not built; run python csrc/build_c.py")
    if entry["status"] != "ok":
        raise Unavailable(f"gcc failed on {lib}.c: {entry['error'][:300]}")
    try:
        fn = getattr(ctypes.CDLL(entry["path"]), symbol)
    except (OSError, AttributeError) as exc:
        raise Unavailable(str(exc)) from exc
    fn.restype, fn.argtypes = restype, argtypes

    if variant == "matmul_at":
        def call(A, B):                         # same contract as A @ B: allocate and return the product
            C = np.empty_like(A)
            fn(A, B, C, A.shape[0])
            return C
    else:
        call = fn
    return BuiltImpl(call, impl, variant, build_s=entry["seconds"], notes=entry["command"])


__all__ = ["build", "SIGNATURES", "VARIANTS"]
