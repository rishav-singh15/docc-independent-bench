"""build(kernel_variant, impl, threads) -> something callable, or a stated reason why not."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from ..config import C_IMPLS, DOCC_IMPLS, PYTHON_SIZES
from ..kernels import VARIANTS


class NotApplicable(Exception):
    """This implementation does not exist for this kernel, for a reason worth recording."""


class Unavailable(Exception):
    """The toolchain this implementation needs is missing on this machine."""


@dataclass
class BuiltImpl:
    call: Callable[..., Any]
    impl: str
    kernel: str
    build_s: float = 0.0            # work done before the first call (for C: the gcc run)
    notes: str = ""
    options: dict = field(default_factory=dict)


HAWKES_FAMILY = ("hawkes", "hawkes_multi")
NO_VECTORISED = "each step needs the previous one, so there is no vectorised form (this is where compilers matter)"
NOT_PARALLEL = "the recursion is serial: no outer loop can run in parallel"


def not_applicable(variant: str, impl: str) -> str | None:
    """Why (variant, impl) is not part of the benchmark, or None if it is."""
    v = VARIANTS[variant]
    if impl == "numpy":
        if v.kernel in HAWKES_FAMILY:
            return NO_VECTORISED
    if impl in ("numba_par", "c_O3_omp") and not v.parallel_safe:
        return NOT_PARALLEL
    if impl == "numba_par" and variant == "matmul_at":
        return "np.matmul already runs in threaded BLAS"
    if impl in ("c_O3_fast", "c_O3_omp") and variant == "matmul_at":
        return "a single BLAS call: compiler flags do not matter"
    if impl in C_IMPLS and variant == "stencil_slices":
        return "C has no slice expressions; see stencil_loop"
    if impl in C_IMPLS and v.adapted_from:
        return f"same C code as {v.adapted_from}"
    return None


def skipped(variant: str, impl: str, size: str) -> str | None:
    if impl == "python" and size not in PYTHON_SIZES:
        return "the interpreter is only timed at the tiny and S sizes"
    return None


def build(variant: str, impl: str, threads: int = 1) -> BuiltImpl:
    reason = not_applicable(variant, impl)
    if reason:
        raise NotApplicable(reason)
    if impl == "python":
        from .python_impl import build as make
    elif impl == "numpy":
        from .numpy_impl import build as make
    elif impl.startswith("numba"):
        from .numba_impl import build as make
    elif impl in DOCC_IMPLS:
        from .docc_impl import build as make
    elif impl in C_IMPLS:
        from .c_impl import build as make
    else:
        raise KeyError(impl)
    return make(variant, impl, threads)
