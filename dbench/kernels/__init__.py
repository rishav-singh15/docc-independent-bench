"""The kernel registry: every variant, how to build its arguments, and what a correct answer looks like.

`KernelVariant.fn` is the canonical source. CPython, Numba and DOCC all receive exactly that function.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from .. import CACHE_DIR, inputs
from ..config import FIR_FILTERS, FIR_TAPS, SIZES, STENCIL_SWEEPS
from . import adapted, bundle_adjust, fir, hawkes, matmul, stencil


@dataclass(frozen=True)
class KernelVariant:
    name: str
    kernel: str                                 # family: shares inputs, sizes and the reference output
    fn: Callable
    build_args: Callable[[str, int], tuple]     # (size, seed) -> positional arguments, freshly allocated
    out_kind: str                               # "scalar", "scalar+arrays", "arrays" or "returned array"
    out_args: tuple[int, ...]                   # positions of the arguments that carry outputs
    tol_class: str
    parallel_safe: bool                         # the outer loop may run in parallel
    idempotent: bool = True                     # False: inputs are modified, so reset them between calls
    adapted_from: str | None = None             # set on variants written to get past a DOCC limitation
    note: str = ""

    def outputs(self, result, args: tuple) -> list[np.ndarray]:
        """Everything the kernel computed, as a flat list of float64 arrays."""
        out = []
        if self.out_kind in ("scalar", "scalar+arrays", "returned array"):
            out.append(np.asarray(result, dtype=np.float64))
        out.extend(np.asarray(args[i], dtype=np.float64) for i in self.out_args)
        return out


# ---------------------------------------------------------------------------
# Arguments
# ---------------------------------------------------------------------------
def _hawkes_args(size, seed):
    t, T = inputs.hawkes_events(size, seed, multi=False)
    p = inputs.HAWKES_1
    return t, len(t), T, p["mu"], p["alpha"], p["beta"]


def _hawkes_twopass_args(size, seed):
    args = _hawkes_args(size, seed)
    return (*args, np.zeros(args[1]))


def _hawkes_multi_args(size, seed):
    t, T = inputs.hawkes_events(size, seed, multi=True)
    p = inputs.HAWKES_4
    alpha, beta = np.array(p["alpha"]), np.array(p["beta"])
    return t, len(t), T, p["mu"], alpha, beta, len(alpha), np.zeros(len(alpha) + 1)


def _ba_args(size, seed):
    b = inputs.bal_problem(size, seed)
    n = len(b["cam_idx"])
    outs = np.zeros((n, 2)), np.zeros((n, 2, 9)), np.zeros((n, 2, 3))
    return b["cams"], b["pts"], b["cam_idx"], b["pt_idx"], b["uv"], n, *outs


def _stencil_args(size, seed):
    A, sweeps = inputs.stencil_grid(size, seed)
    return A, A.copy(), A.shape[0], sweeps


def _matmul_args(size, seed):
    A, B = inputs.matmul_pair(size, seed)
    return A, B, np.zeros_like(A), A.shape[0]


def _matmul_at_args(size, seed):
    return inputs.matmul_pair(size, seed)


def _fir_args(size, seed):
    h, x = inputs.fir_problem(size, seed)
    return h, x, np.zeros((FIR_FILTERS, len(x))), FIR_FILTERS, FIR_TAPS, len(x)


# ---------------------------------------------------------------------------
# Variants
# ---------------------------------------------------------------------------
_ALL = [
    KernelVariant("hawkes_indexed", "hawkes", hawkes.hawkes_indexed, _hawkes_args, "scalar", (),
                  "reduction", False),
    KernelVariant("hawkes_carried", "hawkes", hawkes.hawkes_carried, _hawkes_args, "scalar", (),
                  "reduction", False),
    KernelVariant("hawkes_twopass", "hawkes", hawkes.hawkes_twopass, _hawkes_twopass_args, "scalar", (),
                  "reduction", False),
    KernelVariant("hawkes_multi", "hawkes_multi", hawkes.hawkes_multi, _hawkes_multi_args, "scalar+arrays",
                  (7,), "reduction", False),
    KernelVariant("ba_residual_jacobian", "ba", bundle_adjust.ba_residual_jacobian, _ba_args, "arrays",
                  (6, 7, 8), "jacobian", True),
    KernelVariant("stencil_loop", "stencil", stencil.stencil_loop, _stencil_args, "arrays", (0, 1),
                  "strict", True, idempotent=False),
    KernelVariant("stencil_slices", "stencil", stencil.stencil_slices, _stencil_args, "arrays", (0, 1),
                  "strict", True, idempotent=False),
    KernelVariant("matmul_loop", "matmul", matmul.matmul_loop, _matmul_args, "arrays", (2,),
                  "strict", True),
    KernelVariant("matmul_at", "matmul", matmul.matmul_at, _matmul_at_args, "returned array", (),
                  "strict", True),
    KernelVariant("fir_bank", "fir", fir.fir_bank, _fir_args, "arrays", (2,), "strict", True),
]
_ARGS = {v.name: v for v in _ALL}
for name, spec in adapted.ADAPTED.items():
    base = _ARGS[spec["from"]]
    _ALL.append(KernelVariant(name, base.kernel, spec["fn"], spec.get("build_args", base.build_args),
                              spec.get("out_kind", base.out_kind), spec.get("out_args", base.out_args),
                              base.tol_class, base.parallel_safe, base.idempotent,
                              adapted_from=base.name, note=spec["note"]))

VARIANTS: dict[str, KernelVariant] = {v.name: v for v in _ALL}

VARIANT_LABELS = {
    "hawkes_indexed": "Hawkes, indexed",
    "hawkes_carried": "Hawkes, carried scalar",
    "hawkes_twopass": "Hawkes, two-pass",
    "hawkes_multi": "Hawkes, 4 scales + gradient",
    "ba_residual_jacobian": "Bundle adjustment",
    "stencil_loop": "Stencil, loops",
    "stencil_slices": "Stencil, slices",
    "matmul_loop": "Matmul, loops",
    "matmul_at": "Matmul, @",
    "fir_bank": "FIR filter bank",
    **{name: spec["label"] for name, spec in adapted.ADAPTED.items()},
}


# ---------------------------------------------------------------------------
# Reference outputs
# ---------------------------------------------------------------------------
def _reference_outputs(kernel: str, size: str, seed: int) -> tuple[str, list[np.ndarray]]:
    """Compute the reference for one family with an implementation nobody is benchmarking for speed.

    Hawkes: CPython running the indexed recursion (itself checked against the O(n^2) definition in
    tests/). Everything else: a vectorised NumPy/SciPy formulation, cross-checked against CPython.
    """
    if kernel == "hawkes":
        v = VARIANTS["hawkes_indexed"]
        return "python", v.outputs(v.fn(*v.build_args(size, seed)), ())
    if kernel == "hawkes_multi":
        v = VARIANTS["hawkes_multi"]
        args = v.build_args(size, seed)
        return "python", v.outputs(v.fn(*args), args)
    if kernel == "ba":
        v = VARIANTS["ba_residual_jacobian"]
        args = v.build_args(size, seed)
        bundle_adjust.ba_vectorised(*args)
        return "numpy", v.outputs(None, args)
    if kernel == "stencil":
        v = VARIANTS["stencil_slices"]
        args = v.build_args(size, seed)
        v.fn(*args)
        return "numpy", v.outputs(None, args)
    if kernel == "matmul":
        A, B = inputs.matmul_pair(size, seed)
        return "numpy", [np.matmul(A, B)]
    if kernel == "fir":
        v = VARIANTS["fir_bank"]
        args = v.build_args(size, seed)
        fir.fir_scipy(*args)
        return "scipy", v.outputs(None, args)
    raise KeyError(kernel)


def reference(kernel: str, size: str, seed: int) -> tuple[str, list[np.ndarray]]:
    """The reference outputs, computed once and cached so that no worker spends time on them."""
    # A user's event file can change under the same name, so its content is part of the key
    tag = size if size != "real" else "real-" + hashlib.sha256(inputs.EVENTS_FILE.read_bytes()).hexdigest()[:10]
    path = CACHE_DIR / f"ref_{kernel}_{tag}_seed{seed}.npz"
    if not path.exists():
        source, outs = _reference_outputs(kernel, size, seed)
        if not all(np.all(np.isfinite(o)) and np.linalg.norm(o) > 0 for o in outs):
            raise ValueError(f"trivial or non-finite reference for {kernel}/{size}: the input builder is broken")
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp.npz")
        np.savez(tmp, source=np.array(source), **{f"out{i}": o for i, o in enumerate(outs)})
        tmp.replace(path)
    with np.load(path) as z:
        outs = [z[f"out{i}"] for i in range(len(z.files) - 1)]
        return str(z["source"]), outs


def problem_n(kernel: str, size: str) -> int:
    return len(inputs.load_real_events()) if size == "real" else SIZES[kernel][size]


def available_sizes(kernel: str) -> list[str]:
    """The sizes that can run on this machine: the built-in ones, plus real events if there is a file of them."""
    real = kernel in ("hawkes", "hawkes_multi") and inputs.EVENTS_FILE.exists()
    return list(SIZES[kernel]) + (["real"] if real else [])


__all__ = ["KernelVariant", "VARIANTS", "VARIANT_LABELS", "reference", "problem_n", "available_sizes",
           "STENCIL_SWEEPS"]
