"""Sizes, tolerances, implementation names and the benchmark configuration."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import yaml

# ---------------------------------------------------------------------------
# Implementations
# ---------------------------------------------------------------------------
IMPLS = [
    "python",           # the canonical source, run by CPython: the reference semantics
    "numpy",            # vectorised NumPy/SciPy, where a vectorised form exists
    "numba",            # numba.njit
    "numba_fast",       # numba.njit(fastmath=True)
    "numba_par",        # numba.njit(parallel=True) on a separate prange source
    "docc_none",        # @native, DOCC's default target ("compile as is")
    "docc_seq",         # @native(target="sequential")
    "docc_seq_nonorm",  # target="sequential", normalize=False: keeps the loop order of the source (issue 8)
    "docc_seq_strict",  # target="sequential" with the FP options DOCC exposes turned off
    "docc_omp",         # @native(target="openmp")
    "c_O3",             # hand-written C, gcc -O3 -march=native
    "c_O3_fast",        # ... plus -ffast-math
    "c_O3_omp",         # ... plus -fopenmp (without -ffast-math)
]
DOCC_IMPLS = ["docc_none", "docc_seq", "docc_seq_nonorm", "docc_seq_strict", "docc_omp"]
C_IMPLS = ["c_O3", "c_O3_fast", "c_O3_omp"]
PARALLEL_IMPLS = ["numba_par", "docc_omp", "c_O3_omp"]

IMPL_LABELS = {
    "python": "CPython",
    "numpy": "NumPy / SciPy",
    "numba": "Numba",
    "numba_fast": "Numba fastmath",
    "numba_par": "Numba parallel",
    "docc_none": "DOCC none",
    "docc_seq": "DOCC sequential",
    "docc_seq_nonorm": "DOCC seq., no normalising",
    "docc_seq_strict": "DOCC seq., no FMA",
    "docc_omp": "DOCC openmp",
    "c_O3": "C -O3",
    "c_O3_fast": "C -O3 -ffast-math",
    "c_O3_omp": "C -O3 OpenMP",
}

# ---------------------------------------------------------------------------
# Correctness
# ---------------------------------------------------------------------------
# |out - ref| <= atol + rtol * |ref|, elementwise.
TOL = {
    "strict": dict(rtol=1e-12, atol=1e-12),
    "reduction": dict(rtol=1e-9, atol=1e-9),
    "fastmath": dict(rtol=1e-7, atol=1e-9),
    "jacobian": dict(rtol=1e-9, atol=1e-11),
}
# Implementations allowed to reorder floating-point operations. DOCC belongs here because it always
# passes -fassociative-math, -freciprocal-math and -ffp-contract=fast to clang.
REORDERING_IMPLS = {"numba_fast", "c_O3_fast", *DOCC_IMPLS}


def tolerance_class(kernel_tol_class: str, impl: str) -> str:
    """The tolerance class that applies to one (kernel, implementation) pair."""
    if impl in REORDERING_IMPLS and kernel_tol_class in ("reduction", "jacobian"):
        return "fastmath"
    return kernel_tol_class


# ---------------------------------------------------------------------------
# Problem sizes, per kernel family
# ---------------------------------------------------------------------------
SIZES = {
    "hawkes": {"tiny": 2_000, "S": 10_000, "M": 100_000, "L": 1_000_000},
    "hawkes_multi": {"tiny": 2_000, "S": 10_000, "M": 100_000, "L": 1_000_000},
    "ba": {"tiny": 2_000, "S": 10_000, "M": 100_000, "L": 400_000, "ladybug": 31_843},
    "stencil": {"tiny": 64, "S": 256, "Mminus": 1000, "M": 1024, "L": 2048},
    "matmul": {"tiny": 64, "S": 128, "Mminus": 500, "M": 512, "L": 1024},
    "fir": {"tiny": 10_000, "S": 100_000, "M": 1_000_000},
}
# "Mminus" is M made 2% smaller. Powers of two are an awkward size for arrays, and this shows by how much.
# "real" is your own data/raw/events.csv, if there is one.
SIZE_ORDER = ["tiny", "S", "ladybug", "real", "Mminus", "M", "L"]
STENCIL_SWEEPS = {"tiny": 5, "S": 50, "Mminus": 50, "M": 50, "L": 50}
FIR_FILTERS, FIR_TAPS = 8, 64

# The interpreter is only timed where a call stays affordable.
PYTHON_SIZES = ("tiny", "S")


# ---------------------------------------------------------------------------
# Run configuration
# ---------------------------------------------------------------------------
@dataclass
class BenchConfig:
    name: str
    kernels: list[str]                      # variant names, or ["all"]
    impls: list[str]                        # implementation names, or ["all"]
    sizes: list[str]
    threads: list[int | str]                # e.g. [1, "nproc"]
    rounds: int = 3
    warmup: int = 3
    min_repeats: int = 20
    max_repeats: int = 200
    min_total_s: float = 0.5
    slow_call_s: float = 1.0                # a call slower than this gets the reduced schedule below
    slow_warmup: int = 1
    slow_min_repeats: int = 5
    timeout_s: int = 600
    budget_min: float = 100.0               # projected minutes above which the run is thinned out
    once: list[str] = field(default_factory=lambda: ["python"])     # context only: timed in round 1
    only_sizes: dict[str, list[str]] = field(default_factory=dict)  # implementation -> the sizes worth running it at
    extra_rounds: list[dict] = field(default_factory=list)          # more rounds afterwards; each entry overrides fields above
    wait_for_quiet: bool = True             # hold each measurement until the 1-min load is below nproc + 0.5
    seed: int = 0
    output_dir: str = "results"

    @classmethod
    def from_yaml(cls, path: str | Path) -> "BenchConfig":
        raw = yaml.safe_load(Path(path).read_text())
        known = {f.name for f in fields(cls)}
        unknown = set(raw) - known
        if unknown:
            raise ValueError(f"{path}: unknown keys {sorted(unknown)}")
        return cls(**raw)

    def as_dict(self) -> dict:
        return asdict(self)
