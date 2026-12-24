"""Two questions about `main`, not bugs in 0.9.0: what makes some loops slower there with `sequential`?

Compiles three small kernels with the installed DOCC, changes one thing at a time in the generated C++, compiles that
with DOCC's own flags and times it. The arrays fit in the cache, so the arithmetic is what counts.

  * row_dots: since commit 1462f00f (12 December 2026) `main` writes `fma(a, b, sum)` where 0.9.0 wrote `a * b + sum`.
    Clang does not recognise the call as part of a reduction, and leaves every dot product scalar.
  * smooth: `main` writes `vectorize(disable)` on every parallel loop that nobody marked, and since commit bf0cae27
    (25 November 2026) no target marks any. 0.9.0 marks the innermost loops `vectorize(enable)`.
  * square: a matrix product in the good loop order, i-k-j, which is what the way around issue 8 gives. It has both
    changes at once, and only the second one costs time.

Run it under both versions. Results are the same everywhere; only the speed changes. The variants take turns, and the
fastest of 40 samples counts: on a shared machine, the slow ones say more about the neighbours than about the code.
"""
import ctypes
import glob
import os
import re
import subprocess
import tempfile
import time
from pathlib import Path

import docc
import numpy as np
from docc.python import native

FLAGS = ("-O3 -fno-strict-aliasing -march=native -mtune=native -mprefer-vector-width=512 -ffp-contract=fast -fassociative-math "
         "-freciprocal-math -fno-signed-zeros -funroll-loops -std=c++20 -fPIC -shared").split()   # as DOCC calls it


def smooth(A, B, N):
    for i in range(1, N - 1):
        for j in range(1, N - 1):
            B[i, j] = 0.25 * (A[i - 1, j] + A[i + 1, j] + A[i, j - 1] + A[i, j + 1])


def row_dots(A, B, N):
    for i in range(N):
        total = 0.0
        for j in range(N):
            total = total + A[i, j] * A[N - 1 - i, j]
        B[i, 0] = total


def square(A, B, N):
    for i in range(N):
        for j in range(N):
            B[i, j] = 0.0
        for k in range(N):
            a = A[i, k]
            for j in range(N):
                B[i, j] += a * A[k, j]


KERNELS = ((row_dots, {}, 100), (smooth, {}, 100), (square, {"normalize": False}, 1))   # function, options, calls per sample

EDITS = {
    "as generated": lambda text: text,
    "a * b + c instead of fma(a, b, c)": lambda text: re.sub(r"\bfma\((\w+), (\w+), (\w+)\)", r"\1 * \2 + \3", text),
    "without vectorize(disable)": lambda text: re.sub(r"#pragma clang loop vectorize\(disable\).*", "", text),
}


def microseconds(function, arguments, calls):
    t0 = time.perf_counter()
    for _ in range(calls):
        function(*arguments)
    return 1e6 * (time.perf_counter() - t0) / calls


if hasattr(os, "sched_setaffinity"):
    os.sched_setaffinity(0, {max(os.sched_getaffinity(0))})
N = 250
A = np.random.default_rng(0).random((N, N))
include = Path(docc.__path__[0]) / "include"
compiler = os.environ.get("DOCC_BACKEND_COMPILER", "clang++-21")
for f, options, calls in KERNELS:
    print(f.__name__)
    expected = None
    with tempfile.TemporaryDirectory() as folder:
        native(target="sequential", **options)(f).compile(A, np.zeros((N, N)), N, output_folder=f"{folder}/out")
        source = Path(glob.glob(f"{folder}/out/*.cpp")[0])
        text = source.read_text()
        # e.g. `double *A, double *B, int64_t N, int64_t _s0`: pointers first, and here every size is N
        parameters = re.search(rf"\b{f.__name__}_sdfg\((.*?)\)", text, re.S)[1].split(",")
        variants = {}
        for i, (name, edit) in enumerate(EDITS.items()):
            changed = edit(text)
            if i and changed == text:
                continue
            path = source.with_name(f"variant{i}.cpp")
            path.write_text(changed)
            subprocess.run([compiler, *FLAGS, f"-I{include}", f"-I{source.parent}", str(path), "-o", f"{folder}/{i}.so"], check=True)
            B = np.zeros((N, N))
            arrays = iter((A, B))
            arguments = [next(arrays).ctypes.data_as(ctypes.c_void_p) if "*" in p else ctypes.c_int64(N) for p in parameters]
            variants[name] = getattr(ctypes.CDLL(f"{folder}/{i}.so"), f"{f.__name__}_sdfg"), arguments
            variants[name][0](*arguments)
            expected = B.copy() if expected is None else expected
            assert np.allclose(B, expected, rtol=1e-12, atol=0) and B.any()
        samples = {name: [] for name in variants}
        for _ in range(40):
            for name, variant in variants.items():
                samples[name].append(microseconds(*variant, calls))
            time.sleep(0.05)
        for name in EDITS:
            print(f"  {name:34s} {min(samples[name]):7.1f} us" if name in samples else f"  {name:34s}      not in the generated code")
