"""Issue 8 (performance): normalisation turns a cache-friendly loop order into the worst one.

The source is i-k-j, whose inner loop runs along rows of B and C. The `sequential` and `openmp` targets
rewrite it as i-j-k, whose inner loop strides down a column of B, and end up slower than `target="none"`.
Results are correct; only the speed suffers. explain_issue_08.py shows why the pass prefers i-j-k.

N is 500 on purpose. At a power of two, such as 512, walking down a column is slower still.
"""
import statistics
import subprocess
import sys
import time

import numpy as np
from docc.python import native

CASES = {"none": dict(target="none"), "sequential": dict(target="sequential"),
         "sequential, normalize=False": dict(target="sequential", normalize=False)}


def matmul(A, B, C, N):
    for i in range(N):
        for j in range(N):
            C[i, j] = 0.0
        for k in range(N):
            for j in range(N):
                C[i, j] = C[i, j] + A[i, k] * B[k, j]


def median_ms(options, N=500):
    rng = np.random.default_rng(0)
    A, B, C = rng.random((N, N)), rng.random((N, N)), np.zeros((N, N))
    kernel = native(**options)(matmul).compile(A, B, C, N)
    kernel(A, B, C, N)
    assert np.allclose(C, A @ B)
    times = []
    for _ in range(9):
        t0 = time.perf_counter()
        kernel(A, B, C, N)
        times.append(time.perf_counter() - t0)
    return 1e3 * statistics.median(times)


if len(sys.argv) > 1:                       # one case per process, because of issue 2
    print(median_ms(CASES[sys.argv[1]]))
    sys.exit()
ms = {}
for name in CASES:
    r = subprocess.run([sys.executable, __file__, name], capture_output=True, text=True, check=True)
    ms[name] = float(r.stdout.strip().splitlines()[-1])
    print(f"N=500  {name:28s} {ms[name]:7.1f} ms")
ratio = ms["sequential"] / ms["sequential, normalize=False"]
ok = ratio <= 1.5
print(f"EXPECTED normalising does not slow it down  ACTUAL {ratio:.1f}x the time  {'PASS' if ok else 'FAIL'}")
print("PASS" if ok else "FAIL")
sys.exit(not ok)
