"""Issue 9 (performance): the openmp target pays a division for every element of a nested loop.

It merges a perfectly nested pair of loops into one and works i and j out again, for every element, with a
division and a remainder. The vector instructions go with it. On 0.9.0 with two cores, the parallel version of
this stencil loses to the single-threaded one. Results are correct; only the speed suffers.

N is 2000 on purpose. At a power of two, such as 2048, the gap is wider for a reason unrelated to DOCC.
"""
import glob
import os
import statistics
import subprocess
import sys
import tempfile
import time

import numpy as np
from docc.python import native


def smooth(A, B, N):
    for i in range(1, N - 1):
        for j in range(1, N - 1):
            B[i, j] = 0.25 * (A[i - 1, j] + A[i + 1, j] + A[i, j - 1] + A[i, j + 1])


def measure(target, N=2000):
    rng = np.random.default_rng(0)
    A, B, check = rng.random((N, N)), np.zeros((N, N)), np.zeros((N, N))
    with tempfile.TemporaryDirectory() as folder:
        kernel = native(target=target)(smooth).compile(A, B, N, output_folder=f"{folder}/out")
        source = open(glob.glob(f"{folder}/out/*.cpp")[0]).read()
        kernel(A, B, N)
        check[1:-1, 1:-1] = 0.25 * (A[:-2, 1:-1] + A[2:, 1:-1] + A[1:-1, :-2] + A[1:-1, 2:])
        assert np.allclose(B, check)
        times = []
        for _ in range(60):
            t0 = time.perf_counter()
            kernel(A, B, N)
            times.append(time.perf_counter() - t0)
    print(1e3 * statistics.median(times), source.count(" % ("))


if len(sys.argv) > 1:
    measure(sys.argv[1])
    sys.exit()
ms, remainders = {}, {}
for target in ("sequential", "openmp"):         # one process each, so that each gets its own thread settings
    r = subprocess.run([sys.executable, __file__, target], capture_output=True, text=True, check=True)
    a, b = r.stdout.strip().splitlines()[-1].split()
    ms[target], remainders[target] = float(a), int(b)
    print(f"N=2000  {target:11s} {ms[target]:6.2f} ms   remainders in the generated C++: {remainders[target]}")
threads = os.environ.get("OMP_NUM_THREADS", os.cpu_count())
ratio = ms["openmp"] / ms["sequential"]
fast, plain = ratio <= 1.1, remainders["openmp"] == 0
ok = fast and plain
print(f"EXPECTED openmp ({threads} threads) no slower than sequential  ACTUAL {ratio:.1f}x the time  {'PASS' if fast else 'FAIL'}")
print(f"EXPECTED no remainder in the loop body  ACTUAL {remainders['openmp']}  {'PASS' if plain else 'FAIL'}")
print("PASS" if ok else "FAIL")
sys.exit(not ok)
