"""Issue 3: a computed negative index reads and writes outside the array instead of wrapping around.

`x[i - 1]` at i = 0 is the usual way to write a periodic boundary. Python, NumPy and Numba take the last
element. DOCC takes the memory just before the array. The arrays here are views into a larger buffer, so
that memory belongs to this script and holds the recognisable value 1000.
"""
import sys

import numpy as np
from docc.python import native


def periodic_difference(x, out, n):
    for i in range(n):
        out[i] = x[i] - x[i - 1]


def reverse(x, out, n):
    for i in range(n):
        out[i] = x[-i - 1]


def shift_left(x, out, n):
    for i in range(n):
        out[i - 1] = x[i]


def run(f):
    x_buffer, out_buffer = np.full(12, 1000.0), np.full(12, 1000.0)
    x, out = x_buffer[4:8], out_buffer[4:8]
    x[:] = [1.0, 2.0, 4.0, 8.0]
    f(x, out, 4)
    return out_buffer[3:9]                  # the first and last of these lie outside `out` and must stay 1000


ok = True
for f in (periodic_difference, reverse, shift_left):
    for target in ("none", "sequential", "openmp"):
        expected, actual = run(f), run(native(target=target)(f))
        good = np.array_equal(expected, actual)
        ok &= good
        print(f"{f.__name__:20s} {target:10s} EXPECTED {expected}  ACTUAL {actual}  {'PASS' if good else 'FAIL'}")
print("PASS" if ok else "FAIL")
sys.exit(not ok)
