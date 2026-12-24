"""Issue 1: a scalar that carries a value between iterations is replaced by its starting literal.

`prev` starts at 0.0 and is updated at the end of every iteration, so iteration i should see x[i - 1].
DOCC reads 0.0 in every iteration. Which loops are hit depends on the version: two running sums are enough
on 0.9.0, a running maximum on `main` as of 23 December 2026.
"""
import sys

import numpy as np
from docc.python import native


def total_variation(x, n):
    total = 0.0
    prev = 0.0
    for i in range(n):
        total = total + np.abs(x[i] - prev)
        prev = x[i]
    return total


def sum_and_sum_of_squares(x, n):
    s = 0.0
    m = 0.0
    for i in range(n):
        s = s + x[i]
        m = m + x[i] * x[i]
    return s, m


def running_maximum(x, n):
    largest = 0.0
    for i in range(n):
        if x[i] > largest:
            largest = x[i]
    return largest


ok = True
for f, x in ((total_variation, [1.0, 2.0, 4.0]), (sum_and_sum_of_squares, [1.0, 2.0, 4.0]), (running_maximum, [1.0, 4.0, 2.0])):
    x = np.array(x)
    for target in ("none", "sequential", "openmp"):
        expected = np.array(f(x, 3), dtype=float)
        actual = np.array(native(target=target)(f)(x, 3), dtype=float)
        good = np.allclose(expected, actual)
        ok &= good
        print(f"{f.__name__:23s} {target:10s} EXPECTED {expected}  ACTUAL {actual}  {'PASS' if good else 'FAIL'}")
print("PASS" if ok else "FAIL")
sys.exit(not ok)
