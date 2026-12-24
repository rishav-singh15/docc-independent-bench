"""Issue 5: `a, b = b, a` runs as `a = b; b = a`, so both names end up with the same value.

Python evaluates the whole right-hand side before assigning. DOCC lowers the pairs one after another.
"""
import sys

import numpy as np
from docc.python import native


def swap(x, out):
    a = x[0]
    b = x[1]
    a, b = b, a
    out[0] = a
    out[1] = b


def swap_elements(x, out):
    out[0] = x[0]
    out[1] = x[1]
    out[0], out[1] = out[1], out[0]


x = np.array([1.0, 2.0])
ok = True
for f in (swap, swap_elements):
    for target in ("none", "sequential", "openmp"):
        expected, actual = np.zeros(2), np.zeros(2)
        f(x, expected)
        native(target=target)(f)(x, actual)
        good = np.array_equal(expected, actual)
        ok &= good
        print(f"{f.__name__:14s} {target:10s} EXPECTED {expected}  ACTUAL {actual}  {'PASS' if good else 'FAIL'}")
print("PASS" if ok else "FAIL")
sys.exit(not ok)
