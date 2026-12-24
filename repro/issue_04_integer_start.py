"""Issue 4: a sum that starts from `0` instead of `0.0` stays an integer and drops every fraction.

Python (and Numba) promote `s` to float at the first `s + x[i]`. DOCC fixes the type of `s` at its first
assignment and truncates each new value to int64.
"""
import sys

import numpy as np
from docc.python import native


def total(x, n):
    s = 0
    for i in range(n):
        s += x[i]
    return s


x = np.array([0.5, 0.5, 0.5, 0.5])
ok = True
for target in ("none", "sequential", "openmp"):
    expected, actual = total(x, 4), native(target=target)(total)(x, 4)
    good = bool(np.isclose(expected, actual))
    ok &= good
    print(f"{target:10s} EXPECTED {expected}  ACTUAL {actual}  {'PASS' if good else 'FAIL'}")
print("PASS" if ok else "FAIL")
sys.exit(not ok)
