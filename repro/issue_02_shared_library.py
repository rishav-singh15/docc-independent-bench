"""Issue 2: two different functions with the same name run the same machine code.

The build folder is named after the source file, the function's name, the target and the argument types, but
not after the function's body or its closure. The second function is compiled to the path of the first, and
the dynamic loader hands back the library that is already loaded under that path.
"""
import sys

import numpy as np
from docc.python import native


def make_shift(amount):
    def shift(x, n):
        for i in range(n):
            x[i] = x[i] + amount
    return shift


def define_combine(kind):
    if kind == "sum":
        def combine(x, n):
            return x[0] + x[1]
    else:
        def combine(x, n):
            return x[0] * x[1]
    return combine


ok = True

print("a closure factory")
for amount in (1.0, 10.0):
    expected, actual = np.zeros(3), np.zeros(3)
    make_shift(amount)(expected, 3)
    native(make_shift(amount))(actual, 3)
    good = np.array_equal(expected, actual)
    ok &= good
    print(f"  shift by {amount:4.1f}   EXPECTED {expected}  ACTUAL {actual}  {'PASS' if good else 'FAIL'}")

print("two functions that share a name")
x = np.array([3.0, 4.0])
for kind in ("sum", "product"):
    expected, actual = define_combine(kind)(x, 2), native(define_combine(kind))(x, 2)
    good = bool(expected == actual)
    ok &= good
    print(f"  {kind:7s}         EXPECTED {expected}  ACTUAL {actual}  {'PASS' if good else 'FAIL'}")

print("PASS" if ok else "FAIL")
sys.exit(not ok)
