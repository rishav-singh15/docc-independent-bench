"""Issue 6: `raise` and `assert` compile to nothing, so input checks silently disappear."""
import sys

import numpy as np
from docc.python import native


def checked_with_raise(x, n):
    if n > 2:
        raise ValueError("n is too large")
    return x[0]


def checked_with_assert(x, n):
    assert n <= 2
    return x[0]


def outcome(f):
    try:
        return f"returned {f(np.array([1.0, 2.0, 4.0]), 3)}"
    except Exception as exc:                # an error at compile time would be a fine answer too
        return type(exc).__name__


ok = True
for f in (checked_with_raise, checked_with_assert):
    expected, actual = outcome(f), outcome(native(f))
    good = not actual.startswith("returned")
    ok &= good
    print(f"{f.__name__:20s} EXPECTED {expected} (or a compile-time error)  ACTUAL {actual}  {'PASS' if good else 'FAIL'}")
print("PASS" if ok else "FAIL")
sys.exit(not ok)
