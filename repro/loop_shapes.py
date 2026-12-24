"""Which loops does DOCC get wrong? 23 small ones, compared with plain Python.

    python loop_shapes.py                              a table for the installed DOCC
    python loop_shapes.py --record "docc-compiler 0.9.0"    also store it in results/loop_shapes.json

This is how the trigger of issue 1 was mapped out, and how issues 4 (`count_int_init`) and 5 (`swap_fib`) turned up.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from docc.python import native

LOOPS = {}


def loop(f):
    LOOPS[f.__name__] = f
    return f


@loop
def sum1(x, y, n):
    s = 0.0
    for i in range(n):
        s = s + x[i]
    return s


@loop
def sumsq(x, y, n):
    m = 0.0
    for i in range(n):
        m = m + x[i]*x[i]
    return m


@loop
def sumsq_aug(x, y, n):
    m = 0.0
    for i in range(n):
        m += x[i]*x[i]
    return m


@loop
def two_plain(x, y, n):
    s = 0.0
    m = 0.0
    for i in range(n):
        s = s + x[i]
        m = m + y[i]
    return s + 1000.0*m


@loop
def two_with_product_combined(x, y, n):
    s = 0.0
    m = 0.0
    for i in range(n):
        s = s + x[i]
        m = m + x[i]*x[i]
    return s + 1000.0*m


@loop
def two_with_product_swapped(x, y, n):
    s = 0.0
    m = 0.0
    for i in range(n):
        m = m + x[i]*x[i]
        s = s + x[i]
    return s + 1000.0*m


@loop
def prev_diff(x, y, n):
    acc = 0.0
    prev = 0.0
    for i in range(n):
        acc = acc + (x[i] - prev)*(x[i] - prev)
        prev = x[i]
    return acc


@loop
def prev_diff_abs(x, y, n):
    acc = 0.0
    prev = 0.0
    for i in range(n):
        acc = acc + np.abs(x[i] - prev)
        prev = x[i]
    return acc


@loop
def prev_nonconst_init(x, y, n):
    acc = 0.0
    prev = x[0]
    for i in range(n):
        acc = acc + np.abs(x[i] - prev)
        prev = x[i]
    return acc


@loop
def prev_branch(x, y, n):
    acc = 0.0
    prev = 0.0
    for i in range(n):
        if i > 0:
            acc = acc + np.abs(x[i] - prev)
        prev = x[i]
    return acc


@loop
def ema(x, y, n):
    a = 0.0
    for i in range(n):
        a = 0.9*a + 0.1*x[i]
    return a


@loop
def ema_and_sum(x, y, n):
    a = 0.0
    s = 0.0
    for i in range(n):
        a = 0.9*a + 0.1*x[i]
        s = s + a
    return s


@loop
def horner(x, y, n):
    a = 0.0
    for i in range(n):
        a = a*0.5 + x[i]
    return a


@loop
def running_max(x, y, n):
    m = 0.0
    for i in range(n):
        if x[i] > m:
            m = x[i]
    return m


@loop
def count_int_init(x, y, n):
    s = 0
    for i in range(n):
        s = s + x[i]
    return s


@loop
def swap_fib(x, y, n):
    a = 0.0
    b = 1.0
    for i in range(n):
        a, b = b, a + b
    return a


@loop
def swap_tmp(x, y, n):
    a = 0.0
    b = 1.0
    for i in range(n):
        c = a + b
        a = b
        b = c
    return a


@loop
def variance_onepass(x, y, n):
    mean = 0.0
    m2 = 0.0
    for i in range(n):
        d = x[i] - mean
        mean = mean + d/(i+1)
        m2 = m2 + d*(x[i]-mean)
    return m2/n


@loop
def tuple_two_plain(x, y, n):
    s = 0.0
    m = 0.0
    for i in range(n):
        s = s + x[i]
        m = m + y[i]
    return s, m


@loop
def tuple_const(x, y, n):
    return x[0], y[0]


@loop
def dot(x, y, n):
    s = 0.0
    for i in range(n):
        s = s + x[i]*y[i]
    return s


@loop
def two_dots(x, y, n):
    s = 0.0
    m = 0.0
    for i in range(n):
        s = s + x[i]*x[i]
        m = m + x[i]*y[i]
    return s + 1000.0*m


@loop
def while_sum(x, y, n):
    s = 0.0
    i = 0
    while i < n:
        s = s + x[i]*x[i]
        i = i + 1
    return s


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--record", help="name of the column in results/loop_shapes.json")
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    x, y, n = rng.random(50), rng.random(50) + 1.0, 50
    targets = ("none", "sequential", "openmp")
    verdicts = {}
    print(f"{'loop':28s}" + "".join(f"{t:>12s}" for t in targets))
    for name, f in LOOPS.items():
        expected = np.array(f(x, y, n), dtype=float)
        verdicts[name] = {}
        for t in targets:
            actual = np.array(native(target=t)(f)(x, y, n), dtype=float)
            verdicts[name][t] = "ok" if np.allclose(actual, expected, rtol=1e-9) else "wrong"
        print(f"{name:28s}" + "".join(f"{verdicts[name][t]:>12s}" for t in targets))
    if a.record:
        path = Path(__file__).resolve().parents[1] / "results" / "loop_shapes.json"
        record = json.loads(path.read_text()) if path.exists() else {}
        record[a.record] = verdicts
        path.write_text(json.dumps(record, indent=1))


if __name__ == "__main__":
    main()
