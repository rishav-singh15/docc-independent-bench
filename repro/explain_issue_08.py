"""Why does a pass called stride minimisation choose the order with the largest stride?

This is the scoring rule of opt/src/passes/normalization/stride_minimization.cpp (v0.9.0) in Python. It
measures the "stride" of a loop variable by which subscript position the variable appears in. By the time
it runs, `B[k, j]` has been flattened to the single subscript `j + k*_s0`, so a step in k (N elements) and a
step in j (one element) look the same. The tie-break then favours the variable that appears least often as
the innermost loop. That variable is k.

Runs without DOCC. The flattened subscripts are the ones DOCC dumps in stage py3.opt with DOCC_DEBUG=dump.
"""
import re
from itertools import permutations


def choose(accesses, source_order):
    best = best_scores = None
    for order in permutations(sorted(source_order)):
        scores = [{} for _ in order]
        for subscripts in accesses:
            for i, var in enumerate(order):
                position = next((j for j, s in enumerate(subscripts) if re.search(rf"\b{var}\b", s)), None)
                stride = 0 if position is None else len(subscripts) - position
                scores[i][stride] = scores[i].get(stride, 0) + 1
        better, equal = best is None, best is not None
        for i in reversed(range(len(order))) if best else ():       # the innermost loop decides first
            old, new = max(best_scores[i]), max(scores[i])
            key_old, key_new = (old, best_scores[i][old]), (new, scores[i][new])
            if key_new != key_old:
                better, equal = key_new < key_old, False
                break
        if better or (equal and order == tuple(source_order)):
            best, best_scores = order, scores
    return "-".join(best)


# C[i, j] = C[i, j] + A[i, k] * B[k, j]
flattened = [["k + i*_s0"], ["j + k*_s0"], ["j + i*_s0"], ["j + i*_s0"]]
two_dimensional = [["i", "k"], ["k", "j"], ["i", "j"], ["i", "j"]]
print("source order                                 i-k-j")
print("chosen from flattened subscripts, as shipped", choose(flattened, "ikj"))
print("chosen from two-dimensional subscripts      ", choose(two_dimensional, "ikj"))
