"""Adapted variants: the smallest rewrite that gets a kernel past a DOCC limitation.

The original always stays in the benchmark with whatever status it earned. All three rewrites here do the
same thing for the same reason (issue 1 in ISSUES_FOUND.md): DOCC 0.9.0 loses a running sum that starts from
a literal such as `0.0`, so event 0 is peeled off and the sums start from its computed terms instead.
"""

import numpy as np


def hawkes_carried_adapt1(t, n, T, mu, alpha, beta):
    A = 0.0
    ll = np.log(mu)
    comp = 1.0 - np.exp(-beta * (T - t[0]))
    prev = t[0]
    for i in range(1, n):
        A = np.exp(-beta * (t[i] - prev)) * (1.0 + A)
        ll = ll + np.log(mu + alpha * beta * A)
        comp = comp + (1.0 - np.exp(-beta * (T - t[i])))
        prev = t[i]
    return ll - mu * T - alpha * comp


def hawkes_twopass_adapt1(t, n, T, mu, alpha, beta, R):
    R[0] = 0.0
    for i in range(1, n):
        R[i] = np.exp(-beta * (t[i] - t[i - 1])) * (1.0 + R[i - 1])
    ll = np.log(mu + alpha * beta * R[0])
    comp = 1.0 - np.exp(-beta * (T - t[0]))
    for i in range(1, n):
        ll = ll + np.log(mu + alpha * beta * R[i])
        comp = comp + (1.0 - np.exp(-beta * (T - t[i])))
    return ll - mu * T - alpha * comp


def hawkes_multi_adapt1(t, n, T, mu, alpha, beta, K, grad_out):
    R = np.zeros(K)
    ll = np.log(mu)
    grad_out[0] = 1.0 / mu
    comp = alpha[0] * (1.0 - np.exp(-beta[0] * (T - t[0])))
    grad_out[1] = -(1.0 - np.exp(-beta[0] * (T - t[0])))
    for k in range(1, K):
        tail = 1.0 - np.exp(-beta[k] * (T - t[0]))
        comp = comp + alpha[k] * tail
        grad_out[k + 1] = -tail
    for i in range(1, n):
        dt = t[i] - t[i - 1]
        for k in range(K):
            R[k] = np.exp(-beta[k] * dt) * (1.0 + R[k])
        lam = mu
        for k in range(K):
            lam = lam + alpha[k] * beta[k] * R[k]
        inv = 1.0 / lam
        ll = ll + np.log(lam)
        grad_out[0] = grad_out[0] + inv
        for k in range(K):
            tail = 1.0 - np.exp(-beta[k] * (T - t[i]))
            comp = comp + alpha[k] * tail
            grad_out[k + 1] = grad_out[k + 1] + beta[k] * R[k] * inv - tail
    grad_out[0] = grad_out[0] - T
    return ll - mu * T - comp


_NOTE = "event 0 peeled off so that no running sum starts from a literal (issue 1)"

ADAPTED: dict[str, dict] = {
    "hawkes_carried_adapt1": {
        "from": "hawkes_carried", "fn": hawkes_carried_adapt1, "note": _NOTE,
        "label": "Hawkes, carried scalar (adapted)",
    },
    "hawkes_twopass_adapt1": {
        "from": "hawkes_twopass", "fn": hawkes_twopass_adapt1, "note": _NOTE,
        "label": "Hawkes, two-pass (adapted)",
    },
    "hawkes_multi_adapt1": {
        "from": "hawkes_multi", "fn": hawkes_multi_adapt1, "note": _NOTE,
        "label": "Hawkes, 4 scales + gradient (adapted)",
    },
}
