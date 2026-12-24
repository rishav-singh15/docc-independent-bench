"""K1 and K2: Hawkes process log-likelihoods.

Events t_1 < ... < t_n on [0, T], excitation kernel phi(s) = alpha beta exp(-beta s).

    R_1 = 0,  R_i = exp(-beta (t_i - t_{i-1})) (1 + R_{i-1})
    ll  = sum_i log(mu + alpha beta R_i) - mu T - alpha sum_i (1 - exp(-beta (T - t_i)))

The recursion turns an O(n^2) double sum into O(n), but each step needs the one before it, so NumPy has
no vectorised form. The three K1 functions are the same formula written three ways; a compiler should
return the same number for all of them.
"""

import numpy as np


def hawkes_indexed(t, n, T, mu, alpha, beta):
    """K1a: the previous event is read from the array; event 0 is handled before the loop."""
    R = 0.0
    ll = np.log(mu)
    comp = 1.0 - np.exp(-beta * (T - t[0]))
    for i in range(1, n):
        R = np.exp(-beta * (t[i] - t[i - 1])) * (1.0 + R)
        ll = ll + np.log(mu + alpha * beta * R)
        comp = comp + (1.0 - np.exp(-beta * (T - t[i])))
    return ll - mu * T - alpha * comp


def hawkes_carried(t, n, T, mu, alpha, beta):
    """K1b: the previous event is carried from one iteration to the next in a scalar."""
    A = 0.0
    ll = 0.0
    prev = 0.0
    comp = 0.0
    for i in range(n):
        if i > 0:
            A = np.exp(-beta * (t[i] - prev)) * (1.0 + A)
        ll = ll + np.log(mu + alpha * beta * A)
        comp = comp + (1.0 - np.exp(-beta * (T - t[i])))
        prev = t[i]
    return ll - mu * T - alpha * comp


def hawkes_twopass(t, n, T, mu, alpha, beta, R):
    """K1c: pass 1 stores the recursion in R, pass 2 reduces over it (more memory traffic)."""
    R[0] = 0.0
    for i in range(1, n):
        R[i] = np.exp(-beta * (t[i] - t[i - 1])) * (1.0 + R[i - 1])
    ll = 0.0
    comp = 0.0
    for i in range(n):
        ll = ll + np.log(mu + alpha * beta * R[i])
        comp = comp + (1.0 - np.exp(-beta * (T - t[i])))
    return ll - mu * T - alpha * comp


def hawkes_multi(t, n, T, mu, alpha, beta, K, grad_out):
    """K2: K exponential scales at once, plus the gradient with respect to (mu, alpha_1..alpha_K)."""
    R = np.zeros(K)
    for k in range(K + 1):
        grad_out[k] = 0.0
    ll = 0.0
    comp = 0.0
    for i in range(n):
        if i > 0:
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


# ---------------------------------------------------------------------------
# Independent checks
# ---------------------------------------------------------------------------
def hawkes_direct(t, T, mu, alpha, beta):
    """The definition, with no recursion: R_i = sum_{j<i} exp(-beta (t_i - t_j)). O(n^2); keep n small."""
    t = np.asarray(t)
    alpha, beta = np.atleast_1d(alpha), np.atleast_1d(beta)
    gaps = t[:, None] - t[None, :]
    lam = np.full(t.size, float(mu))
    comp = 0.0
    for a, b in zip(alpha, beta):
        R = np.where(gaps > 0, np.exp(-b * np.where(gaps > 0, gaps, 0.0)), 0.0).sum(axis=1)
        lam += a * b * R
        comp += a * np.sum(1.0 - np.exp(-b * (T - t)))
    return float(np.sum(np.log(lam)) - mu * T - comp)
