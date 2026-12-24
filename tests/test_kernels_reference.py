"""Do the kernels compute what the formulas say? Checked against independent definitions."""

import numpy as np
import pytest

from dbench import inputs
from dbench.kernels import VARIANTS, fir, hawkes, matmul, reference, stencil


@pytest.fixture(scope="module")
def events():
    p = inputs.HAWKES_1
    t = inputs.simulate_hawkes(500, p["mu"], p["alpha"], p["beta"], seed=3)
    return t, len(t), float(t[-1] + 1.0), p["mu"], p["alpha"], p["beta"]


def test_hawkes_forms_agree_with_the_definition(events):
    t, n, T, mu, alpha, beta = events
    direct = hawkes.hawkes_direct(t, T, mu, alpha, beta)
    assert hawkes.hawkes_indexed(*events) == pytest.approx(direct, rel=1e-10)
    assert hawkes.hawkes_carried(*events) == pytest.approx(direct, rel=1e-10)
    assert hawkes.hawkes_twopass(*events, np.zeros(n)) == pytest.approx(direct, rel=1e-10)


def test_hawkes_recursion_at_two_thousand_events():
    args = VARIANTS["hawkes_indexed"].build_args("tiny", 0)
    t, _, T, mu, alpha, beta = args
    assert len(t) == 2_000
    assert hawkes.hawkes_indexed(*args) == pytest.approx(hawkes.hawkes_direct(t, T, mu, alpha, beta), rel=1e-10)


def test_hawkes_multi_value_and_gradient():
    p = inputs.HAWKES_4
    alpha, beta = np.array(p["alpha"]), np.array(p["beta"])
    t = inputs.simulate_hawkes(400, p["mu"], alpha, beta, seed=5)
    T, grad = float(t[-1] + 1.0), np.zeros(5)
    ll = hawkes.hawkes_multi(t, len(t), T, p["mu"], alpha, beta, 4, grad)
    assert ll == pytest.approx(hawkes.hawkes_direct(t, T, p["mu"], alpha, beta), rel=1e-10)
    theta, h = np.concatenate([[p["mu"]], alpha]), 1e-6
    for j in range(5):
        up, down = theta.copy(), theta.copy()
        up[j] += h
        down[j] -= h
        fd = (hawkes.hawkes_direct(t, T, up[0], up[1:], beta) - hawkes.hawkes_direct(t, T, down[0], down[1:], beta)) / (2 * h)
        assert grad[j] == pytest.approx(fd, rel=1e-5, abs=1e-5)


def test_one_scale_reduces_to_the_single_exponential(events):
    t, n, T, mu, alpha, beta = events
    grad = np.zeros(2)
    ll = hawkes.hawkes_multi(t, n, T, mu, np.array([alpha]), np.array([beta]), 1, grad)
    assert ll == pytest.approx(hawkes.hawkes_indexed(*events), rel=1e-12)


@pytest.mark.parametrize("name", [n for n, v in VARIANTS.items() if v.adapted_from])
def test_adapted_variants_compute_the_same_thing(name):
    v = VARIANTS[name]
    base = VARIANTS[v.adapted_from]
    a, b = v.build_args("tiny", 0), base.build_args("tiny", 0)
    for x, y in zip(v.outputs(v.fn(*a), a), base.outputs(base.fn(*b), b), strict=True):
        np.testing.assert_allclose(x, y, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("sweeps", [1, 2, 5])
def test_stencil_loop_equals_slices(sweeps):
    A = np.random.default_rng(0).random((17, 17))
    a1, b1, a2, b2 = A.copy(), A.copy(), A.copy(), A.copy()
    stencil.stencil_loop(a1, b1, 17, sweeps)
    stencil.stencil_slices(a2, b2, 17, sweeps)
    np.testing.assert_allclose(a1, a2, rtol=1e-14)
    np.testing.assert_allclose(b1, b2, rtol=1e-14)
    np.testing.assert_array_equal(b1[0], A[0])      # the boundary never moves


def test_matmul_loop_equals_at():
    A, B = inputs.matmul_pair("tiny", 0)
    C = np.full_like(A, np.nan)                     # the kernel must overwrite, not accumulate
    matmul.matmul_loop(A, B, C, 64)
    np.testing.assert_allclose(C, A @ B, rtol=1e-12)


def test_fir_loop_equals_lfilter_and_convolve():
    h, x = inputs.fir_problem("tiny", 0)
    x = x[:400]
    outs = []
    for f in (fir.fir_bank, fir.fir_scipy, fir.fir_numpy):
        y = np.zeros((8, 400))
        f(h, x, y, 8, 64, 400)
        outs.append(y)
    np.testing.assert_allclose(outs[0], outs[1], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(outs[1], outs[2], rtol=1e-12, atol=1e-12)
    assert np.all(outs[0][:, :63] == 0) and np.all(np.abs(outs[0][:, 63:]).max(axis=1) > 0)


@pytest.mark.parametrize("kernel", sorted({v.kernel for v in VARIANTS.values()}))
def test_references_are_not_trivial(kernel):
    _, outs = reference(kernel, "tiny", 0)
    assert all(np.all(np.isfinite(o)) and np.linalg.norm(o) > 0 for o in outs)
