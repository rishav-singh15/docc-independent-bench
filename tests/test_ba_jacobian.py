import numpy as np
import pytest

from dbench import inputs
from dbench.kernels import bundle_adjust as ba


def evaluate(b, rows=slice(None)):
    n = len(b["cam_idx"][rows])
    out = np.zeros((n, 2)), np.zeros((n, 2, 9)), np.zeros((n, 2, 3))
    ba.ba_residual_jacobian(b["cams"], b["pts"], b["cam_idx"][rows], b["pt_idx"][rows], b["uv"][rows], n, *out)
    return out


@pytest.fixture(scope="module")
def problem():
    return inputs.synthetic_bal(2_000, seed=0)


def test_analytic_jacobian_matches_finite_differences(problem):
    rows = np.random.default_rng(0).choice(2_000, size=50, replace=False)
    _, Jc, Jx = evaluate(problem, rows)
    Fc, Fx = ba.finite_difference_jacobian(problem["cams"], problem["pts"], problem["cam_idx"][rows], problem["pt_idx"][rows])
    # Differences of ~50-pixel values with a 1e-6 step carry ~1e-8 of round-off, hence the absolute floor
    np.testing.assert_allclose(Jc, Fc, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(Jx, Fx, rtol=1e-5, atol=1e-6)


def test_scalar_code_matches_matrix_code(problem):
    n = len(problem["cam_idx"])
    ref = np.zeros((n, 2)), np.zeros((n, 2, 9)), np.zeros((n, 2, 3))
    ba.ba_vectorised(problem["cams"], problem["pts"], problem["cam_idx"], problem["pt_idx"], problem["uv"], n, *ref)
    for x, y in zip(evaluate(problem), ref, strict=True):
        np.testing.assert_allclose(x, y, rtol=1e-9, atol=1e-11)


def test_small_angle_branch_joins_the_general_one(problem):
    """theta = 1e-14 takes the first-order branch; theta = 1e-6 takes the general one."""
    def at(theta):
        b = {k: v.copy() for k, v in problem.items()}
        direction = np.array([0.6, -0.64, 0.48])
        b["cams"][:, :3] = theta * direction
        b["cams"][:, 3:6] = [0.0, 0.0, -10.0]
        return evaluate(b, slice(0, 20))

    R_small = ba.rodrigues(1e-14 * np.array([[0.6, -0.64, 0.48]]))
    np.testing.assert_allclose(R_small[0], np.eye(3), atol=1e-13)
    # The outputs move by O(theta) between the two angles: remove that known drift, then compare
    lo, hi = at(1e-14), at(1e-6)
    for a, b, c in zip(lo, hi, at(2e-6), strict=True):
        np.testing.assert_allclose(a, 2 * b - c, atol=1e-8)
    # and exactly at the switch-over the two formulas agree
    for theta in (0.99e-12, 1.01e-12):
        for a, b in zip(at(theta), lo, strict=True):
            np.testing.assert_allclose(a, b, atol=1e-9)


def test_residual_is_noise_sized(problem):
    res, _, _ = evaluate(problem)
    assert res.std() == pytest.approx(0.5, rel=0.1)     # the simulated pixel noise
