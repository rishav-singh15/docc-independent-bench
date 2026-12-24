"""K3: bundle-adjustment reprojection residual and analytic Jacobian (BAL camera model).

Camera c = (omega in R^3 angle-axis, t in R^3, f, k1, k2), point X, observation u_obs:

    P = R(omega) X + t,   p = -(P_x, P_y) / P_z,   r2 = p.p,   d = 1 + k1 r2 + k2 r2^2,   u = f d p

The rotation columns are taken with respect to a left perturbation R <- exp([delta]x) R, which is what
an on-manifold optimiser updates. Column order in Jc: delta (3), t (3), f, k1, k2.
"""

import numpy as np


def ba_residual_jacobian(cams, pts, cam_idx, pt_idx, uv, n_obs, res, Jc, Jx):
    for o in range(n_obs):
        c = cam_idx[o]
        q = pt_idx[o]
        w0 = cams[c, 0]
        w1 = cams[c, 1]
        w2 = cams[c, 2]
        f = cams[c, 6]
        k1 = cams[c, 7]
        k2 = cams[c, 8]
        X0 = pts[q, 0]
        X1 = pts[q, 1]
        X2 = pts[q, 2]

        # Rodrigues: rotation matrix from the angle-axis vector
        theta = np.sqrt(w0 * w0 + w1 * w1 + w2 * w2)
        if theta > 1e-12:
            a0 = w0 / theta
            a1 = w1 / theta
            a2 = w2 / theta
            sn = np.sin(theta)
            cs = np.cos(theta)
            v = 1.0 - cs
            R00 = cs + a0 * a0 * v
            R01 = a0 * a1 * v - a2 * sn
            R02 = a0 * a2 * v + a1 * sn
            R10 = a0 * a1 * v + a2 * sn
            R11 = cs + a1 * a1 * v
            R12 = a1 * a2 * v - a0 * sn
            R20 = a0 * a2 * v - a1 * sn
            R21 = a1 * a2 * v + a0 * sn
            R22 = cs + a2 * a2 * v
        else:
            R00 = 1.0
            R01 = -w2
            R02 = w1
            R10 = w2
            R11 = 1.0
            R12 = -w0
            R20 = -w1
            R21 = w0
            R22 = 1.0

        # Rotated point Y = R X, camera-frame point P = Y + t
        Y0 = R00 * X0 + R01 * X1 + R02 * X2
        Y1 = R10 * X0 + R11 * X1 + R12 * X2
        Y2 = R20 * X0 + R21 * X1 + R22 * X2
        P0 = Y0 + cams[c, 3]
        P1 = Y1 + cams[c, 4]
        P2 = Y2 + cams[c, 5]

        # Projection with radial distortion
        iz = 1.0 / P2
        px = -P0 * iz
        py = -P1 * iz
        r2 = px * px + py * py
        d = 1.0 + k1 * r2 + k2 * r2 * r2
        res[o, 0] = f * d * px - uv[o, 0]
        res[o, 1] = f * d * py - uv[o, 1]

        # du/dp = f (d I + 2 (k1 + 2 k2 r2) p p^T)
        e = 2.0 * f * (k1 + 2.0 * k2 * r2)
        M00 = f * d + e * px * px
        M01 = e * px * py
        M11 = f * d + e * py * py

        # J_P = du/dp dp/dP
        g0 = P0 * iz * iz
        g1 = P1 * iz * iz
        A0 = -M00 * iz
        A1 = -M01 * iz
        A2 = M00 * g0 + M01 * g1
        B0 = -M01 * iz
        B1 = -M11 * iz
        B2 = M01 * g0 + M11 * g1

        # Camera block: d/d delta = J_P (-[Y]x), d/dt = J_P, then f, k1, k2
        Jc[o, 0, 0] = A2 * Y1 - A1 * Y2
        Jc[o, 0, 1] = A0 * Y2 - A2 * Y0
        Jc[o, 0, 2] = A1 * Y0 - A0 * Y1
        Jc[o, 0, 3] = A0
        Jc[o, 0, 4] = A1
        Jc[o, 0, 5] = A2
        Jc[o, 0, 6] = d * px
        Jc[o, 0, 7] = f * r2 * px
        Jc[o, 0, 8] = f * r2 * r2 * px
        Jc[o, 1, 0] = B2 * Y1 - B1 * Y2
        Jc[o, 1, 1] = B0 * Y2 - B2 * Y0
        Jc[o, 1, 2] = B1 * Y0 - B0 * Y1
        Jc[o, 1, 3] = B0
        Jc[o, 1, 4] = B1
        Jc[o, 1, 5] = B2
        Jc[o, 1, 6] = d * py
        Jc[o, 1, 7] = f * r2 * py
        Jc[o, 1, 8] = f * r2 * r2 * py

        # Point block: J_P R
        Jx[o, 0, 0] = A0 * R00 + A1 * R10 + A2 * R20
        Jx[o, 0, 1] = A0 * R01 + A1 * R11 + A2 * R21
        Jx[o, 0, 2] = A0 * R02 + A1 * R12 + A2 * R22
        Jx[o, 1, 0] = B0 * R00 + B1 * R10 + B2 * R20
        Jx[o, 1, 1] = B0 * R01 + B1 * R11 + B2 * R21
        Jx[o, 1, 2] = B0 * R02 + B1 * R12 + B2 * R22


# ---------------------------------------------------------------------------
# Vectorised reference (derived with matrices rather than unrolled scalars)
# ---------------------------------------------------------------------------
def skew(v):
    """[v]x for a batch of vectors, shape (..., 3, 3)."""
    out = np.zeros(v.shape[:-1] + (3, 3))
    out[..., 0, 1], out[..., 0, 2] = -v[..., 2], v[..., 1]
    out[..., 1, 0], out[..., 1, 2] = v[..., 2], -v[..., 0]
    out[..., 2, 0], out[..., 2, 1] = -v[..., 1], v[..., 0]
    return out


def rodrigues(w):
    """R = I + sin(theta) [k]x + (1 - cos(theta)) [k]x^2, and I + [w]x for a vanishing angle."""
    theta = np.linalg.norm(w, axis=-1)
    small = theta <= 1e-12
    K = skew(w / np.where(small, 1.0, theta)[..., None])
    general = np.eye(3) + np.sin(theta)[..., None, None] * K + (1 - np.cos(theta))[..., None, None] * (K @ K)
    return np.where(small[..., None, None], np.eye(3) + skew(w), general)


def _project(R, t, f, k1, k2, X):
    P = np.einsum("...ij,...j->...i", R, X) + t
    p = -P[..., :2] / P[..., 2:3]
    r2 = np.sum(p * p, axis=-1)
    return P, p, r2, 1.0 + k1 * r2 + k2 * r2 * r2


def project_vectorised(cams, X):
    """Pixel coordinates for matching rows of cameras (n, 9) and points (n, 3)."""
    _, p, _, d = _project(rodrigues(cams[..., :3]), cams[..., 3:6], cams[..., 6], cams[..., 7], cams[..., 8], X)
    return (cams[..., 6] * d)[..., None] * p


def ba_vectorised(cams, pts, cam_idx, pt_idx, uv, n_obs, res, Jc, Jx):
    """The same outputs as ba_residual_jacobian, from batched matrix products."""
    C, X = cams[cam_idx], pts[pt_idx]
    f, k1, k2 = C[:, 6], C[:, 7], C[:, 8]
    R = rodrigues(C[:, :3])
    P, p, r2, d = _project(R, C[:, 3:6], f, k1, k2, X)
    res[:] = (f * d)[:, None] * p - uv

    iz = 1.0 / P[:, 2]
    dp_dP = np.zeros((len(C), 2, 3))
    dp_dP[:, 0, 0] = dp_dP[:, 1, 1] = -iz
    dp_dP[:, :, 2] = P[:, :2] * (iz * iz)[:, None]
    du_dp = (f * d)[:, None, None] * np.eye(2) + (2 * f * (k1 + 2 * k2 * r2))[:, None, None] * (
        p[:, :, None] * p[:, None, :]
    )
    J_P = du_dp @ dp_dP
    Jc[:, :, 0:3] = -J_P @ skew(P - C[:, 3:6])
    Jc[:, :, 3:6] = J_P
    Jc[:, :, 6] = d[:, None] * p
    Jc[:, :, 7] = (f * r2)[:, None] * p
    Jc[:, :, 8] = (f * r2 * r2)[:, None] * p
    Jx[:] = J_P @ R


def finite_difference_jacobian(cams, pts, cam_idx, pt_idx, step=1e-6):
    """Central differences of the projection. The rotation is perturbed on the left: exp([delta]x) R."""
    C, X = cams[cam_idx], pts[pt_idx]
    n = len(C)
    R = rodrigues(C[:, :3])

    def pixels(R, C, X):
        _, p, _, d = _project(R, C[:, 3:6], C[:, 6], C[:, 7], C[:, 8], X)
        return (C[:, 6] * d)[:, None] * p

    Jc, Jx = np.empty((n, 2, 9)), np.empty((n, 2, 3))
    for j in range(3):
        delta = np.zeros((n, 3))
        delta[:, j] = step
        Jc[:, :, j] = (pixels(rodrigues(delta) @ R, C, X) - pixels(rodrigues(-delta) @ R, C, X)) / (2 * step)
        hi, lo = X.copy(), X.copy()
        hi[:, j] += step
        lo[:, j] -= step
        Jx[:, :, j] = (pixels(R, C, hi) - pixels(R, C, lo)) / (2 * step)
    for j in range(3, 9):
        # The projection is linear in f, k1 and k2, so a large step is exact there and beats round-off
        h = step if j < 6 else 1e-2
        hi, lo = C.copy(), C.copy()
        hi[:, j] += h
        lo[:, j] -= h
        Jc[:, :, j] = (pixels(R, hi, X) - pixels(R, lo, X)) / (2 * h)
    return Jc, Jx
