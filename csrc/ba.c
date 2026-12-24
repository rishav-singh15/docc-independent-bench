/* K3: BAL reprojection residual and analytic Jacobian. See dbench/kernels/bundle_adjust.py for the maths. */
#include <math.h>
#include <stdint.h>

void ba_residual_jacobian(const double *restrict cams, const double *restrict pts,
                          const int64_t *restrict cam_idx, const int64_t *restrict pt_idx,
                          const double *restrict uv, long n_obs, double *restrict res,
                          double *restrict Jc, double *restrict Jx)
{
#pragma omp parallel for schedule(static)
    for (long o = 0; o < n_obs; ++o) {
        const double *c = cams + 9 * cam_idx[o], *X = pts + 3 * pt_idx[o];
        const double w0 = c[0], w1 = c[1], w2 = c[2], f = c[6], k1 = c[7], k2 = c[8];

        double R[9];
        const double theta = sqrt(w0 * w0 + w1 * w1 + w2 * w2);
        if (theta > 1e-12) {
            const double a0 = w0 / theta, a1 = w1 / theta, a2 = w2 / theta;
            const double sn = sin(theta), cs = cos(theta), v = 1.0 - cs;
            R[0] = cs + a0 * a0 * v;      R[1] = a0 * a1 * v - a2 * sn; R[2] = a0 * a2 * v + a1 * sn;
            R[3] = a0 * a1 * v + a2 * sn; R[4] = cs + a1 * a1 * v;      R[5] = a1 * a2 * v - a0 * sn;
            R[6] = a0 * a2 * v - a1 * sn; R[7] = a1 * a2 * v + a0 * sn; R[8] = cs + a2 * a2 * v;
        } else {
            R[0] = 1.0; R[1] = -w2; R[2] = w1;
            R[3] = w2;  R[4] = 1.0; R[5] = -w0;
            R[6] = -w1; R[7] = w0;  R[8] = 1.0;
        }

        const double Y0 = R[0] * X[0] + R[1] * X[1] + R[2] * X[2];
        const double Y1 = R[3] * X[0] + R[4] * X[1] + R[5] * X[2];
        const double Y2 = R[6] * X[0] + R[7] * X[1] + R[8] * X[2];
        const double P0 = Y0 + c[3], P1 = Y1 + c[4], P2 = Y2 + c[5];

        const double iz = 1.0 / P2, px = -P0 * iz, py = -P1 * iz;
        const double r2 = px * px + py * py, d = 1.0 + k1 * r2 + k2 * r2 * r2;
        res[2 * o] = f * d * px - uv[2 * o];
        res[2 * o + 1] = f * d * py - uv[2 * o + 1];

        const double e = 2.0 * f * (k1 + 2.0 * k2 * r2);
        const double M00 = f * d + e * px * px, M01 = e * px * py, M11 = f * d + e * py * py;
        const double g0 = P0 * iz * iz, g1 = P1 * iz * iz;
        const double J[2][3] = {{-M00 * iz, -M01 * iz, M00 * g0 + M01 * g1},
                                {-M01 * iz, -M11 * iz, M01 * g0 + M11 * g1}};
        const double p[2] = {px, py};

        for (int r = 0; r < 2; ++r) {
            double *jc = Jc + 18 * o + 9 * r, *jx = Jx + 6 * o + 3 * r;
            jc[0] = J[r][2] * Y1 - J[r][1] * Y2;
            jc[1] = J[r][0] * Y2 - J[r][2] * Y0;
            jc[2] = J[r][1] * Y0 - J[r][0] * Y1;
            jc[3] = J[r][0];
            jc[4] = J[r][1];
            jc[5] = J[r][2];
            jc[6] = d * p[r];
            jc[7] = f * r2 * p[r];
            jc[8] = f * r2 * r2 * p[r];
            for (int k = 0; k < 3; ++k)
                jx[k] = J[r][0] * R[k] + J[r][1] * R[3 + k] + J[r][2] * R[6 + k];
        }
    }
}
