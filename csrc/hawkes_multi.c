/* K2: K-scale Hawkes log-likelihood and its gradient in (mu, alpha_1..alpha_K). */
#include <math.h>

double hawkes_multi(const double *restrict t, long n, double T, double mu, const double *restrict alpha,
                    const double *restrict beta, long K, double *restrict grad)
{
    double R[K];
    for (long k = 0; k < K; ++k)
        R[k] = 0.0;
    for (long k = 0; k <= K; ++k)
        grad[k] = 0.0;
    double ll = 0.0, comp = 0.0;
    for (long i = 0; i < n; ++i) {
        if (i > 0) {
            const double dt = t[i] - t[i - 1];
            for (long k = 0; k < K; ++k)
                R[k] = exp(-beta[k] * dt) * (1.0 + R[k]);
        }
        double lam = mu;
        for (long k = 0; k < K; ++k)
            lam += alpha[k] * beta[k] * R[k];
        const double inv = 1.0 / lam;
        ll += log(lam);
        grad[0] += inv;
        for (long k = 0; k < K; ++k) {
            const double tail = 1.0 - exp(-beta[k] * (T - t[i]));
            comp += alpha[k] * tail;
            grad[k + 1] += beta[k] * R[k] * inv - tail;
        }
    }
    grad[0] -= T;
    return ll - mu * T - comp;
}
