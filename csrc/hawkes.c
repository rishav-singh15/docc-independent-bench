/* K1: Hawkes log-likelihood, the same three formulations as dbench/kernels/hawkes.py. */
#include <math.h>

double hawkes_indexed(const double *restrict t, long n, double T, double mu, double alpha, double beta)
{
    double R = 0.0, ll = log(mu), comp = 1.0 - exp(-beta * (T - t[0]));
    for (long i = 1; i < n; ++i) {
        R = exp(-beta * (t[i] - t[i - 1])) * (1.0 + R);
        ll += log(mu + alpha * beta * R);
        comp += 1.0 - exp(-beta * (T - t[i]));
    }
    return ll - mu * T - alpha * comp;
}

double hawkes_carried(const double *restrict t, long n, double T, double mu, double alpha, double beta)
{
    double A = 0.0, ll = 0.0, prev = 0.0, comp = 0.0;
    for (long i = 0; i < n; ++i) {
        if (i > 0)
            A = exp(-beta * (t[i] - prev)) * (1.0 + A);
        ll += log(mu + alpha * beta * A);
        comp += 1.0 - exp(-beta * (T - t[i]));
        prev = t[i];
    }
    return ll - mu * T - alpha * comp;
}

double hawkes_twopass(const double *restrict t, long n, double T, double mu, double alpha, double beta,
                      double *restrict R)
{
    R[0] = 0.0;
    for (long i = 1; i < n; ++i)
        R[i] = exp(-beta * (t[i] - t[i - 1])) * (1.0 + R[i - 1]);
    double ll = 0.0, comp = 0.0;
    for (long i = 0; i < n; ++i) {
        ll += log(mu + alpha * beta * R[i]);
        comp += 1.0 - exp(-beta * (T - t[i]));
    }
    return ll - mu * T - alpha * comp;
}
