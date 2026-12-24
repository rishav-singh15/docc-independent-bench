/* K6: FIR filter bank, valid part only. */
void fir_bank(const double *restrict h, const double *restrict x, double *restrict y, long F, long L, long nx)
{
#pragma omp parallel for schedule(static)
    for (long f = 0; f < F; ++f)
        for (long i = L - 1; i < nx; ++i) {
            double acc = 0.0;
            for (long k = 0; k < L; ++k)
                acc += h[f * L + k] * x[i - k];
            y[f * nx + i] = acc;
        }
}
