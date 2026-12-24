/* K4: 2-D Jacobi 5-point stencil, T sweeps, buffers alternating by parity. */
static void sweep(const double *restrict in, double *restrict out, long n)
{
#pragma omp parallel for schedule(static)
    for (long i = 1; i < n - 1; ++i)
        for (long j = 1; j < n - 1; ++j)
            out[i * n + j] = 0.25 * (in[(i - 1) * n + j] + in[(i + 1) * n + j] + in[i * n + j - 1] + in[i * n + j + 1]);
}

void stencil_loop(double *A, double *B, long n, long T)
{
    for (long s = 0; s < T; ++s) {
        if (s % 2 == 0)
            sweep(A, B, n);
        else
            sweep(B, A, n);
    }
}
