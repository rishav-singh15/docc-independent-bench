/* K5: matrix multiplication as i-k-j loops, and as one call to a BLAS library. */
void matmul_loop(const double *restrict A, const double *restrict B, double *restrict C, long n)
{
#pragma omp parallel for schedule(static)
    for (long i = 0; i < n; ++i) {
        for (long j = 0; j < n; ++j)
            C[i * n + j] = 0.0;
        for (long k = 0; k < n; ++k)
            for (long j = 0; j < n; ++j)
                C[i * n + j] += A[i * n + k] * B[k * n + j];
    }
}

#ifndef NO_CBLAS
#include <cblas.h>
void matmul_blas(const double *A, const double *B, double *C, long n)
{
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, n, n, n, 1.0, A, n, B, n, 0.0, C, n);
}
#endif
