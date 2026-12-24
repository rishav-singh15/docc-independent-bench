"""K5: dense matrix multiplication, as loops and as the @ operator."""

import numpy as np


def matmul_loop(A, B, C, N):
    """K5a: the cache-friendly i-k-j order."""
    for i in range(N):
        for j in range(N):
            C[i, j] = 0.0
        for k in range(N):
            for j in range(N):
                C[i, j] = C[i, j] + A[i, k] * B[k, j]


def matmul_at(A, B):
    """K5b: this mostly asks whether the compiler hands the product to a BLAS library."""
    return A @ B


def matmul_numpy(A, B, C, N):
    np.matmul(A, B, out=C)
