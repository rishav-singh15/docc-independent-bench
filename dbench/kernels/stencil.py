"""K4: a 2-D Jacobi 5-point stencil, T sweeps, fixed boundary.

    B[i, j] = 0.25 (A[i-1, j] + A[i+1, j] + A[i, j-1] + A[i, j+1]),   then swap A and B

The swap is written as a test on the sweep's parity, so both arrays are modified in place.
"""


def stencil_loop(A, B, N, T):
    """K4a: explicit loops."""
    for s in range(T):
        if s % 2 == 0:
            for i in range(1, N - 1):
                for j in range(1, N - 1):
                    B[i, j] = 0.25 * (A[i - 1, j] + A[i + 1, j] + A[i, j - 1] + A[i, j + 1])
        else:
            for i in range(1, N - 1):
                for j in range(1, N - 1):
                    A[i, j] = 0.25 * (B[i - 1, j] + B[i + 1, j] + B[i, j - 1] + B[i, j + 1])


def stencil_slices(A, B, N, T):
    """K4b: the same sweep as whole-array slice expressions. Run as is, this is also the NumPy version."""
    for s in range(T):
        if s % 2 == 0:
            B[1:-1, 1:-1] = 0.25 * (A[:-2, 1:-1] + A[2:, 1:-1] + A[1:-1, :-2] + A[1:-1, 2:])
        else:
            A[1:-1, 1:-1] = 0.25 * (B[:-2, 1:-1] + B[2:, 1:-1] + B[1:-1, :-2] + B[1:-1, 2:])
