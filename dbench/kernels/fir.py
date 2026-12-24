"""K6: an FIR filter bank, the workhorse of SSVEP/EEG front ends.

    y[f, i] = sum_{k=0}^{L-1} h[f, k] x[i - k]   for i >= L - 1
"""

import numpy as np


def fir_bank(h, x, y, F, L, nx):
    for f in range(F):
        for i in range(L - 1, nx):
            acc = 0.0
            for k in range(L):
                acc = acc + h[f, k] * x[i - k]
            y[f, i] = acc


def fir_scipy(h, x, y, F, L, nx):
    """scipy.signal.lfilter per filter, keeping only samples with a full window behind them."""
    from scipy.signal import lfilter

    for f in range(F):
        y[f, L - 1 :] = lfilter(h[f], 1.0, x)[L - 1 :]


def fir_numpy(h, x, y, F, L, nx):
    """np.convolve on the valid part: an independent check on lfilter."""
    for f in range(F):
        y[f, L - 1 :] = np.convolve(x, h[f], mode="valid")
