"""Fourier series tools: synthesize square/triangle waves and analyze sampled data."""
import numpy as np
def wrap(t, T0):
    """Wrap time into one period centered on zero: [-T0/2, T0/2)."""
    return np.mod(t + T0 / 2, T0) - T0 / 2
# ---------- Square wave ----------
def square_wave(t, A, f0, duty=0.5):
    """A for |t| < T/2 in each period (T = duty*T0), 0 elsewhere."""
    T0 = 1 / f0
    return A * (np.abs(wrap(t, T0)) < duty * T0 / 2)
def square_coeffs(k, A, duty=0.5):
    """Ck = A*sin(pi*k*d)/(pi*k), C0 = A*d."""
    k = np.asarray(k, dtype=float)
    Ck = np.full(k.shape, A * duty, dtype=complex)
    nz = k != 0
    Ck[nz] = A * np.sin(np.pi * k[nz] * duty) / (np.pi * k[nz])
    Ck[np.abs(Ck) < 1e-12] = 0
    return Ck
# ---------- Triangle wave ----------
def triangle_wave(t, A, f0):
    """Peaks at +A at t = 0, -A at t = +/-T0/2."""
    T0 = 1 / f0
    return A * (1 - 4 * np.abs(wrap(t, T0)) / T0)
def triangle_coeffs(k, A):
    """Ck = 4A/(pi^2 k^2) for odd k, 0 for even k (including k = 0)."""
    k = np.asarray(k)
    Ck = np.zeros(k.shape, dtype=complex)
    odd = (k % 2) != 0
    Ck[odd] = 4 * A / (np.pi ** 2 * k[odd].astype(float) ** 2)
    return Ck
# ---------- Reconstruction ----------
def reconstruct(Ck, k, f0, t):
    """x_hat(t) = sum_k Ck * exp(j k w0 t)  (real part, since x is real)."""
    w0 = 2 * np.pi * f0
    return np.real(Ck @ np.exp(1j * np.outer(k, w0 * t)))
# ---------- Discrete data -> coefficients ----------
def analyze_samples(x, f0, N, t_start=0.0):
    """Estimate C_k for k = -N..N from M samples covering exactly ONE period.
    C_k ~= FFT(x)[k] / M * exp(-j k w0 t_start).  Needs N < M/2 (Nyquist).
    """
    x = np.asarray(x, dtype=float)
    M = len(x)
    if N >= M / 2:
        raise ValueError(f"N={N} too large for {M} samples; need N < {M/2}")
    X = np.fft.fft(x) / M
    k = np.arange(-N, N + 1)
    w0 = 2 * np.pi * f0
    Ck = X[k % M] * np.exp(-1j * k * w0 * t_start)   # negative k -> index M+k
    return k, Ck
def rms_error(x, xhat):
    return float(np.sqrt(np.mean((np.asarray(x) - np.asarray(xhat)) ** 2)))