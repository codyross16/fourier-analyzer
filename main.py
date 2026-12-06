"""Interactive Fourier series tool.

Run:  python main.py
Pick a square wave, a triangle wave, or your own (t, y) points, enter the
parameters, and it plots the signal and its truncated Fourier reconstruction.
"""
import numpy as np
import matplotlib.pyplot as plt
from fourier import (square_wave, square_coeffs, triangle_wave, triangle_coeffs,
                     reconstruct, analyze_samples, rms_error)

PERIODS = 3  # how many periods of the signal to plot


def ask_float(prompt, default):
    """Ask for a number; pressing Enter keeps the default."""
    text = input(f"{prompt} [{default}]: ").strip()
    return float(text) if text else float(default)


def ask_list(prompt):
    """Ask for comma- or space-separated numbers, e.g. 0, 1, 2, 3."""
    text = input(f"{prompt}: ").replace(",", " ")
    return np.array([float(v) for v in text.split()])


def run_wave(kind):
    A = ask_float("Amplitude A", 1)
    f0 = ask_float("Frequency f0 (Hz)", 2000)
    duty = ask_float("Duty cycle (0-1)", 0.5) if kind == "square" else None
    N = int(ask_float("Number of harmonics N", 25))

    T0 = 1 / f0
    Fs = max(50 * N * f0, 20 * f0)          # sample fast enough for N harmonics
    t = np.arange(0, PERIODS * T0, 1 / Fs)
    k = np.arange(-N, N + 1)

    if kind == "square":
        x, Ck = square_wave(t, A, f0, duty), square_coeffs(k, A, duty)
    else:
        x, Ck = triangle_wave(t, A, f0), triangle_coeffs(k, A)
    xhat = reconstruct(Ck, k, f0, t)

    print(f"RMS error with N = {N}: {rms_error(x, xhat):.5f}")
    plot(t, x, xhat, k, Ck, f"{kind.title()} wave, A = {A:g}, f0 = {f0:g} Hz, N = {N}")


def run_points():
    print("Enter ONE period of evenly spaced points.")
    t = ask_list("t values (s)")
    y = ask_list("y values")
    if len(t) != len(y) or len(t) < 3:
        print("Need the same number of t and y values (at least 3).")
        return

    dt = np.diff(t)
    if not np.allclose(dt, dt[0]):          # uneven spacing -> resample
        t_even = np.linspace(t[0], t[-1], len(t))
        y = np.interp(t_even, t, y)
        t, dt = t_even, np.diff(t_even)
    M, T0 = len(y), len(y) * dt[0]
    f0 = 1 / T0

    N_max = (M - 1) // 2
    N = int(ask_float(f"Number of harmonics N (max {N_max})", N_max))
    N = min(N, N_max)

    k, Ck = analyze_samples(y, f0, N, t_start=t[0])
    for kk, c in zip(k, Ck):
        print(f"  C[{kk:+d}] = {c.real:+.4f} {c.imag:+.4f}j")

    tt = np.linspace(t[0], t[0] + PERIODS * T0, 2000)
    # repeat the input points in every period so you can see they line up
    t_rep = np.concatenate([t + p * T0 for p in range(PERIODS)])
    y_rep = np.tile(y, PERIODS)
    plot(tt, None, reconstruct(Ck, k, f0, tt), k, Ck,
         f"Signal from {M} points, T0 = {T0:g} s, N = {N}", points=(t_rep, y_rep))


def time_units(span):
    """Pick s, ms, us, or ns so the time axis has readable numbers."""
    for scale, name in [(1, "s"), (1e3, "ms"), (1e6, "us"), (1e9, "ns")]:
        if span * scale >= 1:
            return scale, name
    return 1e9, "ns"


def plot(t, x, xhat, k, Ck, title, points=None):
    scale, unit = time_units(t[-1] - t[0])

    # y-limits from everything drawn, plus a 10% margin
    ys = [xhat] + ([x] if x is not None else []) + ([points[1]] if points is not None else [])
    lo, hi = min(np.min(v) for v in ys), max(np.max(v) for v in ys)
    pad = 0.1 * (hi - lo) if hi > lo else 1.0

    fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 7))
    a1.plot(t * scale, xhat, "b-", lw=2, label="Fourier reconstruction")
    if x is not None:
        a1.plot(t * scale, x, "r", lw=1, label="original")
    if points is not None:
        a1.stem(points[0] * scale, points[1], linefmt="r-", markerfmt="ro",
                basefmt=" ", label="input points")
    a1.set_xlim(t[0] * scale, t[-1] * scale)
    a1.set_ylim(lo - pad, hi + pad)
    a1.set_title(title); a1.set_xlabel(f"t ({unit})"); a1.grid(True); a1.legend(loc="best")
    a2.stem(k, np.abs(Ck))
    a2.set_title(r"Amplitude spectrum $|C_k|$"); a2.set_xlabel("k"); a2.grid(True)
    fig.tight_layout()
    plt.show()


if __name__ == "__main__":
    print("1) Square wave\n2) Triangle wave\n3) My own data points")
    choice = input("Choose 1, 2, or 3: ").strip()
    if choice == "1":
        run_wave("square")
    elif choice == "2":
        run_wave("triangle")
    elif choice == "3":
        run_points()
    else:
        print("Please enter 1, 2, or 3.")
