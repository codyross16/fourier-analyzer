"""Tests for fourier.py.  Run from the project folder with:  pytest"""
import numpy as np
import pytest
from fourier import (square_wave, square_coeffs, triangle_wave, triangle_coeffs,
                     reconstruct, analyze_samples, rms_error)

A, F0 = 1.0, 2000.0
T0 = 1 / F0


def test_square_dc_is_half_amplitude():
    # 50% duty cycle -> average value (C0) is A/2
    assert square_coeffs([0], A)[0] == pytest.approx(A / 2)


def test_square_even_harmonics_are_zero():
    k = np.array([2, 4, 6, -2, -4])
    assert np.allclose(square_coeffs(k, A), 0)


def test_triangle_known_coefficient():
    # C1 = 4A / pi^2, C2 = 0
    Ck = triangle_coeffs([1, 2], A)
    assert Ck[0].real == pytest.approx(4 * A / np.pi**2)
    assert Ck[1] == 0


def test_error_shrinks_as_N_grows():
    t = np.linspace(0, 3 * T0, 5000)
    x = triangle_wave(t, A, F0)
    errors = []
    for N in [1, 5, 25]:
        k = np.arange(-N, N + 1)
        errors.append(rms_error(x, reconstruct(triangle_coeffs(k, A), k, F0, t)))
    assert errors[0] > errors[1] > errors[2]


def test_round_trip_samples_to_coefficients():
    # sample one period of a triangle wave, FFT it, compare with the formula
    M, N = 256, 10
    ts = np.arange(M) * T0 / M
    k, Ck_est = analyze_samples(triangle_wave(ts, A, F0), F0, N)
    assert np.allclose(Ck_est, triangle_coeffs(k, A), atol=1e-3)


def test_too_many_harmonics_raises():
    # 6 samples can only support N < 3 (Nyquist)
    with pytest.raises(ValueError):
        analyze_samples([3, 1, 4, 1, 5, 9], 1 / 6, N=3)
