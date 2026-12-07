"""Web API for the Fourier series tools.

Run locally:   uvicorn api:app --reload
Then open:     http://localhost:8000/docs   (interactive page to try it)
"""
from typing import Literal, Optional

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from fourier import (square_wave, square_coeffs, triangle_wave, triangle_coeffs,
                     reconstruct, analyze_samples, rms_error)
from fastapi.responses import RedirectResponse
app = FastAPI(title="Fourier Signal Service")
PERIODS = 3


# ---------- What the requests look like ----------
class SynthesizeRequest(BaseModel):
    wave: Literal["square", "triangle"] = "square"
    amplitude: float = 1.0
    f0: float = Field(2000.0, gt=0, description="Fundamental frequency (Hz)")
    duty: float = Field(0.5, gt=0, lt=1, description="Square wave only")
    N: int = Field(25, ge=0, le=500, description="Number of harmonics")
    points: int = Field(600, ge=10, le=20000, description="Samples to return")


class AnalyzeRequest(BaseModel):
    y: list[float] = Field(..., min_length=3, description="One period of evenly spaced samples")
    t: Optional[list[float]] = Field(None, description="Sample times (s); default 0, 1, 2, ...")
    N: Optional[int] = Field(None, ge=0, description="Harmonics; default = max allowed")


def coeff_list(k, Ck):
    return [{"k": int(kk), "real": float(c.real), "imag": float(c.imag), "mag": float(abs(c))}
            for kk, c in zip(k, Ck)]


# ---------- Endpoints ----------
@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse("/docs")

@app.post("/synthesize")
def synthesize(req: SynthesizeRequest):
    T0 = 1 / req.f0
    t = np.linspace(0, PERIODS * T0, req.points, endpoint=False)
    k = np.arange(-req.N, req.N + 1)
    if req.wave == "square":
        x, Ck = square_wave(t, req.amplitude, req.f0, req.duty), square_coeffs(k, req.amplitude, req.duty)
    else:
        x, Ck = triangle_wave(t, req.amplitude, req.f0), triangle_coeffs(k, req.amplitude)
    xhat = reconstruct(Ck, k, req.f0, t)
    return {
        "wave": req.wave, "f0": req.f0, "N": req.N,
        "rms_error": rms_error(x, xhat),
        "t": t.tolist(), "x": x.tolist(), "x_hat": xhat.tolist(),
        "coefficients": coeff_list(k, Ck),
    }


@app.post("/analyze")
def analyze(req: AnalyzeRequest):
    y = np.array(req.y, dtype=float)
    t = np.arange(len(y), dtype=float) if req.t is None else np.array(req.t, dtype=float)
    if len(t) != len(y):
        raise HTTPException(400, "t and y must have the same length")
    dt = np.diff(t)
    if np.any(dt <= 0):
        raise HTTPException(400, "t values must be increasing")
    if not np.allclose(dt, dt[0]):                      # uneven -> resample
        t_even = np.linspace(t[0], t[-1], len(t))
        y = np.interp(t_even, t, y)
        t, dt = t_even, np.diff(t_even)

    M, T0 = len(y), len(y) * dt[0]
    f0 = 1 / T0
    N_max = (M - 1) // 2
    N = N_max if req.N is None else req.N
    if N > N_max:
        raise HTTPException(400, f"N={N} too large for {M} samples (max {N_max}, Nyquist limit)")

    k, Ck = analyze_samples(y, f0, N, t_start=t[0])
    tt = np.linspace(t[0], t[0] + PERIODS * T0, 600, endpoint=False)
    return {
        "T0": T0, "f0": f0, "N": N,
        "coefficients": coeff_list(k, Ck),
        "t": tt.tolist(), "y_hat": reconstruct(Ck, k, f0, tt).tolist(),
    }

# ---------- Plots (PNG images) ----------
import io
import matplotlib
matplotlib.use("Agg")            # no screen inside Docker: draw to memory
import matplotlib.pyplot as plt
from fastapi.responses import Response


def png(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=120, bbox_inches="tight")
    plt.close(fig)
    return Response(buf.getvalue(), media_type="image/png")


@app.post("/synthesize/plot", responses={200: {"content": {"image/png": {}}}},
          response_class=Response)
def synthesize_plot(req: SynthesizeRequest):
    d = synthesize(req)
    t_ms = np.array(d["t"]) * 1e3
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(t_ms, d["x"], label="Ideal")
    ax.plot(t_ms, d["x_hat"], "--", label=f"Fourier series, N={req.N}")
    ax.set(xlabel="Time (ms)", ylabel="Amplitude",
           title=f"{req.wave.title()} wave, f0={req.f0:g} Hz, RMS error={d['rms_error']:.3g}")
    ax.grid(True); ax.legend()
    return png(fig)


@app.post("/analyze/plot", responses={200: {"content": {"image/png": {}}}},
          response_class=Response)
def analyze_plot(req: AnalyzeRequest):
    d = analyze(req)
    t_pts = np.arange(len(req.y), dtype=float) if req.t is None else np.array(req.t)
    T0 = d["T0"]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(d["t"], d["y_hat"], label=f"Reconstruction, N={d['N']}")
    for p in range(PERIODS):     # show the input points repeating each period
        ax.plot(t_pts + p * T0, req.y, "o", color="C1", label="Input points" if p == 0 else None)
    ax.set(xlabel="Time (s)", ylabel="y", title=f"Reconstruction from samples, T0={T0:g} s")
    ax.grid(True); ax.legend()
    return png(fig)