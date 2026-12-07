# Fourier Analyzer

![CI](https://github.com/codyross16/fourier-analyzer/actions/workflows/ci.yml/badge.svg)

Synthesizes square and triangle waves from their Fourier series and reconstructs
signals from sampled data points using the FFT. Started as a MATLAB project in my
Signals and Systems course, ported to Python and packaged as a containerized API
while learning Docker and CI. Built with AI assistance.

<img width="889" height="691" alt="square_wave" src="https://github.com/user-attachments/assets/874097bd-9d31-4bbb-88e8-9e5d77f118f0" />

## Features
- Square (any duty cycle) and triangle wave synthesis with truncated Fourier series
- Fourier coefficients from user-supplied samples via FFT, with Nyquist checks
- REST API (FastAPI) with interactive docs at `/docs`
- 10 pytest tests run automatically on every push (GitHub Actions)

## Run with Docker
```
docker build -t signal-service .
docker run -p 8000:8000 signal-service
```
Then open http://localhost:8000/docs

## Example request

`POST /analyze` with 8 samples of one period of a rough sine wave:

```json
{"t": [0, 0.5, 1, 1.5, 2, 2.5, 3, 3.5], "y": [0, 2, 3, 2, 0, -2, -3, -2]}
```

The service detects a period of 4 s (f0 = 0.25 Hz) and picks N = 3. It finds |C₁| ≈ 1.46, close to the 1.5 you'd expect from a sine of amplitude 3, and only a small |C₃| ≈ 0.04 from the rough samples.

## Run locally
```
pip install -r requirements.txt
pytest
python main.py         # interactive plots
```
