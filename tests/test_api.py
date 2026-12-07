"""Tests for the web API (uses FastAPI's test client, no server needed)."""
from fastapi.testclient import TestClient
from api import app

client = TestClient(app)


def test_health():
    assert client.get("/health").json() == {"status": "ok"}


def test_synthesize_square():
    r = client.post("/synthesize", json={"wave": "square", "N": 5})
    assert r.status_code == 200
    body = r.json()
    assert len(body["coefficients"]) == 11          # k = -5..5
    assert body["rms_error"] > 0


def test_analyze_user_points():
    r = client.post("/analyze", json={"t": [0, 1, 2, 3, 4, 5], "y": [3, 1, 4, 1, 5, 9]})
    assert r.status_code == 200
    c0 = [c for c in r.json()["coefficients"] if c["k"] == 0][0]
    assert abs(c0["real"] - 23 / 6) < 1e-9          # average of y


def test_analyze_rejects_too_many_harmonics():
    r = client.post("/analyze", json={"y": [3, 1, 4, 1, 5, 9], "N": 3})
    assert r.status_code == 400
def test_synthesize_plot_returns_png():
    r = client.post("/synthesize/plot", json={"wave": "triangle", "N": 5})
    assert r.status_code == 200
    assert r.headers["content-type"] == "image/png"
    assert r.content[:8] == b"\x89PNG\r\n\x1a\n"      # PNG file signature


def test_analyze_plot_returns_png():
    r = client.post("/analyze/plot", json={"y": [0, 2, 3, 2, 0, -2, -3, -2]})
    assert r.status_code == 200
    assert r.content[:8] == b"\x89PNG\r\n\x1a\n"


def test_analyze_plot_bad_input_is_400():
    r = client.post("/analyze/plot", json={"t": [0, 1, 1], "y": [1, 2, 3]})
    assert r.status_code == 400