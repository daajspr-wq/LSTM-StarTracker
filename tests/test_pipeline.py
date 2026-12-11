"""Tests of the guiding pipeline (lstm/ + pipeline/). Run from the repo root:

    python -m pytest tests/ -q

Fast (a few seconds): no night is simulated, images are drawn directly.
"""
import json
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src", "guiding", "pipeline"))

import _paths  # noqa: E402,F401
from features import FeatureState  # noqa: E402
from interfaces import FEATURES, MAX_SHIFT_PX, WINDOW, clamp_correction  # noqa: E402

torch = pytest.importorskip("torch")


def test_clamp_never_exceeds_max_shift():
    for dx, dy in [(100, -100), (30, 2), (-0.1, 0.1), (24.9, -26)]:
        cx, cy = clamp_correction(dx, dy, MAX_SHIFT_PX, 0.15)
        assert abs(cx) <= MAX_SHIFT_PX and abs(cy) <= MAX_SHIFT_PX


def test_live_guider_and_training_replay_build_the_same_inputs():
    """The guider builds its inputs live; training replays a recorded night through the
    same FeatureState. Both must give identical windows, or the network is trained on
    something it never sees at night."""
    from online_guider import OnlineGuider
    rng = np.random.default_rng(0)
    g = OnlineGuider(predict=lambda x: rng.normal(0, 1, 2), latency=1, worm_period_s=480)
    T = 400
    t = np.arange(T) * 1.0 + rng.normal(0, 0.01, T)
    e = np.cumsum(rng.normal(0, 0.3, (T, 2)), axis=0)
    e[rng.random(T) < 0.1] = np.nan                       # some frames without measurement
    for k in range(T):
        ek = None if (k == 0 or np.isnan(e[k]).any()) else e[k]
        g.step_offset(t[k], ek)
    # replay, as dataset.py does: correction applied at frame k = sent at step k - latency
    fs = FeatureState(480, 1)
    for k in range(T):
        u = g.sent[k - 1] if k >= 1 else np.zeros(2)
        ek = None if (k == 0 or np.isnan(e[k]).any()) else e[k]
        fs.push(t[k], ek, u, False)
    for j in (WINDOW - 1, 150, T - 1):
        a, b = g.fs.window(j), fs.window(j)
        assert a is not None and b is not None
        np.testing.assert_allclose(a[0], b[0])
        np.testing.assert_allclose(a[1], b[1])


def test_trained_model_loads_and_predicts():
    from _paths import DEFAULT_CKPT
    from train import load_model
    assert os.path.exists(DEFAULT_CKPT), "lstm/drift_lstm.pt missing (check .gitignore)"
    net = load_model(DEFAULT_CKPT).eval()
    with torch.no_grad():
        y = net(torch.zeros(1, WINDOW, len(FEATURES)))
    assert y.shape == (1, 2) and torch.isfinite(y).all()


def _frame(shift, rng, n=25):
    from image_model import draw_star, generate_noisy_background
    img = generate_noisy_background((480, 640), rng=rng)
    pos = np.random.default_rng(1).uniform([60, 60], [580, 420], (n, 2))
    flux = np.random.default_rng(2).uniform(20000, 80000, n)
    for (x, y), f in zip(pos + shift, flux):
        draw_star(img, x, y, f, 3.5, 0.05, 0.3, rng)
    return img


def test_pipeline_measures_a_known_shift_and_returns_valid_json():
    from guiding_pipeline import GuidingPipeline, STATUS_FIELDS
    rng = np.random.default_rng(3)
    pipe = GuidingPipeline(controller="lstm", worm_period_s=600)
    s0 = pipe.step(_frame((0, 0), rng), t=0.0)
    assert s0["state"] == "reference"
    s1 = pipe.step(_frame((3.0, -2.0), rng), t=1.0)
    assert s1["state"] in ("warming_up", "guiding")
    assert s1["error_px"] == pytest.approx([3.0, -2.0], abs=0.2)
    assert set(STATUS_FIELDS) <= set(s1)
    json.loads(pipe.to_json(s1))                          # valid JSON, no NaN


def test_pipeline_without_stars_does_not_crash():
    from guiding_pipeline import GuidingPipeline
    from image_model import generate_noisy_background
    pipe = GuidingPipeline(controller="p")
    s = pipe.step(generate_noisy_background((240, 320), rng=np.random.default_rng(0)), t=0.0)
    assert s["state"] == "no_measurement" and s["correction_px"] == [0.0, 0.0]


# ---------------------------------------------------------------------- frontend link
def _two_frontend_messages():
    from frontend_adapter import to_frontend
    from guiding_pipeline import GuidingPipeline
    rng = np.random.default_rng(4)
    pipe = GuidingPipeline(controller="lstm", worm_period_s=600)
    out = []
    for k, shift in enumerate([(0, 0), (2.0, -1.0)]):
        img = _frame(shift, rng)
        out.append(to_frontend(pipe.step(img, t=float(k)), k, image=img))
    return out


def test_frontend_message_follows_the_interface_document():
    import base64
    import cv2
    m0, m1 = _two_frontend_messages()
    for key in ("iteration", "timestamp", "image", "stars", "guide_star", "target", "error",
                "prediction", "command", "lstm_loss", "loop_time_ms"):
        assert key in m1
    json.dumps(m1, allow_nan=False)                       # plain JSON, no NaN
    assert m0["error"] is None and m0["iteration"] == 0 and m1["iteration"] == 1
    assert m1["error"]["x"] == pytest.approx(2.0, abs=0.2)
    assert m1["guide_star"]["x"] - m1["target"]["x"] == pytest.approx(m1["error"]["x"])
    assert set(m1["command"]) == {"ra", "dec"}
    gray = cv2.imdecode(np.frombuffer(base64.b64decode(m1["image"]), np.uint8), cv2.IMREAD_UNCHANGED)
    assert gray.dtype == np.uint8 and gray.ndim == 2      # 8-bit, already stretched


def test_frontend_parses_our_messages():
    """Feeds our messages to the History class of star_tracker_frontend.py itself."""
    pytest.importorskip("PySide6")
    pytest.importorskip("pyqtgraph")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    sys.path.insert(0, ROOT)
    import star_tracker_frontend as fe
    h = fe.History()
    for m in _two_frontend_messages():
        h.add(m)
    assert len(h) == 2
    assert h.col("ex")[1] == pytest.approx(2.0, abs=0.2)
    assert np.isfinite(h.col("ca")[1])                    # the mount-correction graph gets data


def test_backend_routes():
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient
    import backend
    c = TestClient(backend.app)
    assert c.get("/api/status").json() == {"camera": False, "mount": False, "guiding": False}
    r = c.post("/api/guiding/start")
    assert r.status_code == 409 and "detail" in r.json()
    assert c.post("/api/connect").json() == {"camera": True, "mount": True}
    assert c.get("/api/guiding/latest").json() is None
    assert c.post("/api/guiding/stop").status_code == 200
