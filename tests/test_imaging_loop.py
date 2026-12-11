"""tests/test_imaging_loop.py - la boucle du backend matériel et ses routes.

Vérifie le parcours tel que le frontend le déclenche :
    connect -> start(exposure_s) -> messages (image, étoiles, erreur, prediction, command)
            -> stop, plus le feu tricolore et le cas d'erreur.

La caméra est simulée, mais les poses passent par un vrai FITS et par frame_io. Le pipeline
est soit le vrai `GuidingPipeline` (contrôleur `none`, donc sans torch), soit un pipeline
factice dont le statut est connu — ce qui permet de tester la traduction en message sans
attendre 60 trames de montée en régime du LSTM.

Lancer :  python -m pytest tests/test_imaging_loop.py -q
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src" / "guiding" / "backend"))
sys.path.insert(0, str(REPO / "src" / "guiding" / "preprocessing"))

import _bootstrap                      # noqa: E402,F401
import health as health_module         # noqa: E402
import imaging_loop                    # noqa: E402


def small_camera(tmp_path, n_stars=12):
    return imaging_loop.SimulatedCamera(shape=(180, 240), n_stars=n_stars,
                                        spool=str(tmp_path / "spool"))


def wait_until(predicate, timeout_s=25.0):
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if predicate():
            return True
        time.sleep(0.02)
    return False


# =========================================================================================
# Feu tricolore (fonction pure, pas de caméra)
# =========================================================================================
def test_health_maps_pipeline_states():
    def status(state, n_matched=10, detection_ms=100.0):
        return {"state": state, "n_matched": n_matched, "message": "",
                "timing_ms": {"detection": detection_ms}}

    assert health_module.from_status(status("guiding"))["level"] == "green"
    assert health_module.from_status(status("reference"))["level"] == "orange"
    assert health_module.from_status(status("warming_up"))["level"] == "orange"
    assert health_module.from_status(status("no_measurement"))["level"] == "orange"
    assert health_module.from_status(status("lost"))["level"] == "red"
    assert health_module.from_status(status("guiding", n_matched=2))["level"] == "orange"
    slow = health_module.from_status(status("guiding", detection_ms=800.0))
    assert slow["level"] == "orange" and any("budget" in r for r in slow["reasons"])
    assert health_module.from_status(status("guiding"), lost_frames=6)["level"] == "red"


# =========================================================================================
# Traduction statut -> message (pipeline factice)
# =========================================================================================
class StubPipeline:
    """Statut connu d'avance : permet de vérifier prediction, command et lstm_loss."""
    controller_kind = "stub"

    def __init__(self):
        self.k = 0

    def reset(self):
        self.k = 0

    def step(self, image, t=None):
        self.k += 1
        return {"frame": self.k, "t": float(self.k), "state": "guiding", "message": "",
                "error_px": [3.0, -2.0], "error_arcsec": [3.3, -2.2],
                "correction_px": [1.5, -0.5], "forecast_error_px": [4.0, -2.5],
                "lstm_loss": 0.0123, "n_stars": 12, "n_matched": 11,
                "target": {"x": 100.0, "y": 80.0},
                "reference_star": {"x": 103.0, "y": 78.0, "fwhm": 3.0},
                "stars": [{"x": 60.0, "y": 40.0, "fwhm": 3.0, "fwhm_a": 3.1, "fwhm_b": 2.9,
                           "theta": 10.0, "amp": 1500.0, "flux": 9000.0}],
                "timing_ms": {"calibration": 0.0, "detection": 42.0, "matching": 1.0,
                              "controller": 0.5, "total": 44.0}}


def test_message_carries_the_whole_contract(tmp_path):
    camera = small_camera(tmp_path)
    loop = imaging_loop.ImagingLoop(camera, pipeline=StubPipeline(), plate_scale=1.1)
    loop.connect_camera()
    loop.start(0.05)
    try:
        assert wait_until(lambda: loop.latest is not None)
    finally:
        loop.stop()

    message = loop.latest
    for field in ("iteration", "timestamp", "image", "stars", "guide_star", "target",
                  "error", "prediction", "command", "lstm_loss", "loop_time_ms"):
        assert field in message, field

    # forecast_error_px (px, relatif à la cible) -> prediction absolue
    assert message["prediction"]["x"] == pytest.approx(104.0)
    assert message["prediction"]["y"] == pytest.approx(77.5)
    # correction_px (px capteur) -> command en arcsec
    assert message["command"]["ra"] == pytest.approx(1.5 * 1.1)
    assert message["command"]["dec"] == pytest.approx(-0.5 * 1.1)
    assert message["command_axes"].startswith("sensor x/y")
    assert message["lstm_loss"] == pytest.approx(0.0123)
    assert message["health"]["level"] == "green"
    assert message["exposure_s"] == 0.05
    assert message["state"] == "guiding"
    # L'image est un fichier 8 bits, et les étoiles n'ont que x/y.
    assert message["image"] and message["stars"] == [{"x": 60.0, "y": 40.0}]
    json.dumps(message, allow_nan=False)


def test_real_pipeline_measures_a_shift(tmp_path):
    """Le vrai GuidingPipeline sur des poses FITS : la mesure suit la dérive du champ."""
    camera = small_camera(tmp_path)
    loop = imaging_loop.ImagingLoop(camera, controller="none")      # mesure seule, sans torch
    loop.connect_camera()
    loop.start(0.05)
    try:
        assert wait_until(lambda: loop.latest is not None)
        assert wait_until(lambda: loop.latest.get("error") is not None, timeout_s=25)
        first = dict(loop.latest["error"])
        assert wait_until(lambda: loop.frames >= 4)
        latest = loop.latest
    finally:
        loop.stop()

    # La caméra simulée dérive de (0.55, -0.28) px par pose : l'erreur doit croître.
    assert latest["error"]["x"] >= first["x"] - 0.5
    assert latest["n_matched"] >= 5                    # repris du statut (hors contrat)
    assert latest["health"]["level"] in ("green", "orange")


# =========================================================================================
# Commandes : connect, start, stop, erreurs
# =========================================================================================
def test_start_before_connect_is_refused(tmp_path):
    loop = imaging_loop.ImagingLoop(small_camera(tmp_path), controller="none")
    with pytest.raises(imaging_loop.CameraUnavailable):
        loop.start(0.05)


def test_bad_exposure_is_refused(tmp_path):
    loop = imaging_loop.ImagingLoop(small_camera(tmp_path), controller="none")
    loop.connect_camera()
    for bad in (0, -1, 10 ** 6, "abc", None):
        with pytest.raises(imaging_loop.BadExposure):
            loop.start(bad)


def test_second_start_does_not_launch_a_second_loop(tmp_path):
    loop = imaging_loop.ImagingLoop(small_camera(tmp_path), controller="none")
    loop.connect_camera()
    first = loop.start(0.05)
    try:
        second = loop.start(0.5)
        assert second["already_running"] is True
        assert second["exposure_s"] == first["exposure_s"] == 0.05
    finally:
        loop.stop()


def test_stop_is_idempotent(tmp_path):
    loop = imaging_loop.ImagingLoop(small_camera(tmp_path), controller="none")
    loop.connect_camera()
    loop.start(0.05)
    assert wait_until(lambda: loop.frames >= 1)
    loop.stop()
    assert loop.running is False
    loop.stop()                                        # sans effet
    loop.start(0.05)                                   # redémarrage
    try:
        assert wait_until(lambda: loop.frames >= 3)
    finally:
        loop.stop()


def test_pose_failure_stops_the_loop_with_a_fault(tmp_path):
    class BrokenCamera(imaging_loop.SimulatedCamera):
        def __init__(self):
            super().__init__(shape=(64, 64), n_stars=3, spool=str(tmp_path / "spool2"))

        def expose(self, exposure_s):
            raise imaging_loop.CameraUnavailable("caméra débranchée")

    loop = imaging_loop.ImagingLoop(BrokenCamera(), controller="none")
    loop.connect_camera()
    loop.start(0.05)
    assert wait_until(lambda: not loop.running)
    assert loop.last_error and "débranchée" in loop.last_error
    assert loop.latest["fault"] == loop.last_error
    assert loop.latest["health"]["level"] == "red"


def test_subscribers_receive_messages(tmp_path):
    loop = imaging_loop.ImagingLoop(small_camera(tmp_path), controller="none")
    loop.connect_camera()
    received = []
    unsubscribe = loop.subscribe(received.append)
    loop.start(0.05)
    try:
        assert wait_until(lambda: bool(received))
    finally:
        loop.stop()
        unsubscribe()
    assert "image" in received[0] and "stars" in received[0]


# =========================================================================================
# Serveur : les routes telles que le frontend les appelle
# =========================================================================================
@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("STARTRACKER_CAMERA", "simulated")
    monkeypatch.setenv("STARTRACKER_CONTROLLER", "none")     # rapide, sans torch
    import server
    server._loop = None
    server.clients.clear()
    server.state.update(camera=False, mount=False, guiding=False)
    monkeypatch.setattr(server, "make_camera",
                        lambda *args, **kwargs: imaging_loop.SimulatedCamera(
                            shape=(180, 240), n_stars=12, spool=str(tmp_path / "srv")))
    from fastapi.testclient import TestClient
    with TestClient(server.app) as test_client:
        yield test_client
    server._loop = None


def test_routes_follow_the_contract(client):
    assert client.get("/api/status").json()["camera"] is False
    assert client.post("/api/guiding/start?exposure=0.05").status_code == 409

    connected = client.post("/api/connect", content=b"")     # POST sans corps
    assert connected.status_code == 200
    body = connected.json()
    assert body["camera"] is True
    assert body["mount_required"] is False
    assert body["controller"] == "none"

    bad = client.post("/api/guiding/start?exposure=0")
    assert bad.status_code == 422 and "hors limites" in bad.json()["detail"]

    started = client.post("/api/guiding/start?exposure=0.05")
    assert started.status_code == 200 and started.json()["exposure_s"] == 0.05

    deadline = time.time() + 25
    message = None
    while time.time() < deadline and message is None:
        message = client.get("/api/guiding/latest").json()
        time.sleep(0.05)
    assert message is not None and "image" in message

    assert client.get("/api/status").json()["guiding"] is True
    assert client.post("/api/guiding/stop").json()["guiding"] is False
    assert client.get("/api/status").json()["guiding"] is False


def test_websocket_streams_the_loop(client):
    client.post("/api/connect")
    client.post("/api/guiding/start?exposure=0.05")
    try:
        with client.websocket_connect("/ws/guiding") as websocket:
            message = websocket.receive_json()
    finally:
        client.post("/api/guiding/stop")
    assert set(message) >= {"iteration", "timestamp", "image", "stars"}


def test_exposure_accepted_in_json_body(client):
    client.post("/api/connect")
    answer = client.post("/api/guiding/start", json={"exposure_s": 0.05})
    client.post("/api/guiding/stop")
    assert answer.status_code == 200 and answer.json()["exposure_s"] == 0.05


if __name__ == "__main__":
    sys.exit(pytest.main([str(Path(__file__).resolve()), "-q"]))
