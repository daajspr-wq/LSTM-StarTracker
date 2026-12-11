"""tests/test_imaging_loop.py - la boucle d'imagerie et le serveur frontend.

Vérifie le parcours complet tel que le frontend le déclenche :
    connect -> start(exposure_s) -> messages (image + étoiles + mesure) -> stop

La caméra est simulée, mais les images passent par un vrai FITS et par frame_io : c'est la
chaîne du terrain, sans OmniSim.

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

import imaging_loop                        # noqa: E402


def small_camera(tmp_path, n_stars=12):
    return imaging_loop.SimulatedCamera(shape=(180, 240), n_stars=n_stars,
                                        spool=str(tmp_path / "spool"))


def wait_for_message(loop, timeout_s=20.0, minimum=1):
    """Attend que la boucle ait produit au moins `minimum` messages."""
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if loop.latest is not None and loop.frames >= minimum:
            return loop.latest
        time.sleep(0.02)
    raise AssertionError(f"aucun message après {timeout_s} s (frames={loop.frames}, "
                         f"erreur={loop.last_error})")


# =========================================================================================
# La boucle
# =========================================================================================
def test_start_before_connect_is_refused(tmp_path):
    loop = imaging_loop.ImagingLoop(small_camera(tmp_path))
    with pytest.raises(imaging_loop.CameraUnavailable):
        loop.start(0.05)


def test_bad_exposure_is_refused(tmp_path):
    loop = imaging_loop.ImagingLoop(small_camera(tmp_path))
    loop.connect_camera()
    for bad in (0, -1, 10 ** 6, "abc", None):
        with pytest.raises(imaging_loop.BadExposure):
            loop.start(bad)


def test_loop_produces_frontend_messages(tmp_path):
    loop = imaging_loop.ImagingLoop(small_camera(tmp_path))
    assert loop.connect_camera() is True
    answer = loop.start(0.05)
    assert answer["guiding"] is True and answer["exposure_s"] == 0.05
    try:
        message = wait_for_message(loop, minimum=2)
    finally:
        loop.stop()

    # Ce que le frontend reçoit pour afficher la boucle d'imagerie.
    for field in ("iteration", "timestamp", "image", "stars", "loop_time_ms", "health"):
        assert field in message, field
    assert message["exposure_s"] == 0.05
    assert len(message["stars"]) >= 5
    assert message["health"]["level"] in ("green", "orange")
    json.dumps(message, allow_nan=False)                 # rien de numpy, aucun NaN
    assert loop.running is False


def test_second_start_does_not_launch_a_second_loop(tmp_path):
    loop = imaging_loop.ImagingLoop(small_camera(tmp_path))
    loop.connect_camera()
    first = loop.start(0.05)
    try:
        second = loop.start(0.5)
        assert second["already_running"] is True
        assert second["exposure_s"] == first["exposure_s"] == 0.05
        frames_before = loop.frames
        time.sleep(0.4)
        # Une seule boucle : la cadence reste celle de la pose, pas deux fois plus rapide.
        assert loop.frames - frames_before <= 12
    finally:
        loop.stop()


def test_stop_then_start_again(tmp_path):
    loop = imaging_loop.ImagingLoop(small_camera(tmp_path))
    loop.connect_camera()
    loop.start(0.05)
    wait_for_message(loop, minimum=1)
    loop.stop()
    assert loop.running is False
    loop.stop()                                          # sans effet, comme le veut le contrat
    loop.start(0.05)                                     # redémarrage
    try:
        wait_for_message(loop, minimum=2, timeout_s=20)
    finally:
        loop.stop()


def test_subscribers_receive_messages(tmp_path):
    loop = imaging_loop.ImagingLoop(small_camera(tmp_path))
    loop.connect_camera()
    received = []
    unsubscribe = loop.subscribe(received.append)
    loop.start(0.05)
    try:
        deadline = time.time() + 20
        while not received and time.time() < deadline:
            time.sleep(0.02)
    finally:
        loop.stop()
        unsubscribe()
    assert received and "image" in received[0]


def test_pose_failure_stops_the_loop_with_a_fault(tmp_path):
    class BrokenCamera(imaging_loop.SimulatedCamera):
        def __init__(self):
            super().__init__(shape=(64, 64), n_stars=3, spool=str(tmp_path / "spool2"))

        def expose(self, exposure_s):
            raise imaging_loop.CameraUnavailable("caméra débranchée")

    loop = imaging_loop.ImagingLoop(BrokenCamera())
    loop.connect_camera()
    loop.start(0.05)
    deadline = time.time() + 10
    while time.time() < deadline and loop.running:
        time.sleep(0.02)
    assert loop.running is False
    assert loop.last_error and "débranchée" in loop.last_error
    assert loop.latest["fault"] == loop.last_error
    assert loop.latest["health"]["level"] == "red"


# =========================================================================================
# Le serveur, tel que le frontend l'appelle
# =========================================================================================
@pytest.fixture()
def client(tmp_path, monkeypatch):
    """Client HTTP du serveur, caméra simulée (petite, pour la vitesse du test)."""
    monkeypatch.setenv("STARTRACKER_CAMERA", "simulated")
    import server
    server._loop = None
    server.clients.clear()
    monkeypatch.setattr(server, "make_camera",
                        lambda: imaging_loop.SimulatedCamera(shape=(180, 240), n_stars=12,
                                                             spool=str(tmp_path / "srv")))
    from fastapi.testclient import TestClient
    with TestClient(server.app) as test_client:
        yield test_client
    server._loop = None


def test_routes_follow_the_contract(client):
    assert client.get("/api/status").json()["camera"] is False

    started_too_early = client.post("/api/guiding/start?exposure=0.05")
    assert started_too_early.status_code == 409            # caméra non connectée

    connected = client.post("/api/connect", content=b"")   # POST sans corps, comme le frontend
    assert connected.status_code == 200
    body = connected.json()
    assert body["camera"] is True
    assert body["mount_required"] is False                 # la boucle d'imagerie n'en a pas besoin
    assert client.get("/api/status").json()["camera"] is True

    bad = client.post("/api/guiding/start?exposure=0")
    assert bad.status_code == 422 and "hors limites" in bad.json()["detail"]

    started = client.post("/api/guiding/start?exposure=0.05")
    assert started.status_code == 200
    assert started.json()["exposure_s"] == 0.05

    # Mode polling du frontend : /api/guiding/latest doit finir par servir un message.
    deadline = time.time() + 20
    message = None
    while time.time() < deadline and message is None:
        message = client.get("/api/guiding/latest").json()
        time.sleep(0.05)
    assert message is not None and "image" in message

    assert client.get("/api/status").json()["guiding"] is True
    assert client.post("/api/guiding/stop").json()["guiding"] is False
    assert client.get("/api/status").json()["guiding"] is False


def test_websocket_streams_the_loop(client):
    assert client.post("/api/connect").json()["camera"] is True
    client.post("/api/guiding/start?exposure=0.05")
    try:
        with client.websocket_connect("/ws/guiding") as websocket:
            message = websocket.receive_json()
    finally:
        client.post("/api/guiding/stop")
    assert set(message) >= {"iteration", "timestamp", "image", "stars"}
    assert message["iteration"] >= 0


def test_exposure_accepted_in_json_body(client):
    """La même valeur peut arriver en corps JSON : utile pour un client qui préfère ça."""
    client.post("/api/connect")
    answer = client.post("/api/guiding/start", json={"exposure_s": 0.05})
    client.post("/api/guiding/stop")
    assert answer.status_code == 200 and answer.json()["exposure_s"] == 0.05


if __name__ == "__main__":
    sys.exit(pytest.main([str(Path(__file__).resolve()), "-q"]))
