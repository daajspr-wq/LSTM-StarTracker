"""server.py - le backend matériel du contrat frontend (caméra réelle + pipeline LSTM).

    pip install -r src/guiding/backend/requirements.txt
    cd src/guiding/backend
    python server.py                              # caméra ASCOM, port 8000
    STARTRACKER_CAMERA=simulated python server.py # même serveur, poses simulées

Routes (identiques au contrat « Star tracker - backend to frontend interface.md ») :

    POST /api/connect                     ouvre la caméra (et la monture si elle existe)
    POST /api/guiding/start?exposure=5.0  lance la boucle pour ce temps de pose
    POST /api/guiding/stop                arrête la boucle
    WS   /ws/guiding                      un message JSON par pose
    GET  /api/status                      {"camera", "mount", "guiding", ...}
    GET  /api/guiding/latest              dernier message, ou null

Le message est construit par `pipeline/frontend_adapter.to_frontend` (prediction, command,
lstm_loss compris) ; ce serveur ajoute `health` (feu tricolore) et `exposure_s`.

Réglages par variables d'environnement, tous facultatifs :

    STARTRACKER_CAMERA       devices (défaut) | simulated
    STARTRACKER_CONTROLLER   lstm (défaut) | lstm_adapt | p | none
    STARTRACKER_PLATE_SCALE  arcsec/px (défaut 1.1) : sert à convertir la correction en arcsec
    STARTRACKER_WORM_PERIOD  période du ver sans fin, s (défaut 600) : entrée du LSTM
    STARTRACKER_LATENCY      trames entre pose et correction appliquée (défaut 1)
    STARTRACKER_IMAGE_EVERY  envoyer l'image tous les N messages (0 = jamais)
    STARTRACKER_IMAGE_SCALE  réduire l'image avant envoi (0.5 = moitié, coordonnées suivies)
    STARTRACKER_CAMERA_ANGLE angle caméra/monture en degrés (None = non calibré)
    STARTRACKER_ASCOM        serveur ASCOM « hôte:port » (défaut : découverte locale)
    STARTRACKER_PORT/HOST    port et interface d'écoute (8000 / 0.0.0.0)
"""
from __future__ import annotations

import asyncio
import os
import threading
from contextlib import asynccontextmanager

import _bootstrap  # noqa: F401  (preprocessing/, lstm/ et pipeline/ sur sys.path)

from fastapi import FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from pydantic import BaseModel

import devices_bridge
from imaging_loop import (DEFAULT_EXPOSURE_S, BadExposure, CameraUnavailable, ImagingLoop,
                          make_camera)

CFG = {
    "camera": os.environ.get("STARTRACKER_CAMERA", "devices").lower(),
    "controller": os.environ.get("STARTRACKER_CONTROLLER", "lstm").lower(),
    "plate_scale": float(os.environ.get("STARTRACKER_PLATE_SCALE", "1.1")),
    "worm_period_s": float(os.environ.get("STARTRACKER_WORM_PERIOD", "600")),
    "latency": int(os.environ.get("STARTRACKER_LATENCY", "1")),
    "image_every": int(os.environ.get("STARTRACKER_IMAGE_EVERY", "1")),
    "image_scale": float(os.environ.get("STARTRACKER_IMAGE_SCALE", "1.0")),
    "camera_angle_deg": (float(os.environ["STARTRACKER_CAMERA_ANGLE"])
                         if os.environ.get("STARTRACKER_CAMERA_ANGLE") else None),
    "ascom": os.environ.get("STARTRACKER_ASCOM") or None,
}

state = {"camera": False, "mount": False, "guiding": False, "mount_required": False}
clients: set[WebSocket] = set()
_loop: ImagingLoop | None = None
_mount = None
_mount_devices = None
_loop_guard = threading.Lock()
_asyncio_loop: asyncio.AbstractEventLoop | None = None


class StartBody(BaseModel):
    """Corps JSON facultatif de /api/guiding/start."""

    exposure_s: float | None = None


# ======================================================================================
# La boucle et sa diffusion vers les WebSockets
# ======================================================================================
def get_loop() -> ImagingLoop:
    """La boucle unique du serveur (créée au premier usage)."""
    global _loop
    with _loop_guard:
        if _loop is None:
            _loop = ImagingLoop(
                make_camera(CFG["camera"], server=CFG["ascom"]),
                controller=CFG["controller"],
                plate_scale=CFG["plate_scale"],
                worm_period_s=CFG["worm_period_s"],
                latency=CFG["latency"],
                camera_angle_deg=CFG["camera_angle_deg"],
                image_every=CFG["image_every"],
                image_scale=CFG["image_scale"],
                on_fault=lambda text: state.update(guiding=False))
            _loop.subscribe(_broadcast_from_thread)
        return _loop


def _broadcast_from_thread(message):
    """Appelé depuis le fil de la boucle : renvoie l'envoi dans la boucle asyncio."""
    if _asyncio_loop is None or not clients:
        return
    asyncio.run_coroutine_threadsafe(_broadcast(message), _asyncio_loop)


async def _broadcast(message):
    dead = []
    for websocket in list(clients):
        try:
            await websocket.send_json(message)
        except Exception:
            dead.append(websocket)
    for websocket in dead:
        clients.discard(websocket)


@asynccontextmanager
async def lifespan(application):
    """Retient la boucle asyncio (pour diffuser depuis le fil) et arrête tout proprement."""
    global _asyncio_loop
    _asyncio_loop = asyncio.get_running_loop()
    try:
        yield
    finally:
        if _loop is not None:
            _loop.stop(timeout_s=5.0)
        _close_mount()


app = FastAPI(title="Star tracker - imaging backend", version="2.0", lifespan=lifespan)


# ======================================================================================
# Routes
# ======================================================================================
@app.post("/api/connect")
def connect():
    """Ouvre la caméra (et la monture si elle répond). Répond toujours 200."""
    global _mount, _mount_devices
    loop = get_loop()
    camera_ok, detail = False, None
    try:
        camera_ok = bool(loop.connect_camera())
    except CameraUnavailable as error:
        detail = str(error)
    except Exception as error:                 # noqa: BLE001 - le frontend veut un booléen
        detail = f"caméra : {error}"
    state["camera"] = camera_ok

    if _mount is None:
        _mount, _mount_devices = devices_bridge.connect_mount(
            [CFG["ascom"]] if CFG["ascom"] else None)
    state["mount"] = _mount is not None
    if not state["mount"] and not detail:
        detail = ("monture non trouvée : la boucle d'imagerie fonctionne sans elle "
                  "(mount_required = false)")

    answer = {"camera": camera_ok, "mount": state["mount"], "mount_required": False,
              "controller": loop.controller_name(),
              "exposure_s": _default_exposure(loop)}
    if detail:
        answer["detail"] = detail
    return answer


def _default_exposure(loop) -> float:
    low, high = loop.exposure_limits()
    return min(max(DEFAULT_EXPOSURE_S, low), high)


def _close_mount():
    global _mount, _mount_devices
    try:
        if _mount is not None:
            _mount.disconnect()
    except Exception:
        pass
    try:
        if _mount_devices is not None:
            _mount_devices.close()
    except Exception:
        pass
    _mount, _mount_devices = None, None


@app.post("/api/guiding/start")
def start(exposure: float | None = Query(default=None, description="temps de pose en s"),
          body: StartBody | None = None):
    """Lance la boucle. Seul paramètre : le temps de pose.

    Répond immédiatement, la boucle tourne en tâche de fond. Deuxième appel sans arrêt :
    renvoie l'état courant sans lancer une seconde boucle (comme l'exige le contrat).
    """
    loop = get_loop()
    if not loop.camera_connected:
        raise HTTPException(status_code=409, detail="caméra non connectée")
    value = exposure
    if value is None and body is not None:
        value = body.exposure_s
    if value is None:
        value = loop.exposure_s if loop.exposure_s is not None else _default_exposure(loop)
    try:
        answer = loop.start(value)
    except BadExposure as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except CameraUnavailable as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    except Exception as error:                 # torch absent, checkpoint illisible, ...
        raise HTTPException(status_code=500,
                            detail=f"pipeline indisponible : {error}") from error
    state["guiding"] = True
    return answer


@app.post("/api/guiding/stop")
def stop():
    """Arrête la boucle. Sans effet si elle ne tourne pas."""
    answer = get_loop().stop()
    state["guiding"] = False
    return answer


@app.get("/api/status")
def status():
    loop = _loop
    return {"camera": state["camera"],
            "mount": state["mount"],
            "guiding": bool(loop.running) if loop is not None else False,
            "mount_required": False,
            "controller": loop.controller_name() if loop is not None else CFG["controller"],
            "exposure_s": loop.exposure_s if loop is not None else None}


@app.get("/api/guiding/latest")
def latest():
    return _loop.latest if _loop is not None else None


@app.websocket("/ws/guiding")
async def stream(websocket: WebSocket):
    """Le frontend ouvre ce canal avant `start` : on accepte toujours, même à l'arrêt."""
    await websocket.accept()
    clients.add(websocket)
    try:
        if _loop is not None and _loop.latest is not None:
            await websocket.send_json(_loop.latest)      # état courant
        while True:
            await websocket.receive_text()               # le frontend n'écrit jamais
    except WebSocketDisconnect:
        clients.discard(websocket)
    except Exception:
        clients.discard(websocket)


def main():                                            # pragma: no cover - lancement manuel
    import uvicorn
    port = int(os.environ.get("STARTRACKER_PORT", "8000"))
    host = os.environ.get("STARTRACKER_HOST", "0.0.0.0")
    print(f"Star tracker imaging backend -> http://{host}:{port}  "
          f"(caméra {CFG['camera']}, contrôleur {CFG['controller']})")
    uvicorn.run(app, host=host, port=port, log_level="info")


if __name__ == "__main__":
    main()
