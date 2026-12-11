"""server.py - le backend HTTP/WebSocket du contrat frontend, pour la partie imagerie.

    pip install fastapi "uvicorn[standard]"
    cd src/guiding/backend
    python server.py                        # écoute sur 0.0.0.0:8000
    python star_tracker_frontend.py --backend http://localhost:8000

Routes (identiques au contrat « Star tracker - backend to frontend interface.md ») :

    POST /api/connect                     ouvre la caméra -> {"camera": bool, "mount": bool}
    POST /api/guiding/start?exposure=5.0  lance la boucle d'imagerie pour ce temps de pose
    POST /api/guiding/stop                arrête la boucle
    WS   /ws/guiding                      un message JSON par pose
    GET  /api/status                      {"camera", "mount", "guiding"}
    GET  /api/guiding/latest              dernier message, ou null

Différence avec le squelette du contrat : `start` prend le **temps de pose**. C'est le seul
réglage que la partie imagerie a besoin de recevoir, et le contrat laisse explicitement les
routes évoluer si le backend en a besoin. Le temps de pose arrive en paramètre d'URL
(`?exposure=5.0`), et un corps JSON `{"exposure_s": 5.0}` est accepté aussi.

Le montage n'est pas piloté ici : `mount` vaut true seulement si une monture est réellement
trouvée, et `mount_required` est faux pour cette boucle d'imagerie, ce qui autorise le
frontend à démarrer sans monture.
"""
from __future__ import annotations

import asyncio
import os
import sys
import threading
from contextlib import asynccontextmanager

import _paths  # noqa: F401  (preprocessing/ et backend/ sur sys.path)

from fastapi import FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from pydantic import BaseModel

from imaging_loop import (DEFAULT_EXPOSURE_S, BadExposure, CameraUnavailable, ImagingLoop,
                          make_camera)


@asynccontextmanager
async def lifespan(application):
    """Retient la boucle asyncio (pour diffuser depuis le fil de la boucle) et arrête tout."""
    global _asyncio_loop
    _asyncio_loop = asyncio.get_running_loop()
    try:
        yield
    finally:
        if _loop is not None:
            _loop.stop(timeout_s=5.0)


app = FastAPI(title="Star tracker - imaging backend", version="1.0", lifespan=lifespan)

state = {"camera": False, "mount": False, "guiding": False, "mount_required": False}
clients: set[WebSocket] = set()
_loop: ImagingLoop | None = None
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
            _loop = ImagingLoop(make_camera())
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


# ======================================================================================
# Routes
# ======================================================================================
@app.post("/api/connect")
def connect():
    """Ouvre la caméra. Répond toujours 200 : un appareil en échec vaut false."""
    loop = get_loop()
    camera_ok = False
    detail = None
    try:
        camera_ok = bool(loop.connect_camera())
    except CameraUnavailable as error:
        detail = str(error)
    except Exception as error:                 # noqa: BLE001 - le frontend veut un booléen
        detail = f"caméra : {error}"
    state["camera"] = camera_ok
    state["mount"] = _mount_present()
    answer = {"camera": camera_ok, "mount": state["mount"],
              "mount_required": False, "exposure_s": _default_exposure(loop)}
    if detail:
        answer["detail"] = detail
    return answer


def _mount_present() -> bool:
    """Monture trouvée sur les serveurs ASCOM, sans en dépendre.

    La boucle d'imagerie n'en a pas besoin ; ce booléen n'informe que l'interface.
    """
    try:
        repo = os.path.dirname(os.path.dirname(os.path.dirname(_paths.BACKEND_DIR)))
        devices_dir = os.path.join(repo, "devices")
        if devices_dir not in sys.path:
            sys.path.insert(0, devices_dir)
        from startracker_devices import DeviceKind, Devices
        with Devices() as devices:
            return bool(devices.list_devices(DeviceKind.MOUNT))
    except Exception:
        return False


def _default_exposure(loop) -> float:
    low, high = loop.exposure_limits()
    return min(max(DEFAULT_EXPOSURE_S, low), high)


@app.post("/api/guiding/start")
def start(exposure: float | None = Query(default=None, description="temps de pose en s"),
          body: StartBody | None = None):
    """Lance la boucle d'imagerie. Seul paramètre : le temps de pose.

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
            await websocket.send_json(_loop.latest)      # on lui donne l'état courant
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
          f"(caméra : {os.environ.get('STARTRACKER_CAMERA', 'devices')})")
    uvicorn.run(app, host=host, port=port, log_level="info")


if __name__ == "__main__":
    main()
