"""imaging_loop.py - la boucle d'imagerie : une pose -> un message frontend, en continu.

C'est la fonction que le frontend déclenche, avec le seul réglage qu'il possède : le temps
d'exposition.

    loop = ImagingLoop(camera)         # DevicesCamera() en vrai, SimulatedCamera() en dev
    loop.connect_camera()              # bouton Connect du frontend
    loop.start(5.0)                    # POST /api/guiding/start?exposure=5.0
    loop.latest                        # dernier message, pour GET /api/guiding/latest
    loop.stop()                        # POST /api/guiding/stop

Ce que fait la boucle, une fois par pose :

    camera.expose(exposure_s) -> FITS -> frame_io -> ImagingPipeline.step -> frontend_message
                                                                                    |
                                                                    status["measurement"] (prédiction)
                                                                    + subscribers (WebSocket)

Rien n'est décidé ici sur le guidage : aucune correction, aucun modèle. La boucle produit
des mesures et des images, et s'arrête sur demande.
"""
from __future__ import annotations

import datetime as dt
import os
import queue
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

import _paths  # noqa: F401  (preprocessing/ et backend/ sur sys.path)
from frontend_message import frontend_message
from frame_io import CameraFrame, frame_from_exposure, frame_from_fits
from imaging_pipeline import ImagingPipeline

EXPOSURE_MIN_S = 0.001
EXPOSURE_MAX_S = 3600.0
DEFAULT_EXPOSURE_S = 1.0
DEFAULT_SPOOL = os.path.join(tempfile.gettempdir(), "startracker_spool")


class CameraUnavailable(RuntimeError):
    """La caméra n'a pas pu être ouverte (absente, serveur ASCOM injoignable, alpyca absent)."""


class BadExposure(ValueError):
    """Temps de pose hors limites : à traduire en 4xx côté serveur."""


# ======================================================================================
# Sources d'images
# ======================================================================================
class SimulatedCamera:
    """Caméra simulée, pour développer sans matériel ni OmniSim.

    Écrit un vrai FITS dans `spool` puis le relit par `frame_io` : la chaîne exercée est
    celle du terrain, pas un raccourci. Le champ dérive de `drift_px` par pose, comme une
    monture mal réglée, ce qui donne des messages réalistes au frontend.
    """

    def __init__(self, shape=(480, 640), n_stars=26, drift_px=(0.55, -0.28), seed=11,
                 noise_adu=7.0, sky_adu=240.0, fwhm_px=3.2, spool=DEFAULT_SPOOL):
        self.shape, self.n_stars = tuple(shape), int(n_stars)
        self.drift = np.asarray(drift_px, float)
        self.rng = np.random.default_rng(seed)
        self.noise, self.sky, self.fwhm = float(noise_adu), float(sky_adu), float(fwhm_px)
        self.spool = Path(spool)
        self.spool.mkdir(parents=True, exist_ok=True)
        ny, nx = self.shape
        self.truth = np.column_stack([self.rng.uniform(30, nx - 30, self.n_stars),
                                      self.rng.uniform(30, ny - 30, self.n_stars)])
        self.truth[0] = (nx / 2 + 6.0, ny / 2 - 4.0)          # étoile nette près du centre
        self.flux = self.rng.uniform(600, 5000, self.n_stars)
        self.flux[0] = 6000.0
        self.connected = False
        self.count = 0

    def connect(self) -> bool:
        self.connected = True
        return True

    def exposure_limits(self):
        return EXPOSURE_MIN_S, EXPOSURE_MAX_S

    def expose(self, exposure_s: float) -> CameraFrame:
        if not self.connected:
            raise CameraUnavailable("caméra simulée non connectée")
        n = self.count
        self.count += 1
        shift = self.drift * n
        rng = np.random.default_rng(1000 + n)
        img = self.sky + rng.normal(0, self.noise, self.shape)
        yy, xx = np.mgrid[0:self.shape[0], 0:self.shape[1]]
        sigma = self.fwhm / (2 * np.sqrt(2 * np.log(2)))
        for (x0, y0), flux in zip(self.truth, self.flux):
            cx, cy = x0 + shift[0], y0 + shift[1]
            img += flux * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sigma ** 2))
        img = np.clip(img, 0, 65535).astype(np.uint16)

        start = dt.datetime.now(dt.timezone.utc)
        path = self.spool / f"sim_{n:06d}.fits"
        _write_fits(path, img, {
            "EXPTIME": float(exposure_s),
            "DATE-OBS": (start.strftime("%Y-%m-%dT%H:%M:%S.%f"), "UTC start of exposure"),
            "XBINNING": 1, "YBINNING": 1, "XPIXSZ": 1.1, "YPIXSZ": 1.1,
            "GAIN": 100, "CCD-TEMP": -6.5, "IMAGETYP": "Light Frame",
        })
        frame = frame_from_fits(path)
        path.unlink(missing_ok=True)          # les poses de simulation n'ont pas à s'accumuler
        return frame


class DevicesCamera:
    """La vraie caméra, via la couche connectivité du dépôt (ASCOM Alpaca).

    Ne dépend d'`alpyca` qu'au moment de la connexion : la partie imaging reste utilisable
    (et testable) sur un poste sans ASCOM.
    """

    def __init__(self, server=None, device_id=None, spool=DEFAULT_SPOOL, extra_header=None):
        self.server = server
        self.device_id = device_id
        self.spool = Path(spool)
        self.extra_header = dict(extra_header or {})
        self.connected = False
        self._devices = None
        self._camera = None
        self._limits = (EXPOSURE_MIN_S, EXPOSURE_MAX_S)

    def connect(self) -> bool:
        repo = Path(__file__).resolve().parents[3]
        devices_dir = str(repo / "devices")
        if devices_dir not in sys.path:
            sys.path.insert(0, devices_dir)
        try:
            from startracker_devices import DeviceKind, Devices
        except Exception as error:                    # alpyca absent, ou paquet incomplet
            raise CameraUnavailable(f"couche connectivité indisponible : {error}") from error
        self.spool.mkdir(parents=True, exist_ok=True)
        servers = [self.server] if self.server else None
        self._devices = Devices(servers=servers)
        cams = self._devices.list_devices(DeviceKind.CAMERA)
        if not cams:
            raise CameraUnavailable("aucune caméra trouvée sur les serveurs ASCOM")
        device = next((c for c in cams if self.device_id in (None, c.id)), cams[0])
        self._camera = self._devices.camera(device.id)
        self._camera.connect()
        try:
            info = self._camera.info()
            self._limits = (max(EXPOSURE_MIN_S, float(getattr(info, "exposure_min", EXPOSURE_MIN_S))),
                            min(EXPOSURE_MAX_S, float(getattr(info, "exposure_max", EXPOSURE_MAX_S))))
        except Exception:
            pass                                      # limites par défaut, on ne bloque pas
        self.connected = True
        return True

    def exposure_limits(self):
        return self._limits

    def expose(self, exposure_s: float) -> CameraFrame:
        if not self.connected or self._camera is None:
            raise CameraUnavailable("caméra non connectée")
        result = self._camera.expose(float(exposure_s), self.spool,
                                     extra_header=self.extra_header)
        frame = frame_from_exposure(result)
        try:                                          # le FITS a été lu : on libère le disque
            Path(result.fits_path).unlink(missing_ok=True)
        except Exception:
            pass
        return frame

    def close(self):
        try:
            if self._camera is not None:
                self._camera.disconnect()
        except Exception:
            pass
        try:
            if self._devices is not None:
                self._devices.close()
        except Exception:
            pass
        self.connected = False


def _write_fits(path, image, header):
    """Écrit un FITS avec le writer du dépôt (même code que la caméra réelle)."""
    from frame_io import _READER
    if _READER is None:
        raise CameraUnavailable("writer FITS du dépôt introuvable")
    _READER.write_fits(path, image, header)


def make_camera(kind=None, **kwargs):
    """Caméra selon `kind` : "devices" (défaut) ou "simulated".

    `STARTRACKER_CAMERA=simulated` permet de faire tourner tout le backend sans matériel.
    """
    kind = (kind or os.environ.get("STARTRACKER_CAMERA") or "devices").lower()
    if kind.startswith("sim"):
        return SimulatedCamera(**kwargs)
    return DevicesCamera(**{k: v for k, v in kwargs.items()
                            if k in ("server", "device_id", "spool", "extra_header")})


# ======================================================================================
# La boucle
# ======================================================================================
class ImagingLoop:
    """Une pose à la fois, dans un fil dédié. `start(exposure_s)` est le seul réglage.

    start(exposure_s) : démarre si ce n'est pas déjà en cours (un second start ne lance pas
                        une seconde boucle), valide le temps de pose, renvoie l'état.
    stop()            : arrête et attend la fin de la pose en cours.
    latest            : dernier message envoyé, pour le mode polling du frontend.
    subscribe(fn)     : appelée depuis le fil de la boucle à chaque message ; renvoie la
                        fonction de désabonnement. Le serveur s'en sert pour les WebSockets.
    """

    def __init__(self, camera, pipeline=None, *, quality=90, max_width=None, max_stars=None,
                 image_every=1, on_fault=None):
        self.camera = camera
        self.pipeline = pipeline if pipeline is not None else ImagingPipeline()
        self.quality, self.max_width, self.max_stars = quality, max_width, max_stars
        self.image_every = max(1, int(image_every))
        self.on_fault = on_fault
        self.latest = None
        self.last_error = None
        self.exposure_s = None
        self.frames = 0
        self._thread = None
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._subscribers = []
        self.history = queue.Queue(maxsize=256)

    # ------------------------------------------------------------------ état
    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    @property
    def camera_connected(self) -> bool:
        return bool(getattr(self.camera, "connected", False))

    def connect_camera(self) -> bool:
        """Ouvre la caméra. Renvoie True si elle répond (le frontend attend un booléen)."""
        self.camera.connect()
        return self.camera_connected

    def exposure_limits(self):
        try:
            return self.camera.exposure_limits()
        except Exception:
            return EXPOSURE_MIN_S, EXPOSURE_MAX_S

    def subscribe(self, callback):
        with self._lock:
            self._subscribers.append(callback)

        def unsubscribe():
            with self._lock:
                if callback in self._subscribers:
                    self._subscribers.remove(callback)

        return unsubscribe

    # ------------------------------------------------------------------ commandes
    def start(self, exposure_s=DEFAULT_EXPOSURE_S) -> dict:
        """Démarre la boucle. Seul paramètre : le temps de pose, en secondes."""
        exposure = self._validate_exposure(exposure_s)
        if not self.camera_connected:
            raise CameraUnavailable("caméra non connectée : appeler /api/connect d'abord")
        with self._lock:
            if self.running:                     # second start : on ne relance pas
                return {"guiding": True, "exposure_s": self.exposure_s, "already_running": True}
            self._stop.clear()
            self.last_error = None
            self.exposure_s = exposure
            self.frames = 0
            self._thread = threading.Thread(target=self._run, args=(exposure,),
                                            name="imaging-loop", daemon=True)
            self._thread.start()
        return {"guiding": True, "exposure_s": exposure, "already_running": False}

    def stop(self, timeout_s=10.0) -> dict:
        """Arrête la boucle. Sans effet si elle ne tourne pas (stop appelé deux fois)."""
        with self._lock:
            thread = self._thread
        self._stop.set()
        if thread is not None and thread.is_alive():
            thread.join(timeout=timeout_s)
        with self._lock:
            self._thread = None
        return {"guiding": False, "frames": self.frames}

    def reset(self):
        """Nouvelle session : la prochaine pose devient la référence."""
        self.pipeline.reset()
        self.frames = 0
        self.latest = None

    # ------------------------------------------------------------------ intérieur
    def _validate_exposure(self, exposure_s) -> float:
        try:
            exposure = float(exposure_s)
        except (TypeError, ValueError):
            raise BadExposure(f"temps de pose illisible : {exposure_s!r}")
        low, high = self.exposure_limits()
        if not (low <= exposure <= high):
            raise BadExposure(f"temps de pose {exposure} s hors limites "
                              f"[{low:g}, {high:g}] s")
        return exposure

    def _run(self, exposure_s):
        while not self._stop.is_set():
            try:
                frame = self.camera.expose(exposure_s)
            except Exception as error:
                if self._stop.is_set():               # arrêt demandé pendant la pose
                    break
                self._fault(f"pose impossible : {error}")
                return
            if self._stop.is_set():
                break
            try:
                status = self.pipeline.step(frame)
                message = frontend_message(
                    status, frame if self.frames % self.image_every == 0 else None,
                    quality=self.quality, max_width=self.max_width, max_stars=self.max_stars)
            except Exception as error:
                self._fault(f"traitement de la pose impossible : {error}")
                return
            message["exposure_s"] = float(exposure_s)     # info, hors contrat, ignorée du frontend
            self.frames += 1
            self.latest = message
            self._publish(message)
            try:
                self.history.put_nowait(message)
            except queue.Full:
                try:
                    self.history.get_nowait()
                    self.history.put_nowait(message)
                except queue.Empty:
                    pass

    def _publish(self, message):
        with self._lock:
            subscribers = list(self._subscribers)
        for callback in subscribers:
            try:
                callback(message)
            except Exception:                          # un abonné mort ne tue pas la boucle
                pass

    def _fault(self, text):
        """La boucle s'arrête sur erreur : dernier message porteur de `fault`.

        Le contrat n'a pas encore de champ pour ça (il le propose comme option) ; il est
        ajouté ici, le frontend ignore les champs qu'il ne connaît pas.
        """
        self.last_error = text
        message = dict(self.latest or {})
        message.update({"iteration": self.frames, "timestamp": time.time(),
                        "fault": text, "health": {"level": "red", "reasons": [text]}})
        self.latest = message
        self._publish(message)
        if self.on_fault is not None:
            try:
                self.on_fault(text)
            except Exception:
                pass
