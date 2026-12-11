"""imaging_loop.py - la boucle du backend matériel : une pose -> un message frontend.

Le seul réglage que le frontend envoie est le temps de pose ; tout le reste vient du
pipeline de la branche mainLSTM, réutilisé tel quel.

    loop = ImagingLoop(camera)          # DevicesCamera() en vrai, SimulatedCamera() en dev
    loop.connect_camera()               # bouton Connect
    loop.start(5.0)                     # POST /api/guiding/start?exposure=5.0
    loop.stop()                         # POST /api/guiding/stop

Une itération :

    camera.expose(exposure_s) -> FITS (sur disque, relu tout de suite)
        -> frame_io.CameraFrame (image + DATE-OBS + XBINNING + XPIXSZ)
        -> GuidingPipeline.step(image)         calibration, détection, appariement, LSTM
        -> frontend_adapter.to_frontend(...)   message du contrat (image, étoiles, erreur,
                                               prediction, command, lstm_loss)
        -> + health (feu tricolore) + exposure_s
        -> WebSocket /ws/guiding et GET /api/guiding/latest

Il n'y a ici aucune logique de guidage : elle reste dans pipeline/ et lstm/. Ce module
n'ajoute que ce que le pipeline ne peut pas savoir : la caméra réelle, le temps de pose,
l'horodatage de pose et le feu tricolore.
"""
from __future__ import annotations

import datetime as dt
import os
import queue
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

import _bootstrap  # noqa: F401  (preprocessing/, lstm/ et pipeline/ sur sys.path)
from frame_io import CameraFrame, frame_from_exposure, frame_from_fits
from frontend_adapter import to_frontend
from guiding_pipeline import GuidingPipeline
from health import from_status as health_from_status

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
    """Caméra simulée simple : dérive linéaire du champ, pour les tests et le dev.

    Écrit un vrai FITS dans `spool` puis le relit par `frame_io` : la chaîne exercée est
    celle du terrain. Pour une nuit simulée complète (erreur périodique du ver, turbulence,
    jeu mécanique), utiliser `pipeline/backend.py`, qui branche le simulateur d'entraînement.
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
        self.applied = np.zeros(2)          # corrections que « la monture » a exécutées
        self.pending = np.zeros(2)          # reçue à la trame k, exécutée à la trame k+1
        self.connected = False
        self.count = 0

    def connect(self) -> bool:
        self.connected = True
        return True

    def apply_correction(self, correction_px):
        """Simule la monture avec un retard d'une trame, comme le vrai matériel.

        La correction calculée sur la trame k n'est donc visible qu'à la trame k+1, ce que
        le guidage suppose (`interfaces.latency = 1`). Sans ce retard, le LSTM prédit un
        futur qui n'est pas celui qu'il observe et la boucle se stabilise de travers.
        Une vraie monture le fait par impulsions (`pulse_guide`, via devices/).
        """
        self.pending = self.pending + np.asarray(correction_px, float)

    def exposure_limits(self):
        return EXPOSURE_MIN_S, EXPOSURE_MAX_S

    def is_simulated(self) -> bool:
        return True

    def expose(self, exposure_s: float) -> CameraFrame:
        if not self.connected:
            raise CameraUnavailable("caméra simulée non connectée")
        n = self.count
        self.count += 1
        self.applied = self.applied + self.pending      # la correction de k arrive à k+1
        self.pending = np.zeros(2)
        shift = self.drift * n - self.applied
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

    N'importe `alpyca` qu'au moment de la connexion : la partie imagerie reste utilisable
    (et testable) sur un poste sans ASCOM.
    """

    def __init__(self, server=None, device_id=None, spool=DEFAULT_SPOOL, extra_header=None,
                 frames="real"):
        self.server = server
        self.device_id = device_id
        self.spool = Path(spool)
        self.extra_header = dict(extra_header or {})
        self.frames_mode = "simulated" if str(frames).lower().startswith(("sim", "fake")) else "real"
        self.connected = False
        self._devices = None
        self._camera = None
        self._sim = None
        self._limits = (EXPOSURE_MIN_S, EXPOSURE_MAX_S)

    def set_frames_mode(self, frames):
        """Bascule entre poses réelles et poses fabriquées, sans refermer la caméra."""
        self.frames_mode = ("simulated" if str(frames).lower().startswith(("sim", "fake"))
                            else "real")

    def connect(self) -> bool:
        from devices_bridge import devices_module
        module = devices_module()
        DeviceKind, Devices = module.DeviceKind, module.Devices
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
            self._limits = (max(EXPOSURE_MIN_S, float(getattr(info, "exposure_min",
                                                             EXPOSURE_MIN_S))),
                            min(EXPOSURE_MAX_S, float(getattr(info, "exposure_max",
                                                              EXPOSURE_MAX_S))))
        except Exception:
            pass                                      # limites par défaut, on ne bloque pas
        self.connected = True
        return True

    def exposure_limits(self):
        return self._limits

    def is_simulated(self) -> bool:
        return False

    def expose(self, exposure_s: float) -> CameraFrame:
        if not self.connected or self._camera is None:
            raise CameraUnavailable("caméra non connectée")
        if self.frames_mode == "simulated":          # données fabriquées, matériel ouvert
            if self._sim is None:
                self._sim = SimulatedCamera(spool=self.spool)
                self._sim.connect()
            return self._sim.expose(exposure_s)
        result = self._camera.expose(float(exposure_s), self.spool,
                                     extra_header=self.extra_header)
        frame = frame_from_exposure(result)
        try:                                          # le FITS a été lu : on libère le disque
            Path(result.fits_path).unlink(missing_ok=True)
        except Exception:
            pass
        return frame

    def apply_correction(self, correction_px):
        """Pose fabriquée : la monture simulée suit les corrections ; la vraie monture est
        pilotée séparément par mount_link.py."""
        if self.frames_mode == "simulated" and self._sim is not None:
            self._sim.apply_correction(correction_px)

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


class HybridCamera(SimulatedCamera):
    """Ouvre la vraie caméra et la vraie monture, mais rend des poses synthétiques.

    C'est le mode à utiliser quand le matériel est branché et doit vraiment se connecter
    (le bouton Connect parle à ASCOM, la caméra s'ouvre, la monture s'ouvre) alors que le
    tube ne pointe pas le ciel : les images, les étoiles et les courbes affichées sont
    fabriquées, mais la connectivité est réelle.

    Les limites de pose sont celles de la vraie caméra : une pose hors plage est refusée
    comme sur le terrain.
    """

    def __init__(self, server=None, device_id=None, spool=DEFAULT_SPOOL, **sim_kwargs):
        sim_kwargs = {k: v for k, v in sim_kwargs.items()
                      if k in ("shape", "n_stars", "drift_px", "seed")}
        super().__init__(spool=spool, **sim_kwargs)
        self.real = DevicesCamera(server=server, device_id=device_id, spool=spool)
        self._limits = (EXPOSURE_MIN_S, EXPOSURE_MAX_S)

    def connect(self) -> bool:
        self.real.connect()                  # vraie caméra : échoue si ASCOM ne répond pas
        self.connected = self.real.connected
        self._limits = self.real.exposure_limits()
        return self.connected

    def exposure_limits(self):
        return self._limits

    def is_simulated(self) -> bool:
        return True

    def close(self):
        self.real.close()
        self.connected = False


def _write_fits(path, image, header):
    """Écrit un FITS avec le writer du dépôt (même code que la caméra réelle)."""
    from frame_io import _READER
    if _READER is None:
        raise CameraUnavailable("writer FITS du dépôt introuvable")
    _READER.write_fits(path, image, header)


def make_camera(kind=None, frames=None, **kwargs):
    """Caméra selon `kind` et `frames` (ou STARTRACKER_CAMERA / STARTRACKER_FRAMES).

    kind   : "devices" (défaut) ou "simulated" (aucun matériel).
    frames : "real" (défaut) ou "simulated" — déconnecte les données du matériel tout en
             gardant la vraie caméra et la vraie monture ouvertes (mode hybride).
    """
    kind = (kind or os.environ.get("STARTRACKER_CAMERA") or "devices").lower()
    frames = (frames or os.environ.get("STARTRACKER_FRAMES") or "real").lower()
    if kind.startswith("sim"):
        return SimulatedCamera(**{k: v for k, v in kwargs.items()
                                  if k in ("shape", "n_stars", "drift_px", "seed", "spool")})
    devices_kwargs = {k: v for k, v in kwargs.items()
                      if k in ("server", "device_id", "spool", "extra_header")}
    return DevicesCamera(frames=frames, **devices_kwargs)


# ======================================================================================
# La boucle
# ======================================================================================
class ImagingLoop:
    """Une pose à la fois, dans un fil dédié. `start(exposure_s)` est le seul réglage.

    controller : "lstm" (défaut), "lstm_adapt", "p" (proportionnel) ou "none" (mesure seule).
    image_every : envoyer l'image tous les N messages (0 = jamais).
    image_scale : réduire l'image (les coordonnées suivent, cf. frontend_adapter).
    """

    def __init__(self, camera, controller="lstm", *, mount=None, plate_scale=1.1, latency=1,
                 worm_period_s=600.0, lost_px=200.0, ckpt=None, camera_angle_deg=None,
                 flip=False, image_every=1, image_scale=1.0, max_stars=None,
                 frame_budget_ms=333.3, pipeline=None, on_fault=None):
        self.camera = camera
        self.mount = mount          # MountLink (mount_link.py) ou None
        self.controller_kind = controller
        self.plate_scale, self.camera_angle_deg, self.flip = plate_scale, camera_angle_deg, flip
        self.image_every = max(0, int(image_every))
        self.image_scale = float(image_scale)
        self.max_stars = max_stars
        self.frame_budget_ms = frame_budget_ms
        self.on_fault = on_fault
        self._pipeline_kwargs = dict(controller=controller, plate_scale=plate_scale,
                                     latency=latency, worm_period_s=worm_period_s,
                                     lost_px=lost_px)
        if ckpt is not None:
            self._pipeline_kwargs["ckpt"] = ckpt
        if max_stars is not None:
            self._pipeline_kwargs["max_stars_in_status"] = max_stars
        self.pipeline = pipeline
        self.latest = None
        self.last_status = None
        self.last_error = None
        self.exposure_s = None
        self.frames = 0
        self._thread = None
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._subscribers = []
        self.history = queue.Queue(maxsize=256)
        self._lost = 0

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

    def controller_name(self) -> str:
        return str(getattr(self.pipeline, "controller_kind", self.controller_kind))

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
                return {"guiding": True, "exposure_s": self.exposure_s,
                        "already_running": True}
            if self.pipeline is None:            # construit au premier démarrage seulement
                self.pipeline = GuidingPipeline(**self._pipeline_kwargs)
            self._stop.clear()
            self.last_error = None
            self._lost = 0
            self.exposure_s = exposure
            self.frames = 0
            self._thread = threading.Thread(target=self._run, args=(exposure,),
                                            name="imaging-loop", daemon=True)
            self._thread.start()
        return {"guiding": True, "exposure_s": exposure, "already_running": False,
                "controller": self.controller_name()}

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
        if self.pipeline is not None:
            self.pipeline.reset()
        self.frames = 0
        self._lost = 0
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
            began = time.perf_counter()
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
                status = self.pipeline.step(frame.image)
                self.last_status = status
                image = (frame.image if self.image_every and
                         self.frames % self.image_every == 0 else None)
                message = to_frontend(status, self.frames, image=image,
                                      image_every=1, image_scale=self.image_scale,
                                      plate_scale=self.plate_scale,
                                      camera_angle_deg=self.camera_angle_deg,
                                      flip=self.flip,
                                      loop_time_ms=1000 * (time.perf_counter() - began))
                self._lost = (self._lost + 1 if status.get("state") == "no_measurement"
                              else 0)
                message["health"] = health_from_status(status, self.frame_budget_ms,
                                                       lost_frames=self._lost)
                message["exposure_s"] = float(exposure_s)          # hors contrat, ignoré
                message["frame_start_unix"] = frame.start_unix       # début de pose (DATE-OBS)
                apply = getattr(self.camera, "apply_correction", None)
                if apply is not None:                  # caméra simulée : monture dans le même objet
                    apply(status["correction_px"])
                if self.mount is not None and status.get("correction_px")                         and any(abs(float(v)) > 1e-9 for v in status["correction_px"]):
                    try:                            # vraie monture : impulsions de guidage
                        sent = self.mount.apply(status["correction_px"], self.plate_scale)
                        if sent:
                            message["mount_command"] = sent
                    except Exception as mount_error:
                        message["mount_command"] = {"error": str(mount_error)}
            except Exception as error:
                self._fault(f"traitement de la pose impossible : {error}")
                return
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

        Le contrat n'a pas encore de champ pour ça (il le propose comme option) ; le
        frontend l'affiche et repasse en repos.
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
