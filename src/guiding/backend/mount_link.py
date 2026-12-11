"""mount_link.py - envoie réellement les corrections à la monture (ASCOM Alpaca).

Jusqu'ici la correction était calculée, affichée en arcsec, et jamais exécutée. Ici on la
transforme en impulsions de guidage (`pulse_guide`) sur les axes de la monture.

    link = MountLink(servers=["127.0.0.1:11111"])
    link.connect()
    sent = link.apply([1.5, -0.5], plate_scale=1.1)     # px capteur -> impulsions
    link.close()

Chaîne des unités :

    correction (px capteur)  ×  plate_scale (arcsec/px)  ->  arcsec sur x et y
    arcsec  ->  durée = arcsec / guide_rate (arcsec/s)   ->  millisecondes
    x (capteur)  ->  axe AD (EST/OUEST),  y -> axe Dec (NORD/SUD)

Les sens dépendent du montage optique (caméra nez au nord ou au sud, renvoi coudé ou non,
hémisphère). Tant que la calibration caméra-monture n'existe pas, ils sont réglables par
`signs` (STARTRACKER_MOUNT_SIGNS="-1,1") et l'angle caméra par `camera_angle_deg`
(STARTRACKER_CAMERA_ANGLE). Un signe faux ne casse rien : le guidage part en boucle ouverte
et l'erreur augmente — c'est justement ce que le feu tricolore montrera.

Sécurité : une impulsion est bornée (min_ms / max_ms) et une correction sous `deadband_ms`
n'est pas envoyée, pour ne pas marteler le moteur avec des ordres de 2 ms.
"""
from __future__ import annotations

import math

SIDEREAL_ARCSEC_PER_S = 15.041      # vitesse sidérale, à 1x
MIN_PULSE_MS = 10.0
MAX_PULSE_MS = 500.0
DEADBAND_MS = 5.0


class MountUnavailable(RuntimeError):
    """La monture n'a pas pu être ouverte ou ne sait pas faire de pulse guide."""


class MountLink:
    """Monture réelle + conversion pixels -> impulsions.

    guide_rate_arcsec_s : cadence de guidage configurée côté monture (1x sidéral par défaut).
    signs               : (signe axe AD, signe axe Dec). À calibrer sur le terrain.
    camera_angle_deg    : rotation caméra/monture, pour tourner (x, y) vers (AD, Dec).
    enabled             : False pour calculer sans rien envoyer (mode « Loop »).
    """

    def __init__(self, servers=None, *, guide_rate_arcsec_s=SIDEREAL_ARCSEC_PER_S,
                 signs=(-1.0, 1.0), camera_angle_deg=None, enabled=True,
                 min_ms=MIN_PULSE_MS, max_ms=MAX_PULSE_MS, deadband_ms=DEADBAND_MS):
        self.servers = servers
        self.guide_rate = float(guide_rate_arcsec_s)
        self.signs = signs
        self.camera_angle_deg = camera_angle_deg
        self.enabled = enabled
        self.min_ms, self.max_ms, self.deadband_ms = min_ms, max_ms, deadband_ms
        self.connected = False
        self._devices = None
        self._mount = None
        self._directions = None
        self.sent_count = 0
        self.last_error = None

    # ------------------------------------------------------------------ connexion
    def connect(self) -> bool:
        from devices_bridge import devices_module
        module = devices_module()
        self._directions = module.GuideDirection
        try:
            self._devices = module.Devices(servers=self.servers)
            found = self._devices.list_devices(module.DeviceKind.MOUNT)
            if not found:
                raise MountUnavailable("aucune monture trouvée sur les serveurs ASCOM")
            self._mount = self._devices.mount(found[0].id)
            self._mount.connect()
            info = self._mount.info()
            if not getattr(info, "can_pulse_guide", False):
                raise MountUnavailable("cette monture ne déclare pas le pulse guide")
            self.connected = True
            return True
        except MountUnavailable:
            raise
        except Exception as error:
            raise MountUnavailable(f"monture : {error}") from error

    def close(self):
        try:
            if self._mount is not None:
                self._mount.disconnect()
        except Exception:
            pass
        try:
            if self._devices is not None:
                self._devices.close()
        except Exception:
            pass
        self._mount, self._devices, self.connected = None, None, False

    # ------------------------------------------------------------------ conversion
    def to_pulses(self, correction_px, plate_scale=1.1) -> dict:
        """Correction (px capteur) -> durées d'impulsion (ms) sur AD et Dec, sans envoyer."""
        x, y = float(correction_px[0]), float(correction_px[1])
        angle = math.radians(self.camera_angle_deg) if self.camera_angle_deg is not None else 0.0
        ra_px = x * math.cos(angle) - y * math.sin(angle)
        dec_px = x * math.sin(angle) + y * math.cos(angle)
        ra_arcsec = self.signs[0] * ra_px * plate_scale
        dec_arcsec = self.signs[1] * dec_px * plate_scale
        rate = self.guide_rate if self.guide_rate > 0 else SIDEREAL_ARCSEC_PER_S
        return {"ra_ms": abs(ra_arcsec) / rate * 1000.0,
                "dec_ms": abs(dec_arcsec) / rate * 1000.0,
                "ra_east": ra_arcsec > 0, "dec_north": dec_arcsec > 0,
                "ra_arcsec": ra_arcsec, "dec_arcsec": dec_arcsec}

    def apply(self, correction_px, plate_scale=1.1):
        """Envoie la correction à la monture. Renvoie un résumé, ou None si rien n'est envoyé."""
        if not self.enabled:
            return None
        if not self.connected or self._mount is None:
            raise MountUnavailable("monture non connectée")
        pulses = self.to_pulses(correction_px, plate_scale)
        sent = {}
        try:
            for axis, direction_pos, direction_neg in (
                    ("ra", self._directions.EAST, self._directions.WEST),
                    ("dec", self._directions.NORTH, self._directions.SOUTH)):
                ms = pulses[f"{axis}_ms"]
                if ms < self.deadband_ms:
                    continue
                ms = min(max(ms, self.min_ms), self.max_ms)
                direction = direction_pos if pulses[f"{axis}_east" if axis == "ra"
                                                   else f"{axis}_north"] else direction_neg
                self._mount.pulse_guide(direction, ms)
                sent[f"{axis}_ms"] = round(ms, 1)
                sent[f"{axis}_dir"] = direction.value
            self.sent_count += 1
            self.last_error = None
            return sent or None
        except Exception as error:                   # monture qui tombe : on signale, on ne tue pas la boucle
            self.last_error = str(error)
            return {"error": self.last_error}
