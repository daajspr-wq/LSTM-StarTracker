"""devices_bridge.py - accès paresseux à la couche connectivité (`devices/`).

`devices/startracker_devices` est un paquet à part, avec ses propres exigences (`alpyca`,
`requests`) et son propre dossier. Ce module est le seul endroit qui l'importe : le reste du
backend reste utilisable sur un poste sans ASCOM, sans caméra et sans monture.
"""
from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[3]
_DEVICES_DIR = _REPO / "devices"


class DevicesUnavailable(RuntimeError):
    """Le paquet `startracker_devices` n'est pas importable (alpyca absent, dossier absent)."""


def devices_module():
    """Importe `startracker_devices` et renvoie le module, ou lève DevicesUnavailable."""
    folder = str(_DEVICES_DIR)
    if folder not in sys.path:
        sys.path.insert(0, folder)
    try:
        return importlib.import_module("startracker_devices")
    except Exception as error:                     # alpyca/requests absents, paquet incomplet
        raise DevicesUnavailable(f"couche connectivité indisponible : {error}") from error


def camera_available() -> tuple[bool, str | None]:
    """(True, None) si la couche connectivité s'importe, sinon (False, raison)."""
    try:
        devices_module()
        return True, None
    except DevicesUnavailable as error:
        return False, str(error)


def mount_present(servers=None) -> bool:
    """Une monture répond-elle sur les serveurs ASCOM ? Ne lève jamais."""
    try:
        module = devices_module()
        with module.Devices(servers=servers) as devices:
            return bool(devices.list_devices(module.DeviceKind.MOUNT))
    except Exception:
        return False


def connect_mount(servers=None):
    """Ouvre la monture et renvoie (monture, appareils) ou (None, None).

    L'appelant garde les objets pour envoyer les impulsions et pour fermer proprement.
    Ne lève jamais : sans monture, la boucle d'imagerie fonctionne quand même.
    """
    try:
        module = devices_module()
        devices = module.Devices(servers=servers)
        found = devices.list_devices(module.DeviceKind.MOUNT)
        if not found:
            devices.close()
            return None, None
        mount = devices.mount(found[0].id)
        mount.connect()
        return mount, devices
    except Exception:
        return None, None


def repo_devices_dir() -> str:
    return os.fspath(_DEVICES_DIR)
