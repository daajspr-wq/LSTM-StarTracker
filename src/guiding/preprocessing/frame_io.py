"""frame_io.py - la porte d'entrée : FITS de la caméra -> tableau numpy exploitable.

Premier maillon de la partie imaging. La couche connectivité (`devices/`) écrit un FITS par
pose et renvoie un `ExposureResult(fits_path, width_px, height_px, start_time, exposure_s,
temperature_c)`. Ce module le relit et rend un `CameraFrame` : l'image, plus les métadonnées
d'en-tête dont le reste de la chaîne a besoin.

    from frame_io import frame_from_exposure, frame_from_fits

    res = camera.expose(5.0, "data/lights")        # devices/
    frame = frame_from_exposure(res)               # -> CameraFrame
    status = pipeline.step(frame.image)            # GuidingPipeline (pipeline/)

Pourquoi pas `preprocessing.load_fits` : il exige astropy, absent des postes et explicitement
évité côté `devices/` (dépendances compilées bloquées par Smart App Control). Le dépôt a déjà
un lecteur FITS pur Python (`devices/startracker_devices/fitsfile.py`, gère BITPIX et le
BZERO=32768 du uint16). On le réutilise tel quel, par son chemin de fichier : importer le
paquet `startracker_devices` déclencherait `__init__.py` -> `devices.py` -> `alpaca`, une
dépendance dont la partie imaging n'a pas besoin.
"""
from __future__ import annotations

import datetime as dt
import importlib.util
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


# ======================================================================================
# Le lecteur FITS du dépôt, chargé sans passer par le paquet (donc sans alpaca)
# ======================================================================================
def _load_repo_reader():
    """Charge devices/startracker_devices/fitsfile.py par son chemin. None si introuvable."""
    repo = Path(__file__).resolve().parents[3]
    target = repo / "devices" / "startracker_devices" / "fitsfile.py"
    if not target.is_file():
        return None
    spec = importlib.util.spec_from_file_location("_startracker_fitsfile", target)
    if spec is None or spec.loader is None:              # source illisible (dépôt incomplet)
        return None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_READER = _load_repo_reader()

__all__ = ["CameraFrame", "frame_from_fits", "frame_from_exposure", "read_fits_image",
           "read_fits", "MissingReader"]


class MissingReader(RuntimeError):
    """Le lecteur FITS du dépôt est introuvable (dépôt incomplet)."""


def _require_reader():
    if _READER is None:
        raise MissingReader(
            "lecteur FITS introuvable : devices/startracker_devices/fitsfile.py est absent du dépôt")


# Valeurs de repli quand l'en-tête ne les porte pas (OmniSim et certaines caméras).
DEFAULT_SATURATION = 65535.0


def _parse_date_obs(text: Any) -> float | None:
    """DATE-OBS (« AAAA-MM-JJThh:mm:ss[.fff] », UTC) -> secondes Unix. None si illisible."""
    if not isinstance(text, str) or len(text) < 19:
        return None
    try:
        stamp = dt.datetime.fromisoformat(text.replace("Z", ""))
    except ValueError:
        return None
    if stamp.tzinfo is None:
        stamp = stamp.replace(tzinfo=dt.timezone.utc)          # le FITS est toujours en UTC
    return stamp.timestamp()


@dataclass
class CameraFrame:
    """Une pose, telle que la caméra l'a produite, avec l'en-tête utile en aval.

    image        : (y, x) ADU, dans le dtype du fichier (uint16 pour une caméra 12/16 bits).
                   L'ordre est celui de numpy et du FITS : frame[y, x], origine en haut à gauche.
    start_unix   : début de pose en secondes Unix (DATE-OBS). C'est l'horodatage à mettre dans
                   le message frontend et dans la mesure attendue par la partie prédiction
                   (le début de pose, pas la fin du traitement).
    exposure_s   : EXPTIME, en secondes.
    pixscale_arcsec : XPIXSZ converti en secondes d'arc par pixel (binning déjà inclus par
                   devices/). None si l'en-tête ne le donne pas.
    """

    image: np.ndarray
    path: Path | None = None
    start_unix: float | None = None
    exposure_s: float | None = None
    xbinning: int = 1
    ybinning: int = 1
    pixscale_arcsec: float | None = None     # None = inconnue, pas 0 ni une valeur inventée
    saturation_adu: float = DEFAULT_SATURATION
    gain: float | None = None
    temperature_c: float | None = None
    header: dict = field(default_factory=dict)

    @property
    def shape(self) -> tuple[int, int]:
        return self.image.shape

    @property
    def binning(self) -> int:
        """Facteur d'échelle entre pixels capteur et pixels image (1 si non biné)."""
        return max(1, int(self.xbinning), int(self.ybinning))


def _frame_from_header(image: np.ndarray, header: dict, path: Path | None) -> CameraFrame:
    xbin = int(header.get("XBINNING", 1) or 1)
    ybin = int(header.get("YBINNING", 1) or 1)
    pix = header.get("XPIXSZ")
    return CameraFrame(
        image=np.asarray(image),
        path=path,
        start_unix=_parse_date_obs(header.get("DATE-OBS")),
        exposure_s=float(header["EXPTIME"]) if "EXPTIME" in header else None,
        xbinning=xbin,
        ybinning=ybin,
        pixscale_arcsec=float(pix) if isinstance(pix, (int, float)) else None,
        gain=float(header["GAIN"]) if isinstance(header.get("GAIN"), (int, float)) else None,
        temperature_c=(float(header["CCD-TEMP"])
                       if isinstance(header.get("CCD-TEMP"), (int, float)) else None),
        header=dict(header),
    )


def read_fits_image(path) -> tuple[np.ndarray, dict]:
    """Lit un FITS -> (image (y, x), en-tête). Sans astropy, sans paquet startracker_devices."""
    _require_reader()
    return _READER.read_fits(path)


read_fits = read_fits_image


def frame_from_fits(path) -> CameraFrame:
    """FITS sur disque -> CameraFrame.

    Lève FileNotFoundError si le fichier n'existe pas, ValueError si le FITS est illisible
    (en-tête sans END, BITPIX inconnu) : ces erreurs remontent telles quelles jusqu'au point
    d'appel, où elles deviennent un feu rouge côté backend.
    """
    path = Path(path)
    image, header = read_fits_image(path)
    return _frame_from_header(image, header, path.resolve())


def frame_from_exposure(result) -> CameraFrame:
    """`ExposureResult` de devices/ -> CameraFrame.

    Accepte aussi un chemin ou un tableau nu, pour ne pas bloquer le développement sans
    caméra : `frame_from_exposure("data/lights/img_001.fits")`.
    """
    if isinstance(result, (str, Path)):
        return frame_from_fits(result)
    if isinstance(result, np.ndarray):
        return CameraFrame(image=result)
    path = getattr(result, "fits_path", None)
    if path is None:
        raise TypeError(f"objet non reconnu pour une pose : {type(result).__name__} "
                        "(attendu ExposureResult, chemin ou tableau numpy)")
    frame = frame_from_fits(path)
    # Le FITS fait foi ; on complète avec ce que devices/ sait déjà, s'il manque.
    if frame.start_unix is None and getattr(result, "start_time", None) is not None:
        start = result.start_time
        frame.start_unix = (start.replace(tzinfo=dt.timezone.utc).timestamp()
                            if start.tzinfo is None else start.timestamp())
    if frame.exposure_s is None:
        frame.exposure_s = getattr(result, "exposure_s", None)
    if frame.temperature_c is None:
        frame.temperature_c = getattr(result, "temperature_c", None)
    return frame
