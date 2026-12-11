"""tests/test_frame_io.py - la porte d'entrée des poses FITS (preprocessing/frame_io.py).

Lancer :  python -m pytest tests/test_frame_io.py -q
"""
import datetime as dt
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src" / "guiding" / "preprocessing"))

import frame_io                    # noqa: E402

SHAPE = (180, 240)                 # (y, x)
DATE_OBS = "2026-12-10T22:15:00.000"
HEADER = {"EXPTIME": 5.0, "DATE-OBS": DATE_OBS, "XBINNING": 1, "YBINNING": 1,
          "XPIXSZ": 5.2, "YPIXSZ": 5.2, "GAIN": 120, "CCD-TEMP": -8.4}


def make_image(shape=SHAPE, seed=0, peak=3000):
    """Pose simulée : fond de ciel bruité + quelques étoiles, en ADU 12 bits dans un uint16."""
    rng = np.random.default_rng(seed)
    img = 220.0 + rng.normal(0, 6, shape)
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]]
    for x0, y0 in ((60.3, 90.4), (180.2, 40.1), (120.0, 140.7)):
        img += peak * np.exp(-((xx - x0) ** 2 + (yy - y0) ** 2) / (2 * 1.2 ** 2))
    return np.clip(img, 0, 4095).astype(np.uint16)


def write_fits_frame(path, image=None, header=None):
    """Écrit un FITS avec le writer du dépôt (devices/startracker_devices/fitsfile.py)."""
    writer = frame_io._READER.write_fits
    writer(path, make_image() if image is None else image,
           dict(HEADER if header is None else header))
    return Path(path)


def expected_epoch(text=DATE_OBS):
    return dt.datetime.fromisoformat(text).replace(tzinfo=dt.timezone.utc).timestamp()


def test_frame_from_fits_reads_image_and_header(tmp_path):
    path = write_fits_frame(tmp_path / "img_001.fits")
    frame = frame_io.frame_from_fits(path)

    assert frame.image.shape == SHAPE
    assert np.issubdtype(frame.image.dtype, np.integer)     # ADU brutes, pas normalisées
    assert frame.image.max() > 2000                         # une pose 12 bits, pas du 0..255
    assert frame.exposure_s == 5.0
    assert frame.pixscale_arcsec == 5.2
    assert frame.binning == 1
    assert frame.gain == 120
    assert frame.temperature_c == -8.4
    assert frame.start_unix == pytest.approx(expected_epoch(), abs=1e-6)


def test_frame_from_exposure_accepts_devices_result(tmp_path):
    """L'objet que renvoie Camera.expose() n'a que fits_path : c'est ce chemin qui compte."""
    path = write_fits_frame(tmp_path / "img_002.fits")

    class ExposureResult:                     # sosie de devices.types.ExposureResult
        fits_path = path
        width_px, height_px = SHAPE[1], SHAPE[0]
        start_time = dt.datetime(2026, 12, 10, 22, 15, 0)
        exposure_s = 5.0
        temperature_c = -8.4

    frame = frame_io.frame_from_exposure(ExposureResult())
    assert frame.image.shape == SHAPE
    assert frame.start_unix == pytest.approx(expected_epoch(), abs=1e-6)
    assert frame.path == path.resolve()


def test_binning_is_reported(tmp_path):
    header = dict(HEADER, XBINNING=2, YBINNING=2)
    frame = frame_io.frame_from_fits(write_fits_frame(tmp_path / "binned.fits", header=header))
    assert frame.binning == 2


def test_missing_fits_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        frame_io.frame_from_fits(tmp_path / "absent.fits")


def test_unreadable_file_raises_value_error(tmp_path):
    path = tmp_path / "broken.fits"
    path.write_bytes(b"not a fits file at all")
    with pytest.raises(ValueError):
        frame_io.frame_from_fits(path)
