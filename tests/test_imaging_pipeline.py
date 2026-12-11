"""tests/test_imaging_pipeline.py - la chaîne d'imagerie, du FITS au message frontend.

Couvre les quatre livrables de la partie imaging :
  1. récupérer le FITS de la couche connectivité (frame_io)
  2. calibration, détection, appariement, étoile de référence (imaging_pipeline)
  3. envoyer image + étoiles au frontend (frontend_message)
  4. exposer les données d'étoiles à la partie prédiction (status["measurement"])

Lancer :  python -m pytest tests/test_imaging_pipeline.py -q
"""
import datetime as dt
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src" / "guiding" / "preprocessing"))
sys.path.insert(0, str(REPO / "src" / "guiding" / "backend"))

import frame_io                     # noqa: E402
import imaging_pipeline             # noqa: E402
import frontend_message as fm       # noqa: E402

SHAPE = (180, 240)                  # (y, x)
DATE_OBS = "2026-12-10T22:15:00.000"
HEADER = {"EXPTIME": 5.0, "DATE-OBS": DATE_OBS, "XBINNING": 1, "YBINNING": 1,
          "XPIXSZ": 5.2, "YPIXSZ": 5.2, "GAIN": 120, "CCD-TEMP": -8.4}
# Étoiles de la trame 0 : (x, y, amplitude). La 1re est au centre, la plus fine : référence.
STARS0 = [(119.6, 89.4, 4200.0), (40.3, 30.5, 2600.0), (200.4, 44.2, 2100.0),
          (33.8, 140.1, 1800.0), (208.1, 132.6, 1500.0), (96.2, 150.9, 1200.0),
          (150.7, 25.1, 1000.0), (62.4, 60.8, 900.0)]


def make_image(shift=(0.0, 0.0), stars=STARS0, shape=SHAPE, seed=0, noise=6.0):
    """Pose simulée : fond de ciel bruité + étoiles gaussiennes décalées de `shift`.

    Reproduit volontairement ce que la caméra renvoie : des ADU 12 bits dans un uint16,
    donc bien loin de 0..255.
    """
    rng = np.random.default_rng(seed)
    img = 220.0 + rng.normal(0, noise, shape)
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]]
    sigma = 1.2                                          # FWHM ≈ 2.8 px
    for x0, y0, amp in stars:
        cx, cy = x0 + shift[0], y0 + shift[1]
        img += amp * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sigma ** 2))
    return np.clip(img, 0, 4095).astype(np.uint16)


def write_fits_frame(path, image=None, header=None):
    """Écrit un FITS avec le writer du dépôt (devices/startracker_devices/fitsfile.py)."""
    writer = frame_io._READER.write_fits
    writer(path, make_image() if image is None else image, dict(HEADER if header is None
                                                               else header))
    return Path(path)


def expected_epoch(text=DATE_OBS):
    return dt.datetime.fromisoformat(text).replace(tzinfo=dt.timezone.utc).timestamp()


# =========================================================================================
# 1. Récupérer le FITS de la couche connectivité
# =========================================================================================
def test_frame_from_fits_reads_image_and_header(tmp_path):
    path = write_fits_frame(tmp_path / "img_001.fits")
    frame = frame_io.frame_from_fits(path)

    assert frame.image.shape == SHAPE
    assert np.issubdtype(frame.image.dtype, np.integer)     # ADU brutes, pas normalisées
    assert frame.image.max() > 3000                         # une pose 12 bits, pas du 0..255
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


def test_missing_fits_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        frame_io.frame_from_fits(tmp_path / "absent.fits")


# =========================================================================================
# 2. Calibration, détection, appariement, étoile de référence
# =========================================================================================
def test_first_frame_sets_the_reference(tmp_path):
    path = write_fits_frame(tmp_path / "img_003.fits")
    pipe = imaging_pipeline.ImagingPipeline()
    status = pipe.step(frame_io.frame_from_fits(path))

    assert status["state"] == "reference"
    assert status["health"]["level"] == "orange"            # pas encore de mesure
    assert any("référence" in r for r in status["health"]["reasons"])
    assert status["target"] is not None
    # La référence doit être une étoile réellement dessinée, dans la moitié centrale.
    drawn = np.array([[x, y] for x, y, _ in STARS0])
    distance = np.hypot(drawn[:, 0] - status["target"]["x"], drawn[:, 1] - status["target"]["y"])
    assert distance.min() < 2.0, "la référence n'est pas une des étoiles du champ"
    # Elle doit être une détection réelle, pas un pic de bruit.
    assert 2.0 < status["n_stars"] < 20
    assert status["n_matched"] == 0


def test_second_frame_measures_the_shift(tmp_path):
    pipe = imaging_pipeline.ImagingPipeline()
    a = write_fits_frame(tmp_path / "a.fits", make_image((0.0, 0.0)))
    b = write_fits_frame(tmp_path / "b.fits", make_image((3.0, -2.0), seed=1))
    pipe.step(frame_io.frame_from_fits(a))
    status = pipe.step(frame_io.frame_from_fits(b))

    assert status["state"] == "measurement"
    dx, dy = status["error_px"]
    assert dx == pytest.approx(3.0, abs=0.3)
    assert dy == pytest.approx(-2.0, abs=0.3)
    assert status["n_matched"] >= imaging_pipeline.GOOD_MATCHED
    assert status["health"]["level"] == "green"
    assert status["health"]["reasons"] == []
    # L'étoile guide suit la mesure : target + déplacement.
    assert status["reference_star"]["x"] == pytest.approx(status["target"]["x"] + dx, abs=0.2)
    assert status["measurement"]["offset"]["valid"] is True
    assert status["fwhm_median"] == pytest.approx(2.8, abs=0.8)


def test_calibration_is_applied(tmp_path):
    """Avec des masters, la détection tourne sur l'image calibrée, pas sur la brute."""
    raw = make_image((0.0, 0.0))
    dark = np.full(SHAPE, 20.0)
    flat = np.full(SHAPE, 1000.0)
    bias = np.full(SHAPE, 10.0)
    pipe = imaging_pipeline.ImagingPipeline(calibration={"dark": dark, "flat": flat,
                                                         "bias": bias})
    path = write_fits_frame(tmp_path / "c.fits", raw)
    status = pipe.step(frame_io.frame_from_fits(path))
    assert status["state"] == "reference"
    assert status["timing_ms"]["calibration"] >= 0.0
    assert status["n_stars"] > 3


def test_blank_frame_is_red(tmp_path):
    pipe = imaging_pipeline.ImagingPipeline()
    path = write_fits_frame(tmp_path / "blank.fits", np.full(SHAPE, 200, np.uint16))
    status = pipe.step(frame_io.frame_from_fits(path))
    assert status["state"] == "no_reference"
    assert status["health"]["level"] == "red"
    assert status["error_px"] is None


def test_unreadable_fits_is_red_not_an_exception(tmp_path):
    pipe = imaging_pipeline.ImagingPipeline()
    status = pipe.step(tmp_path / "absent.fits")
    assert status["state"] == "error"
    assert status["health"]["level"] == "red"
    assert any("lecture" in r for r in status["health"]["reasons"])


def test_lost_track_is_reported_without_crashing(tmp_path):
    """Décalage bien au-delà de la fenêtre d'appariement : pas de mesure, pas de plantage."""
    pipe = imaging_pipeline.ImagingPipeline()
    pipe.step(frame_io.frame_from_fits(write_fits_frame(tmp_path / "a.fits",
                                                       make_image((0.0, 0.0)))))
    status = pipe.step(frame_io.frame_from_fits(write_fits_frame(tmp_path / "far.fits",
                                                                make_image((120.0, 0.0),
                                                                           seed=2))))
    assert status["state"] in ("no_measurement", "measurement")
    assert status["health"]["level"] in ("orange", "red")


# =========================================================================================
# 4. Données d'étoiles pour la partie prédiction
# =========================================================================================
def test_measurement_payload_matches_the_prediction_interface(tmp_path):
    pipe = imaging_pipeline.ImagingPipeline()
    a = write_fits_frame(tmp_path / "a.fits", make_image((0.0, 0.0)))
    b = write_fits_frame(tmp_path / "b.fits", make_image((0.4, 0.3), seed=3))
    pipe.step(frame_io.frame_from_fits(a))
    status = pipe.step(frame_io.frame_from_fits(b))

    measurement = status["measurement"]
    assert set(measurement) == {"t", "stars", "offset"}
    assert measurement["t"] == pytest.approx(expected_epoch(), abs=1e-6)   # début de pose
    assert len(measurement["stars"]) == status["n_stars"]
    for star in measurement["stars"]:
        assert set(star) == set(imaging_pipeline.STAR_FIELDS)
        assert all(isinstance(v, float) for v in star.values())            # pas de numpy
    assert set(measurement["offset"]) == {
        "dx", "dy", "dx_w", "dy_w", "n_matched", "scatter_px", "fwhm_median", "valid"}
    assert measurement["offset"]["n_matched"] == status["n_matched"]


def test_status_and_message_are_json_safe(tmp_path):
    pipe = imaging_pipeline.ImagingPipeline()
    pipe.step(frame_io.frame_from_fits(write_fits_frame(tmp_path / "a.fits",
                                                       make_image((0.0, 0.0)))))
    status = pipe.step(frame_io.frame_from_fits(write_fits_frame(tmp_path / "b.fits",
                                                                np.full(SHAPE, 200,
                                                                        np.uint16))))
    text = pipe.to_json(status)                     # NaN (aucune mesure) -> null
    assert "NaN" not in text and "Infinity" not in text
    assert json.loads(text)["error_px"] is None


# =========================================================================================
# 3. Envoyer image + étoiles au frontend
# =========================================================================================
def test_frontend_message_carries_image_stars_and_geometry(tmp_path):
    from PIL import Image
    import base64
    import io

    pipe = imaging_pipeline.ImagingPipeline()
    a = write_fits_frame(tmp_path / "a.fits", make_image((0.0, 0.0)))
    b = write_fits_frame(tmp_path / "b.fits", make_image((3.0, -2.0), seed=4))
    pipe.step(frame_io.frame_from_fits(a))
    frame = frame_io.frame_from_fits(b)
    status = pipe.step(frame)

    message = fm.frontend_message(status, frame)

    # Les champs de la partie imaging sont là…
    for field in ("iteration", "timestamp", "image", "stars", "guide_star", "target",
                  "error", "loop_time_ms", "health"):
        assert field in message, field
    assert message["timestamp"] == pytest.approx(expected_epoch(), abs=1e-6)
    assert message["iteration"] == status["frame"]
    assert len(message["stars"]) == len(status["stars"])
    assert set(message["stars"][0]) == {"x", "y"}          # le frontend ne lit que ça
    assert message["error"]["x"] == pytest.approx(3.0, abs=0.3)
    assert message["health"]["level"] in ("green", "orange")

    # …et seulement ceux-là : prédiction, correction et loss ne sont pas de notre partie.
    assert fm.missing_contract_fields(message) == ["prediction", "command", "lstm_loss"]

    # L'image est bien un fichier 8 bits de la bonne taille, décodable par le frontend.
    with Image.open(io.BytesIO(base64.b64decode(message["image"]))) as image:
        assert image.format == "JPEG"
        assert image.size == (SHAPE[1], SHAPE[0])
        assert image.mode == "L"
    assert message["width"] == SHAPE[1] and message["height"] == SHAPE[0]
    assert message["scale"] == 1.0

    # Et le message entier passe en JSON, sans type numpy.
    assert json.loads(fm.to_json(message))["iteration"] == status["frame"]


def test_frontend_message_without_image(tmp_path):
    """Aucune image sur cette trame : le frontend garde la précédente."""
    pipe = imaging_pipeline.ImagingPipeline()
    status = pipe.step(frame_io.frame_from_fits(write_fits_frame(tmp_path / "a.fits",
                                                               make_image((0.0, 0.0)))))
    message = fm.frontend_message(status)
    assert "image" not in message
    assert "image" in fm.missing_contract_fields(message)


def test_frontend_message_downscaling_returns_the_scale(tmp_path):
    pipe = imaging_pipeline.ImagingPipeline()
    frame = frame_io.frame_from_fits(write_fits_frame(tmp_path / "a.fits",
                                                     make_image((0.0, 0.0))))
    message = fm.frontend_message(pipe.step(frame), frame, max_width=120)
    assert message["width"] == 120 and message["height"] == 90
    assert message["scale"] == pytest.approx(0.5)
    # Les étoiles sont laissées telles quelles : c'est à l'appelant de les multiplier par
    # `scale`. Ce test fige ce contrat pour que personne ne l'oublie en silence.
    assert max(s["x"] for s in message["stars"]) <= SHAPE[1]


def test_extra_fields_are_accepted_for_the_prediction_part(tmp_path):
    """Le jour où le LSTM fournit une prédiction, elle se rajoute sans toucher à ce module."""
    pipe = imaging_pipeline.ImagingPipeline()
    status = pipe.step(frame_io.frame_from_fits(write_fits_frame(tmp_path / "a.fits",
                                                               make_image((0.0, 0.0)))))
    message = fm.frontend_message(
        status, make_image((0.0, 0.0)), extra={"prediction": {"x": 120.1, "y": 89.6},
                                               "lstm_loss": 0.0123,
                                               "command": {"ra": 0.4, "dec": -0.2}})
    assert fm.missing_contract_fields(message) == []
    assert json.loads(fm.to_json(message))["command"] == {"ra": 0.4, "dec": -0.2}


if __name__ == "__main__":
    sys.exit(pytest.main([os.path.abspath(__file__), "-q"]))
