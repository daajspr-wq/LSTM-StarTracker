"""Tests de la conversion de coordonnées et des fichiers FITS.

Les comparaisons avec astropy sont sautées si astropy n'est pas installé
(par exemple sur un PC où Windows le bloque) : installer l'extra « check » pour les lancer.
"""
import datetime as dt
import math
import random

import numpy as np
import pytest

from startracker_devices import Coordinates, Epoch, convert_coordinates, read_fits, write_fits


def test_conversion_roundtrip_and_magnitude():
    when = dt.datetime(2026, 11, 27, 20, 0, tzinfo=dt.timezone.utc)
    m81 = Coordinates(9.9259, 69.0653, Epoch.J2000)
    jnow = convert_coordinates(m81, Epoch.JNOW, when)
    shift = math.hypot((jnow.ra_hours - m81.ra_hours) * 15 * math.cos(math.radians(69)),
                       jnow.dec_degrees - m81.dec_degrees)
    assert 0.2 < shift < 0.6                       # ~27 ans de précession : quelques dixièmes de degré
    back = convert_coordinates(jnow, Epoch.J2000, when)
    assert back.ra_hours == pytest.approx(m81.ra_hours, abs=1e-8)
    assert back.dec_degrees == pytest.approx(m81.dec_degrees, abs=1e-7)
    assert convert_coordinates(m81, Epoch.J2000) is m81


def test_conversion_matches_astropy():
    ap = pytest.importorskip("astropy.coordinates")
    from astropy.time import Time
    import astropy.units as u
    random.seed(0)
    worst = 0.0
    for _ in range(100):
        when = dt.datetime(2020, 1, 1, tzinfo=dt.timezone.utc) + dt.timedelta(days=random.uniform(0, 3650))
        ra = random.uniform(0, 24)
        dec = math.degrees(math.asin(random.uniform(-0.999, 0.999)))
        mine = convert_coordinates(Coordinates(ra, dec, Epoch.J2000), Epoch.JNOW, when)
        frame = ap.TETE(obstime=Time(when))
        ref = ap.SkyCoord(ra * u.hourangle, dec * u.deg, frame=ap.ICRS()).transform_to(frame)
        got = ap.SkyCoord(mine.ra_hours * u.hourangle, mine.dec_degrees * u.deg, frame=frame)
        worst = max(worst, got.separation(ref).arcsec)
    assert worst < 2.0, f"écart max {worst:.2f} arcsec"


@pytest.mark.parametrize("data", [
    np.arange(12, dtype=np.uint16).reshape(3, 4) * 5000,
    np.array([[-5, 7], [2 ** 20, -(2 ** 20)]], dtype=np.int32),
    np.linspace(-1, 1, 24).reshape(2, 3, 4),
])
def test_fits_roundtrip(tmp_path, data):
    path = write_fits(tmp_path / "a.fits", data, {"OBJECT": ("M81", "cible"), "EXPTIME": 2.5,
                                                   "FLAG": True, "NOTE": "l'essai"})
    out, hdr = read_fits(path)
    assert out.shape == data.shape and np.array_equal(out, data)
    assert (hdr["OBJECT"], hdr["EXPTIME"], hdr["FLAG"], hdr["NOTE"]) == ("M81", 2.5, True, "l'essai")
    assert path.stat().st_size % 2880 == 0
    with pytest.raises(FileExistsError):
        write_fits(path, data)


def test_fits_readable_by_astropy(tmp_path):
    fits = pytest.importorskip("astropy.io.fits")
    data = (np.arange(60, dtype=np.uint16).reshape(6, 10) * 1000)
    path = write_fits(tmp_path / "b.fits", data, {"OBJECT": "M81", "DATE-OBS": "2026-11-27T20:00:00.000"})
    with fits.open(path) as hdul:
        assert np.array_equal(hdul[0].data, data)
        assert hdul[0].header["OBJECT"] == "M81" and hdul[0].header["NAXIS1"] == 10


def test_fits_rejects_bad_keys(tmp_path):
    with pytest.raises(ValueError):
        write_fits(tmp_path / "c.fits", np.zeros((2, 2), np.uint16), {"OBSERVATEUR": "Alex"})
