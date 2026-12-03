"""Conversion J2000 <-> JNow, en Python pur (sans astropy).

Les catalogues donnent des coordonnées J2000, alors que la plupart des montures
travaillent en coordonnées « du jour » (JNow, ce qu'ASCOM appelle topocentriques).
L'écart dépasse 0,3° aujourd'hui : il faut convertir avant chaque pointage.

Modèle (formules de J. Meeus, « Astronomical Algorithms ») :
  précession IAU 1976, nutation (4 termes principaux), aberration annuelle.
Précision : quelques secondes d'arc par rapport au repère apparent TETE d'astropy
(vérifié par tests/test_coords.py), bien en dessous de la précision de pointage
d'une monture amateur. Pas de module compilé : rien que Windows puisse bloquer.
"""
from __future__ import annotations

import datetime as dt
import math
from typing import Optional

from .types import Coordinates, Epoch

ARCSEC = math.pi / (180.0 * 3600.0)
TT_MINUS_UTC_S = 69.184          # 32,184 s + 37 secondes intercalaires (depuis 2017)
KAPPA = 20.49552 * ARCSEC        # constante d'aberration


# ── outils vectoriels (listes de 3 flottants, matrices 3x3) ──

def _rx(a):
    c, s = math.cos(a), math.sin(a)
    return [[1, 0, 0], [0, c, s], [0, -s, c]]


def _ry(a):
    c, s = math.cos(a), math.sin(a)
    return [[c, 0, -s], [0, 1, 0], [s, 0, c]]


def _rz(a):
    c, s = math.cos(a), math.sin(a)
    return [[c, s, 0], [-s, c, 0], [0, 0, 1]]


def _mul(a, b):
    return [[sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3)] for i in range(3)]


def _apply(m, v):
    return [sum(m[i][k] * v[k] for k in range(3)) for i in range(3)]


def _transpose(m):
    return [[m[j][i] for j in range(3)] for i in range(3)]


def _unit(v):
    n = math.sqrt(sum(x * x for x in v))
    return [x / n for x in v]


def _to_vec(ra_h: float, dec_deg: float):
    a, d = math.radians(ra_h * 15.0), math.radians(dec_deg)
    return [math.cos(d) * math.cos(a), math.cos(d) * math.sin(a), math.sin(d)]


def _from_vec(v):
    x, y, z = _unit(v)
    return (math.degrees(math.atan2(y, x)) / 15.0) % 24.0, math.degrees(math.asin(max(-1.0, min(1.0, z))))


# ── modèle astronomique ──

def _centuries_tt(when: dt.datetime) -> float:
    if when.tzinfo is None:
        when = when.replace(tzinfo=dt.timezone.utc)
    jd_utc = when.timestamp() / 86400.0 + 2440587.5
    return (jd_utc + TT_MINUS_UTC_S / 86400.0 - 2451545.0) / 36525.0


def _matrix_and_velocity(t: float):
    """Matrice J2000 -> vrai équateur et équinoxe de la date, et vitesse de la Terre (en unités de c)."""
    # Précession (Meeus 21.2)
    zeta = (2306.2181 * t + 0.30188 * t * t + 0.017998 * t ** 3) * ARCSEC
    z = (2306.2181 * t + 1.09468 * t * t + 0.018203 * t ** 3) * ARCSEC
    theta = (2004.3109 * t - 0.42665 * t * t - 0.041833 * t ** 3) * ARCSEC
    prec = _mul(_rz(-z), _mul(_ry(theta), _rz(-zeta)))

    # Nutation (Meeus ch. 22, termes principaux : environ 0,5")
    om = math.radians(125.04452 - 1934.136261 * t)
    ls = math.radians(280.4665 + 36000.7698 * t)
    lm = math.radians(218.3165 + 481267.8813 * t)
    dpsi = (-17.20 * math.sin(om) - 1.32 * math.sin(2 * ls) - 0.23 * math.sin(2 * lm)
            + 0.21 * math.sin(2 * om)) * ARCSEC
    deps = (9.20 * math.cos(om) + 0.57 * math.cos(2 * ls) + 0.10 * math.cos(2 * lm)
            - 0.09 * math.cos(2 * om)) * ARCSEC
    eps0 = (84381.448 - 46.8150 * t - 0.00059 * t * t + 0.001813 * t ** 3) * ARCSEC
    eps = eps0 + deps
    nut = _mul(_rx(-eps), _mul(_rz(-dpsi), _rx(eps0)))

    # Vitesse de la Terre pour l'aberration annuelle (Meeus ch. 23 et 25)
    m = math.radians(357.52911 + 35999.05029 * t)
    l0 = 280.46646 + 36000.76983 * t
    c = ((1.914602 - 0.004817 * t) * math.sin(m) + (0.019993 - 0.000101 * t) * math.sin(2 * m)
         + 0.000289 * math.sin(3 * m))
    sun = math.radians(l0 + c)                                  # longitude vraie du Soleil
    e = 0.016708634 - 0.000042037 * t
    pi_ = math.radians(102.93735 + 1.71946 * t)
    vx = KAPPA * (math.sin(sun) - e * math.sin(pi_))
    vye = -KAPPA * (math.cos(sun) - e * math.cos(pi_))          # composante dans l'écliptique
    vel = [vx, vye * math.cos(eps), vye * math.sin(eps)]
    return _mul(nut, prec), vel


def _aberrate(u, v):
    return _unit([u[i] + v[i] for i in range(3)])


def sun_position(when: Optional[dt.datetime] = None) -> Coordinates:
    """Position apparente du Soleil (JNow), précision de l'ordre de 0,01° (Meeus ch. 25).

    Sert aux garde-fous de sécurité : ne jamais pointer près du Soleil.
    """
    t = _centuries_tt(when or dt.datetime.now(dt.timezone.utc))
    m = math.radians(357.52911 + 35999.05029 * t)
    c = ((1.914602 - 0.004817 * t) * math.sin(m) + (0.019993 - 0.000101 * t) * math.sin(2 * m)
         + 0.000289 * math.sin(3 * m))
    om = math.radians(125.04 - 1934.136 * t)
    lam = math.radians(280.46646 + 36000.76983 * t + c - 0.00569 - 0.00478 * math.sin(om))
    eps = math.radians(23.439291 - 0.0130042 * t + 0.00256 * math.cos(om))
    ra = math.degrees(math.atan2(math.cos(eps) * math.sin(lam), math.cos(lam))) / 15.0 % 24.0
    dec = math.degrees(math.asin(math.sin(eps) * math.sin(lam)))
    return Coordinates(ra_hours=ra, dec_degrees=dec, epoch=Epoch.JNOW)


def local_sidereal_time(longitude_deg: float, when: Optional[dt.datetime] = None) -> float:
    """Temps sidéral local (heures), calculé avec l'horloge du PC. Précision : une seconde environ."""
    t = _centuries_tt(when or dt.datetime.now(dt.timezone.utc)) - TT_MINUS_UTC_S / 86400.0 / 36525.0
    d = t * 36525.0
    gmst = 280.46061837 + 360.98564736629 * d + 0.000387933 * t * t - t ** 3 / 38710000.0
    return ((gmst + longitude_deg) / 15.0) % 24.0


def separation_deg(a: Coordinates, b: Coordinates, when: Optional[dt.datetime] = None) -> float:
    """Distance angulaire entre deux positions, en degrés (repères convertis si besoin)."""
    if b.epoch != a.epoch:
        b = convert(b, a.epoch, when)
    u, v = _to_vec(a.ra_hours, a.dec_degrees), _to_vec(b.ra_hours, b.dec_degrees)
    return math.degrees(math.acos(max(-1.0, min(1.0, sum(x * y for x, y in zip(u, v))))))


def altitude_deg(c: Coordinates, latitude_deg: float, sidereal_time_hours: float) -> float:
    """Hauteur au-dessus de l'horizon d'une position JNow, vue d'un lieu et à un temps sidéral donnés."""
    ha = math.radians((sidereal_time_hours - c.ra_hours) * 15.0)
    lat, d = math.radians(latitude_deg), math.radians(c.dec_degrees)
    return math.degrees(math.asin(max(-1.0, min(1.0, math.sin(d) * math.sin(lat)
                                                + math.cos(d) * math.cos(lat) * math.cos(ha)))))


def convert(c: Coordinates, to: Epoch, when: Optional[dt.datetime] = None) -> Coordinates:
    """Renvoie `c` exprimé dans le repère `to`, à l'instant `when` (défaut : maintenant, UTC)."""
    if c.epoch == to:
        return c
    m, vel = _matrix_and_velocity(_centuries_tt(when or dt.datetime.now(dt.timezone.utc)))
    u = _to_vec(c.ra_hours, c.dec_degrees)
    if c.epoch == Epoch.J2000 and to == Epoch.JNOW:
        out = _aberrate(_apply(m, u), vel)
    elif c.epoch == Epoch.JNOW and to == Epoch.J2000:
        # On retire l'aberration par itérations, puis on applique la rotation inverse.
        x = u
        for _ in range(3):
            y = _aberrate(x, vel)
            x = _unit([x[i] + u[i] - y[i] for i in range(3)])
        out = _apply(_transpose(m), x)
    else:
        raise ValueError(f"conversion {c.epoch} -> {to} non gérée")
    ra, dec = _from_vec(out)
    return Coordinates(ra_hours=ra, dec_degrees=dec, epoch=to)
