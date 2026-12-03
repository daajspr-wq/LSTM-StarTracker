"""Garde-fous de sécurité du test terrain : jamais de cible près du Soleil ni trop basse."""
import datetime as dt
import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import field_test  # noqa: E402
from startracker_devices import Coordinates, Epoch  # noqa: E402
from startracker_devices.coords import (altitude_deg, local_sidereal_time, separation_deg,  # noqa: E402
                                        sun_position)


def test_sun_position_at_solstices():
    june = sun_position(dt.datetime(2026, 6, 21, 12, tzinfo=dt.timezone.utc))
    dec_ = sun_position(dt.datetime(2026, 12, 21, 12, tzinfo=dt.timezone.utc))
    assert june.dec_degrees == pytest.approx(23.44, abs=0.05) and june.ra_hours == pytest.approx(6.0, abs=0.1)
    assert dec_.dec_degrees == pytest.approx(-23.44, abs=0.05) and dec_.ra_hours == pytest.approx(18.0, abs=0.1)


def test_targets_always_far_from_sun_and_high():
    random.seed(5)
    for _ in range(300):
        when = dt.datetime(2026, 1, 1, tzinfo=dt.timezone.utc) + dt.timedelta(minutes=random.uniform(0, 525600))
        lat, lon = random.uniform(-60, 60), random.uniform(-180, 180)
        lst = local_sidereal_time(lon, when)
        sun = sun_position(when)
        here = Coordinates(random.uniform(0, 24), random.uniform(-89, 89), Epoch.JNOW)
        for t in field_test.pick_targets(here, lat, lst, sun, min_alt=25, margin=45):
            assert separation_deg(t, sun) >= 50
            assert altitude_deg(t, lat, lst) >= 35
