"""tests/test_frontend_image.py - champ « image » du protocole frontend.

Lancer :  python -m pytest tests/test_frontend_image.py     (ou python tests/test_frontend_image.py)
"""
import base64
import io
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src", "guiding", "backend"))

from frontend_image import (                          # noqa: E402
    _png_bytes, encode_image, image_for_frontend, image_url_for_frontend,
    to_display_8bit, to_grey,
)

try:
    from PIL import Image
except ImportError:                                   # pragma: no cover
    Image = None


def dark_12bit_frame(height=48, width=64, seed=0, stars=((20.5, 31.2, 3000.0), (40.1, 12.4, 1200.0))):
    """Nuit réaliste : fond à ~200 ADU, bruit de ±30, deux étoiles, capteur 12 bits sur 16."""
    rng = np.random.default_rng(seed)
    frame = 200 + rng.normal(0, 30, (height, width))
    yy, xx = np.mgrid[0:height, 0:width]
    for cx, cy, peak in stars:
        frame += peak * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * 1.1 ** 2))
    return np.clip(frame, 0, 4095).astype(np.uint16)


def open_base64_image(payload):
    assert Image is not None, "Pillow requis pour relire l'image de contrôle"
    return Image.open(io.BytesIO(base64.b64decode(payload)))


# --------------------------------------------------------------------------- étalement
def test_12bit_frame_becomes_visible():
    """Le piège du contrat : une pose 12 bits sortie brute est quasi noire (max ~16/255)."""
    frame = dark_12bit_frame()
    grey = to_display_8bit(frame)
    assert grey.dtype == np.uint8 and grey.shape == frame.shape
    assert grey.max() >= 250, "l'étoile la plus brillante doit atteindre le blanc"
    assert np.median(grey) < 30, "le fond de ciel doit rester sombre"
    # Ce que donnerait un envoi « brut » : on le mesure pour garder la raison du stretch.
    naive = np.clip(frame / 65535.0 * 255.0, 0, 255).astype(np.uint8)
    assert naive.max() <= 20, "sans étalement la pose tiendrait dans les tout premiers niveaux"


def test_uint8_without_stretch_is_identity():
    frame = np.arange(256, dtype=np.uint8).reshape(16, 16)
    assert np.array_equal(to_display_8bit(frame, low_pct=None, high_pct=None), frame)


def test_flat_frame_gives_black_not_division_by_zero():
    grey = to_display_8bit(np.full((8, 8), 512, np.uint16))
    assert grey.shape == (8, 8) and grey.max() == 0


def test_nan_pixels_do_not_leak():
    frame = dark_12bit_frame().astype(np.float64)
    frame[0, :] = np.nan
    grey = to_display_8bit(frame)
    assert grey.dtype == np.uint8 and np.isfinite(grey).all()


def test_colour_image_is_averaged():
    rgb = np.zeros((10, 12, 3), np.uint8)
    rgb[..., 0] = 200
    assert np.array_equal(to_grey(rgb), np.full((10, 12), 200 / 3))


def test_wrong_shape_is_refused():
    for bad in (np.zeros((5,)), np.zeros((4, 5, 2)), np.zeros((0, 0))):
        try:
            to_grey(bad)
        except ValueError:
            continue
        raise AssertionError(f"forme {bad.shape} acceptée à tort")


# --------------------------------------------------------------------------- encodage
def test_jpeg_payload_is_a_valid_image_of_the_same_size():
    frame = dark_12bit_frame()
    fields = image_for_frontend(frame, quality=90)
    assert set(fields) == {"image", "width", "height", "scale"}
    assert (fields["width"], fields["height"]) == (frame.shape[1], frame.shape[0])
    assert fields["scale"] == 1.0
    with open_base64_image(fields["image"]) as image:
        assert image.format == "JPEG" and image.size == (frame.shape[1], frame.shape[0])
        assert image.mode == "L", "8 bits par pixel, un seul canal"


def test_png_payload_roundtrip_is_lossless():
    grey = to_display_8bit(dark_12bit_frame())
    payload = encode_image(grey, fmt="png")
    with open_base64_image(payload) as image:
        assert image.format == "PNG" and image.mode == "L"
        assert np.array_equal(np.asarray(image), grey)


def test_pure_python_png_writer():
    grey = np.array([[0, 255], [128, 7]], np.uint8)
    with open_base64_image(base64.b64encode(_png_bytes(grey)).decode("ascii")) as image:
        assert np.array_equal(np.asarray(image), grey)


def test_shrink_returns_the_coordinate_factor():
    frame = dark_12bit_frame(height=60, width=120)
    fields = image_for_frontend(frame, max_width=40)
    assert fields["width"] == 40 and fields["height"] == 20
    assert abs(fields["scale"] - 40 / 120) < 1e-9
    with open_base64_image(fields["image"]) as image:
        assert image.size == (40, 20)


def test_message_fragment_is_plain_json():
    """json.dumps doit passer : aucun numpy dans le message (piège signalé par le contrat)."""
    frame = dark_12bit_frame()
    message = {"iteration": 7, "timestamp": 1794561780.52, "stars": [{"x": 31.2, "y": 20.5}]}
    message.update(image_for_frontend(frame))
    text = json.dumps(message)                      # lèverait TypeError sur un numpy.float32
    assert json.loads(text)["image"] == message["image"]


def test_url_variant_writes_a_real_file(tmp_path=None):
    import tempfile
    directory = tmp_path or tempfile.mkdtemp()
    path = os.path.join(str(directory), "frame.jpg")
    fields = image_url_for_frontend(dark_12bit_frame(), path)
    assert os.path.getsize(path) > 100
    with open(path, "rb") as handle:
        assert handle.read(2) == b"\xff\xd8", "signature JPEG"
    assert fields["image_url"] == path and "image" not in fields


def test_bad_format_is_refused():
    grey = np.zeros((4, 4), np.uint8)
    try:
        encode_image(grey, fmt="bmp")
    except ValueError:
        return
    raise AssertionError("format inconnu accepté")


if __name__ == "__main__":
    failures = 0
    for name, function in sorted(globals().items()):
        if name.startswith("test_") and callable(function):
            try:
                function()
                print(f"ok   {name}")
            except Exception as error:
                failures += 1
                print(f"FAIL {name}: {error}")
    print(f"\n{failures} échec(s)")
    sys.exit(1 if failures else 0)
