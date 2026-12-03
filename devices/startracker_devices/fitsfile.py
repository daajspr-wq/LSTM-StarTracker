"""Lecture et écriture de fichiers FITS simples (une image), avec numpy seulement.

Remplace astropy.io.fits pour ne pas dépendre de modules compilés qu'un PC Windows
avec Smart App Control peut bloquer. Les fichiers produits sont des FITS standards,
lisibles par astropy, DS9, SIRIL, ASTAP, etc.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Union

import numpy as np

BLOCK = 2880
_RESERVED = {"SIMPLE", "BITPIX", "NAXIS", "NAXIS1", "NAXIS2", "NAXIS3", "EXTEND", "BZERO", "BSCALE", "END"}


def _value(v: Any) -> str:
    if isinstance(v, bool):
        return f"{'T' if v else 'F':>20}"
    if isinstance(v, (int, np.integer)):
        return f"{int(v):>20}"
    if isinstance(v, (float, np.floating)):
        s = f"{float(v):.15G}"
        if "." not in s and "E" not in s and "N" not in s:
            s += "."
        return f"{s:>20}"
    s = str(v).replace("'", "''")
    if len(s) > 68:
        raise ValueError(f"texte trop long pour un en-tête FITS : {s[:20]}...")
    return f"'{s:<8}'"


def _card(key: str, value: Any, comment: str = "") -> bytes:
    key = key.upper()
    if len(key) > 8 or not key.replace("-", "").replace("_", "").isalnum():
        raise ValueError(f"mot-clé FITS invalide {key!r} (8 caractères max, lettres, chiffres, - et _)")
    text = f"{key:<8}= {_value(value)}"
    if comment:
        text += f" / {comment}"
    text = text[:80]
    if not text.isascii():
        raise ValueError(f"caractères non ASCII dans l'en-tête FITS : {text!r}")
    return f"{text:<80}".encode("ascii")


def write_fits(path: Union[str, Path], data: np.ndarray, header: dict | None = None) -> Path:
    """Écrit `data` (forme (y, x) ou (plans, y, x)) dans un nouveau FITS.

    header : {MOT_CLÉ: valeur} ou {MOT_CLÉ: (valeur, commentaire)}.
    Refuse d'écraser un fichier existant.
    """
    path = Path(path)
    arr = np.asarray(data)
    if arr.ndim not in (2, 3):
        raise ValueError("image 2D ou 3D attendue")
    bzero = None
    if arr.dtype == np.uint16:
        bitpix, payload, bzero = 16, (arr.astype(np.int32) - 32768).astype(">i2"), 32768
    elif arr.dtype in (np.int16, np.uint8, np.int8):
        bitpix, payload = 16, arr.astype(">i2")
    elif np.issubdtype(arr.dtype, np.integer):
        bitpix, payload = 32, arr.astype(">i4")
    else:
        bitpix, payload = -64, arr.astype(">f8")

    cards = [_card("SIMPLE", True, "conforms to FITS standard"), _card("BITPIX", bitpix),
             _card("NAXIS", arr.ndim)]
    for i, n in enumerate(reversed(arr.shape), start=1):          # NAXIS1 = x (axe le plus rapide)
        cards.append(_card(f"NAXIS{i}", int(n)))
    if bzero is not None:
        cards += [_card("BZERO", bzero), _card("BSCALE", 1)]
    for key, val in (header or {}).items():
        if key.upper() in _RESERVED:
            continue
        v, c = val if isinstance(val, tuple) else (val, "")
        cards.append(_card(key, v, c))
    cards.append(f"{'END':<80}".encode("ascii"))
    head = b"".join(cards)
    head += b" " * (-len(head) % BLOCK)
    body = np.ascontiguousarray(payload).tobytes()
    body += b"\0" * (-len(body) % BLOCK)
    with open(path, "xb") as f:                                      # "x" : jamais d'écrasement
        f.write(head + body)
    return path.resolve()


def read_fits(path: Union[str, Path]) -> tuple[np.ndarray, dict]:
    """Lit la première image d'un FITS. Renvoie (données, {MOT_CLÉ: valeur})."""
    raw = Path(path).read_bytes()
    header: dict = {}
    pos = 0
    while True:
        card = raw[pos:pos + 80].decode("ascii")
        pos += 80
        key = card[:8].strip()
        if key == "END":
            break
        if card[8:10] == "= ":
            v = card[10:]
            if v.lstrip().startswith("'"):
                s = v.lstrip()[1:]
                end = 0
                while True:
                    end = s.find("'", end)
                    if end < 0 or s[end + 1:end + 2] != "'":
                        break
                    end += 2
                header[key] = s[:end].replace("''", "'").rstrip()
            else:
                token = v.split("/")[0].strip()
                if token in ("T", "F"):
                    header[key] = token == "T"
                else:
                    try:
                        header[key] = int(token)
                    except ValueError:
                        header[key] = float(token)
        if pos >= len(raw):
            raise ValueError("en-tête FITS sans END")
    pos += -pos % BLOCK
    bitpix, naxis = header["BITPIX"], header["NAXIS"]
    shape = tuple(header[f"NAXIS{i}"] for i in range(naxis, 0, -1))
    dtype = {8: ">u1", 16: ">i2", 32: ">i4", 64: ">i8", -32: ">f4", -64: ">f8"}[bitpix]
    count = int(np.prod(shape))
    data = np.frombuffer(raw, dtype=dtype, count=count, offset=pos).reshape(shape)
    bzero, bscale = header.get("BZERO", 0), header.get("BSCALE", 1)
    if bitpix == 16 and bzero == 32768 and bscale == 1:
        return (data.astype(np.int32) + 32768).astype(np.uint16), header
    if bzero or bscale != 1:
        return data * bscale + bzero, header
    return data.astype(data.dtype.newbyteorder("=")), header
