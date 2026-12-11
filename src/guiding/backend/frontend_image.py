"""frontend_image.py - images de la caméra -> champ « image » du protocole frontend.

Le contrat est décrit dans « Star tracker - backend to frontend interface.md » (§ Image).
Les trois règles qui coûtent cher si on les oublie :

 1. On n'envoie pas des pixels mais un FICHIER (JPEG ou PNG) en base64. Une image brute
    encodée en JSON ne rentre pas dans une WebSocket à 3 messages par seconde.
 2. On envoie 8 bits par pixel DÉJÀ ÉTALÉS. Le frontend affiche les niveaux 0..255 tels
    quels et n'applique aucun contraste. Un capteur 12 bits sorti en PNG 16 bits donne une
    image quasi noire : l'étoile la plus brillante tombe vers le niveau 16 sur 255.
 3. Les coordonnées du message (stars, guide_star, ...) sont en pixels de l'image ENVOYÉE.
    Si on réduit la taille pour alléger le message, il faut réduire les coordonnées d'autant
    : c'est ce que renvoie la clé "scale" (largeur envoyée / largeur d'origine).

Usage typique dans une itération de la boucle de guidage :

    from frontend_image import image_for_frontend

    frame = read_fits(camera.expose(...).fits_path)[0]   # (y, x) uint16, 12 bits utiles
    message = {"iteration": k, "timestamp": time.time(), **image_for_frontend(frame)}
    ...
    await websocket.send_json(message)

Sur l'économie de bande passante, le contrat précise qu'une image sur cinq peut être omise :
l'appelant garde alors le dernier "image" envoyé.
"""
from __future__ import annotations

import base64
import io
import os
import struct
import zlib

import numpy as np

try:                              # Pillow encode le JPEG ; sans lui, repli PNG en pur Python
    from PIL import Image
    HAS_PILLOW = True
except ImportError:               # pragma: no cover - dépend de l'environnement
    Image = None
    HAS_PILLOW = False

# Étalement par défaut : on ignore 0,5 % des pixels les plus sombres et 0,1 % des plus
# brillants, pour qu'un pixel chaud isolé ou un bord de capteur ne mange pas toute l'échelle.
LOW_PCT, HIGH_PCT = 0.5, 99.9
JPEG_QUALITY = 90
MIN_LEVELS = 16                   # en dessous, l'image n'a pas de signal exploitable


def to_grey(image) -> np.ndarray:
    """Normalise en tableau 2-D flottant (y, x) : couleurs moyennées, séries temporelles refusées.

    Accepte (y, x), (y, x, 3) ou (y, x, 4). L'ordre des axes est celui de numpy/OpenCV
    (frame[y, x]), comme le FITS écrit par devices/ et comme l'attend le frontend.
    """
    array = np.asarray(image)
    if array.ndim == 3:
        if array.shape[-1] not in (3, 4):
            raise ValueError(
                f"forme (y, x, canaux) attendue pour une image couleur, reçu {array.shape}")
        array = array[..., :3].mean(axis=2)       # le frontend n'affiche qu'un canal de gris
    elif array.ndim != 2:
        raise ValueError(f"image 2-D (y, x) attendue, reçu la forme {array.shape}")
    if array.size == 0:
        raise ValueError("image vide")
    return array.astype(np.float64, copy=False)


def to_display_8bit(image, *, low_pct: float | None = LOW_PCT,
                    high_pct: float | None = HIGH_PCT) -> np.ndarray:
    """Étale une image caméra en 8 bits affichables (uint8, 0..255).

    low_pct / high_pct : percentiles servant de noir et de blanc. None des deux côtés = pas
    d'étalement (utile si l'image est déjà en 8 bits étalés). Un capteur 12 bits sur 16 en a
    besoin : sans étalement, ses valeurs vont de 0 à 4095 dans un tableau 16 bits.

    image: seule low_pct ou seule high_pct peut être désactivée ; l'autre garde son
    défaut (0 % ou 100 %).

    Les pixels NaN/inf (bords, zones mortes) reçoivent le niveau du noir ; une image
    entièrement plate donne du noir plutôt qu'une division par zéro.
    """
    array = to_grey(image)
    finite = np.isfinite(array)
    if low_pct is None and high_pct is None:
        if array.min() < 0 or array.max() > 255:
            raise ValueError("sans étalement, l'image doit déjà être dans 0..255")
        return np.clip(np.nan_to_num(array), 0, 255).astype(np.uint8)
    low_pct = 0.0 if low_pct is None else float(low_pct)
    high_pct = 100.0 if high_pct is None else float(high_pct)

    values = array[finite].ravel()
    if values.size == 0:
        return np.zeros(array.shape, np.uint8)
    low = float(np.percentile(values, low_pct))
    high = float(np.percentile(values, high_pct))
    if high - low < MIN_LEVELS:          # image plate ou presque : on retombe sur min/max
        low, high = float(values.min()), float(values.max())
    if high - low < 1e-9:                # vraiment plate : noir
        return np.zeros(array.shape, np.uint8)
    scaled = (np.nan_to_num(array, nan=low) - low) * (255.0 / (high - low))
    return np.clip(np.rint(scaled), 0, 255).astype(np.uint8)


def shrink(grey: np.ndarray, max_width: int | None) -> tuple[np.ndarray, float]:
    """Réduit la largeur à max_width au plus. Renvoie (image, scale) avec scale = envoyé/origine."""
    height, width = grey.shape
    if not max_width or width <= max_width:
        return grey, 1.0
    new_width = int(max_width)
    new_height = max(1, int(round(height * new_width / width)))
    scale = new_width / width
    if HAS_PILLOW and Image is not None:
        resized = Image.fromarray(grey, mode="L").resize((new_width, new_height), Image.Resampling.LANCZOS)
        return np.asarray(resized, dtype=np.uint8), scale
    # Repli sans Pillow : moyenne de blocs (assez bon pour un aperçu, pas pour la photométrie).
    rows = np.linspace(0, height, new_height + 1).astype(int)
    cols = np.linspace(0, width, new_width + 1).astype(int)
    pooled = np.array([[grey[rows[i]:rows[i + 1], cols[j]:cols[j + 1]].mean()
                        for j in range(new_width)] for i in range(new_height)])
    return np.clip(np.rint(pooled), 0, 255).astype(np.uint8), scale


def _png_bytes(grey: np.ndarray) -> bytes:
    """PNG 8 bits en niveaux de gris, écrit à la main (zlib de la bibliothèque standard)."""
    height, width = grey.shape
    raw = b"".join(b"\x00" + grey[row].tobytes() for row in range(height))   # filtre 0 par ligne

    def chunk(tag: bytes, payload: bytes) -> bytes:
        return (struct.pack(">I", len(payload)) + tag + payload
                + struct.pack(">I", zlib.crc32(tag + payload) & 0xFFFFFFFF))

    header = struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0)   # 8 bits, gris, sans entrelacement
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
            + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


def encode_image(grey8: np.ndarray, *, fmt: str = "jpeg", quality: int = JPEG_QUALITY) -> str:
    """Tableau uint8 (y, x) -> base64 du FICHIER image (chaîne ASCII prête pour le JSON).

    fmt="jpeg" : bien plus léger (540 kB pour 1936x1096 dans le contrat), avec perte, sans
    incidence sur les mesures puisque les centroïdes sont calculés sur l'image d'origine.
    fmt="png"  : sans perte, plus lourd ; utile pour archiver une pose.
    """
    if grey8.dtype != np.uint8:
        raise TypeError(f"uint8 attendu, reçu {grey8.dtype} ; passer par to_display_8bit")
    if grey8.ndim != 2:
        raise ValueError(f"image 2-D attendue, reçu {grey8.shape}")
    fmt = fmt.lower()
    if fmt in ("jpg", "jpeg"):
        if not HAS_PILLOW or Image is None:
            fmt = "png"                     # pas de codeur JPEG sans Pillow : on garde du valide
        else:
            buffer = io.BytesIO()
            Image.fromarray(grey8, mode="L").save(
                buffer, "JPEG", quality=int(quality), optimize=True, subsampling=0)
            return base64.b64encode(buffer.getvalue()).decode("ascii")
    if fmt == "png":
        return base64.b64encode(_png_bytes(grey8)).decode("ascii")
    raise ValueError(f"format inconnu {fmt!r} : utiliser 'jpeg' ou 'png'")


def image_for_frontend(image, *, quality: int = JPEG_QUALITY, fmt: str = "jpeg",
                       max_width: int | None = None, low_pct: float | None = LOW_PCT,
                       high_pct: float | None = HIGH_PCT) -> dict:
    """Image caméra -> champs prêts à fusionner dans le message de la boucle.

    image      : tableau numpy (y, x) uint16 12/14/16 bits, float calibré, ou couleur (y, x, 3).
                 Convient aussi bien à la sortie de devices.Camera.expose() (lue via
                 startracker_devices.fitsfile.read_fits) qu'à celle de preprocessing.
    max_width  : largeur maximale de l'image envoyée. None = taille d'origine. En dessous de
                 la taille d'origine, la réduction est faite APRÈS l'étalement (contraste
                 préservé) et « scale » donne le facteur à appliquer aux coordonnées.
    fmt        : "jpeg" (défaut) ou "png".

    Retourne un dict à insérer tel quel dans le message :

        {"image": "<base64>", "width": 812, "height": 604, "scale": 1.0}

    "width", "height" et "scale" ne figurent pas au contrat : le frontend ignore les champs
    qu'il ne connaît pas, et ils évitent au backend de redeviner la géométrie.
    """
    grey8 = to_display_8bit(image, low_pct=low_pct, high_pct=high_pct)
    grey8, scale = shrink(grey8, max_width)
    payload = encode_image(grey8, fmt=fmt, quality=quality)
    height, width = grey8.shape
    return {"image": payload, "width": int(width), "height": int(height), "scale": float(scale)}


def image_url_for_frontend(image, path, *, fmt: str = "jpeg", quality: int = JPEG_QUALITY,
                           max_width: int | None = None, low_pct: float | None = LOW_PCT,
                           high_pct: float | None = HIGH_PCT) -> dict:
    """Variante « image_url » : écrit le fichier sur disque au lieu de l'inliner en base64.

    Le contrat accepte "image_url" (un chemin ou une URL que le frontend télécharge) à la
    place de "image". Utile si l'on veut servir 3 images par seconde sans gonfler chaque
    message JSON ; le backend doit alors exposer une route qui sert ce fichier.
    """
    grey8 = to_display_8bit(image, low_pct=low_pct, high_pct=high_pct)
    grey8, scale = shrink(grey8, max_width)
    extension = "jpg" if fmt.lower() in ("jpg", "jpeg") else "png"
    data = base64.b64decode(encode_image(grey8, fmt=fmt, quality=quality))
    target = os.fspath(path)
    with open(target, "wb") as handle:
        handle.write(data)
    height, width = grey8.shape
    return {"image_url": target, "width": int(width), "height": int(height), "scale": float(scale)}
