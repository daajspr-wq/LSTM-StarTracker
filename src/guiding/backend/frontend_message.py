"""frontend_message.py - le statut d'imagerie -> le message JSON du contrat frontend.

Deuxième joint de la partie imaging : tout ce qui a été mesuré sur la trame devient une
ligne du protocole décrit dans « Star tracker - backend to frontend interface.md ».

Ce module ne fabrique **que** ce que la partie imaging sait produire. Notamment :

    rempli      : iteration, timestamp, image, stars, guide_star, target, error, loop_time_ms
    absent      : prediction, lstm_loss, command   (partie LSTM / monture, pas la nôtre)

Le contrat lit les champs manquants comme « pas de donnée » : le frontend laisse simplement
le graphe correspondant vide, et affiche quand même l'image et les étoiles. C'est exactement
le mode « afficher en boucle sans guider ». Le jour où la prédiction arrive, elle se rajoute
par `extra=` sans changer une ligne ici.

    from imaging_pipeline import ImagingPipeline
    from frame_io import frame_from_exposure
    from frontend_message import frontend_message, to_json

    pipe = ImagingPipeline()
    frame = frame_from_exposure(camera.expose(5.0, "data/lights"))
    message = frontend_message(pipe.step(frame), frame)    # dict prêt pour send_json
    text = to_json(message)                                # JSON sans NaN ni numpy

Le champ supplémentaire `health` (vert / orange / rouge) n'est pas au contrat : le frontend
ignore les champs qu'il ne connaît pas, il sert au suivi de la partie imaging.
"""
from __future__ import annotations

import json
import math
import time

import numpy as np

from frontend_image import image_for_frontend

CONTRACT_FIELDS = ("iteration", "timestamp", "image", "stars", "guide_star", "target",
                   "error", "prediction", "command", "lstm_loss", "loop_time_ms")


def _number(value):
    """float JSON-safe ou None : NaN, inf et types numpy sont écartés."""
    if isinstance(value, bool) or value is None:
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _point(value):
    """{"x","y"} en floats purs, ou None si l'un des deux manque."""
    if isinstance(value, dict):
        x, y = _number(value.get("x")), _number(value.get("y"))
        return None if x is None or y is None else {"x": x, "y": y}
    if isinstance(value, (list, tuple)) and len(value) >= 2:
        x, y = _number(value[0]), _number(value[1])
        return None if x is None or y is None else {"x": x, "y": y}
    return None


def stars_for_frontend(stars, limit=None):
    """Liste d'étoiles -> [{"x","y"}], en nombre limité si demandé.

    Seules x et y sont gardés : c'est tout ce que le frontend lit, et 80 étoiles à huit
    champs font inutilement grossir un message envoyé plusieurs fois par seconde.
    """
    if not isinstance(stars, (list, tuple)):
        return []
    out = []
    for star in stars:
        point = _point(star)
        if point is not None:
            out.append(point)
            if limit is not None and len(out) >= limit:
                break
    return out


def frontend_message(status, image=None, *, timestamp=None, max_stars=None,
                     quality=90, fmt="jpeg", max_width=None, extra=None) -> dict:
    """Statut d'imagerie (+ la trame) -> dict prêt pour `websocket.send_json`.

    status      : ce que renvoie ImagingPipeline.step (ou tout dict du même schéma).
    image       : CameraFrame de frame_io, tableau 2-D, ou None. Omise si None — le
                  frontend garde alors l'image précédente, ce qui permet de n'en envoyer
                  qu'une sur N pour tenir la cadence.
    timestamp   : secondes Unix. À défaut, le début de pose (DATE-OBS), sinon l'heure.
    max_stars   : nombre d'étoiles envoyées (None = toutes).
    max_width   : réduction de l'image ; si < largeur d'origine, les coordonnées envoyées
                  doivent être multipliées par `message["scale"]`. Voir frontend_image.
    extra       : champs ajoutés par la suite (prediction, lstm_loss, command) le jour où
                  la partie LSTM les fournit. Ils écrasent les valeurs calculées ici.

    Retour : dict du contrat, plus "health" (feu tricolore, hors contrat, ignoré du frontend)
    et "scale" / "width" / "height" quand une image est envoyée.
    """
    if not isinstance(status, dict):
        raise TypeError(f"statut attendu (dict), reçu {type(status).__name__}")

    message = {}

    iteration = status.get("frame")
    if iteration is not None:
        message["iteration"] = int(iteration)

    moment = _number(timestamp)
    if moment is None:
        moment = _number(status.get("t_start_unix"))
    if moment is None:
        moment = time.time()
    message["timestamp"] = moment

    if image is not None:
        frame = image.image if hasattr(image, "image") else image
        fields = image_for_frontend(frame, quality=quality, fmt=fmt, max_width=max_width)
        message.update(fields)          # image, width, height, scale

    stars = stars_for_frontend(status.get("stars"), limit=max_stars)
    message["stars"] = stars

    guide = _point(status.get("reference_star"))
    if guide is not None:
        message["guide_star"] = guide
    target = _point(status.get("target"))
    if target is not None:
        message["target"] = target
    error = _point(status.get("error_px"))
    if error is not None:
        message["error"] = error
    elif guide is not None and target is not None:      # le contrat l'accepte tel quel
        message["error"] = {"x": guide["x"] - target["x"], "y": guide["y"] - target["y"]}

    loop_ms = None
    timing = status.get("timing_ms")
    if isinstance(timing, dict):
        loop_ms = _number(timing.get("total"))
    if loop_ms is not None:
        message["loop_time_ms"] = loop_ms

    health = status.get("health")
    if isinstance(health, dict):
        message["health"] = {"level": str(health.get("level", "orange")),
                            "reasons": [str(r) for r in health.get("reasons") or []]}

    for key, value in (extra or {}).items():
        if value is None:
            message.pop(key, None)
        else:
            message[key] = value
    return message


def to_json(message) -> str:
    """Chaîne JSON sans NaN ni type numpy (le contrat refuse les deux)."""
    def clean(v):
        if isinstance(v, dict):
            return {k: clean(x) for k, x in v.items()}
        if isinstance(v, (list, tuple)):
            return [clean(x) for x in v]
        if isinstance(v, (bool, np.bool_)):
            return bool(v)
        if isinstance(v, (float, np.floating)):
            value = float(v)
            return value if math.isfinite(value) else None
        if isinstance(v, np.integer):
            return int(v)
        return v

    return json.dumps(clean(message), allow_nan=False)


def missing_contract_fields(message) -> list:
    """Champs du contrat absents de ce message — ceux qui laisseront un graphe vide.

    Sur la partie imaging seule, on attend exactement : prediction, command, lstm_loss.
    Sert de garde-fou en test : si cette liste s'allonge, c'est que quelque chose de nôtre
    a disparu.
    """
    return [field for field in CONTRACT_FIELDS if field not in message]
