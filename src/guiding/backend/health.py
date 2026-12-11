"""health.py - feu tricolore de la partie imagerie, calculé sur un statut GuidingPipeline.

Le contrat frontend n'a pas de champ pour ça : le feu est ajouté au message (`health`), le
frontend l'affiche dans sa ligne d'état (pastille verte / orange / rouge) et ignore les
champs qu'il ne connaît pas.

Règles :
    rouge   la chaîne ne produit plus de mesure exploitable : étoile perdue, aucune trame
            mesurée depuis plusieurs itérations, erreur au-delà de la limite
    orange  ça fonctionne mais c'est dégradé : première trame, montée en température du
            LSTM (fenêtre de 60 s pas encore pleine), trame non appariée, peu d'étoiles
            appariées, seeing douteux, détection plus lente que le budget de trame
    vert    mesure appariée, assez d'étoiles, dans le budget
"""
from __future__ import annotations

GOOD_MATCHED = 5                 # appariements à partir desquels la mesure est jugée solide
SCATTER_ORANGE_PX = 1.5          # dispersion entre étoiles au-delà de laquelle on doute
DEFAULT_FRAME_BUDGET_MS = 333.3  # 3 messages/s, cadence testée dans le contrat frontend
HEALTH_LEVELS = ("green", "orange", "red")


def from_status(status, frame_budget_ms=DEFAULT_FRAME_BUDGET_MS, lost_frames=None) -> dict:
    """Statut GuidingPipeline -> {"level": green|orange|red, "reasons": [...]}."""
    status = status or {}
    state = status.get("state")
    reasons = []
    message = (status.get("message") or "").strip()
    if message:
        reasons.append(message)

    if state == "lost":
        return {"level": "red", "reasons": reasons or ["étoile perdue"]}
    if lost_frames is not None and lost_frames >= 5:
        return {"level": "red",
                "reasons": reasons + [f"{lost_frames} trames de suite sans mesure"]}

    timing = status.get("timing_ms") or {}
    detection_ms = timing.get("detection")
    if detection_ms is not None and detection_ms > frame_budget_ms:
        reasons.append(f"détection {detection_ms:.0f} ms > budget {frame_budget_ms:.0f} ms "
                       "(cadence 3 msg/s)")

    if state == "reference":
        reasons.append("première trame : référence choisie, aucune mesure encore")
    elif state == "warming_up":
        reasons.append("fenêtre du LSTM pas encore pleine : correction nulle")
    elif state == "no_measurement":
        reasons.append("trame non appariée à la référence")

    n_matched = int(status.get("n_matched") or 0)
    if state in ("guiding", "warming_up") and n_matched < GOOD_MATCHED:
        reasons.append(f"seulement {n_matched} étoile(s) appariée(s) (souhaité {GOOD_MATCHED})")

    if state is None:
        reasons.append("aucun état dans le statut du pipeline")

    level = "green" if not reasons else "orange"
    if lost_frames is not None and lost_frames >= 2 and not reasons:
        level = "orange"
    return {"level": level, "reasons": reasons}
