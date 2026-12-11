"""imaging_pipeline.py - la chaîne d'imagerie : une pose -> mesure + feu tricolore.

Périmètre volontairement borné : calibration, détection, appariement, choix de l'étoile de
référence, mesure du déplacement. **Aucun modèle, aucune correction, aucun pilotage.**
La prédiction et le guidage appartiennent à la partie LSTM ; ce module ne fait que leur
livrer une mesure propre et les données d'étoiles qui vont avec.

    from frame_io import frame_from_exposure
    from imaging_pipeline import ImagingPipeline

    pipe = ImagingPipeline(calibration=load_masters("data/master"))
    frame = frame_from_exposure(camera.expose(5.0, "data/lights"))
    status = pipe.step(frame)          # mesure + health
    message = frontend_message(status, frame)   # et -> frontend

Ce que le module exporte pour la suite :

    status["measurement"] = {
        "t": 1794561780.52,                 # début de pose, secondes Unix
        "stars": [{x, y, fwhm, fwhm_a, fwhm_b, theta, amp, flux}, ...],
        "offset": {dx, dy, dx_w, dy_w, n_matched, scatter_px, fwhm_median, valid},
    }

c'est exactement la forme décrite par `interfaces.py` de la branche mainLSTM
(`Measurement(t, stars)` et `Offset`), donc consommable sans adaptation le jour du merge.

feu tricolore (status["health"]) :
    vert   : référence établie, trame appariée, assez d'étoiles, pas de saturation,
             mesure cohérente, détection dans le budget de temps
    orange : ça fonctionne mais la mesure est dégradée (peu d'étoiles appariées, trame non
             appariée, étoiles saturées, dispersion anormale, détection trop lente,
             référence pas encore choisie)
    rouge  : la chaîne ne produit plus de mesure (image vide ou illisible, moins de 3 étoiles,
             exception pendant la détection)
"""
from __future__ import annotations

import math
import time

import numpy as np

import preprocessing                                        # calibration (même dossier)
import star_detection                                      # détection (même dossier)
import star_matching                                       # appariement (même dossier)
from frame_io import CameraFrame

SAT_AMP = 60000.0                 # même seuil que lstm/online_guider.py (saturation)
MIN_STARS_REFERENCE = 3           # en dessous, impossible d'ancrer une référence
GOOD_MATCHED = 5                  # appariements à partir desquels la mesure est jugée solide
SCATTER_ORANGE_PX = 1.5           # dispersion entre étoiles au-delà de laquelle on doute
DEFAULT_FRAME_BUDGET_MS = 333.3   # 3 messages/s, cadence validée dans le contrat frontend
HEALTH_LEVELS = ("green", "orange", "red")


# ======================================================================================
# Choix de l'étoile de référence et mesure du déplacement
# ======================================================================================
def choose_reference(stars, shape, rule="robust", noise=None):
    """Indice de l'étoile de référence, ou None.

    "repo"   : ta règle (reference_star.py) — la plus fine des étoiles de la moitié centrale.
    "robust" : la même, mais restreinte aux étoiles manifestement réelles (amplitude bien
               au-dessus du bruit, largeur au-dessus de 70 % de la médiane, pas saturée).
    La règle "robust" n'existe que pour la nuit réelle : sur des images simulées, la règle
    stricte choisit parfois un pic de bruit.
    """
    if not stars:
        return None
    ny, nx = shape
    f = math.sqrt(0.5)
    central = [i for i, s in enumerate(stars)
               if abs(s["x"] - nx / 2) <= f * nx / 2 and abs(s["y"] - ny / 2) <= f * ny / 2]
    if not central:
        return None
    if rule == "robust":
        median_fwhm = float(np.median([s["fwhm"] for s in stars]))
        good = [i for i in central
                if (noise is None or s_amp(stars[i]) > 20 * noise)
                and s_amp(stars[i]) < 0.8 * 65535
                and stars[i]["fwhm"] > 0.7 * median_fwhm]
        if good:
            central = good
    return min(central, key=lambda i: stars[i]["fwhm"])


def s_amp(star) -> float:
    return float(star.get("amp", 0.0))


def _reject_spurious(stars, noise) -> list:
    """Écarte les détections qui ne sont pas des étoiles.

    `detect_stars` seuille à `nsigma * bruit`. Sur une trame parfaitement plate (bruit nul :
    obturateur fermé, image constante, master dark), le seuil tombe à 0, tous les pixels
    deviennent des maxima et le fit gaussien rend des « étoiles » à amplitude nulle. Une
    amplitude négative ou nulle signifie qu'il n'y a pas de pic : ce n'est pas une étoile.
    """
    if not noise or noise <= 0:
        return []
    out = []
    for star in stars:
        amp = s_amp(star)
        if amp <= 0.0:
            continue
        if not math.isfinite(float(star.get("fwhm", math.nan))):
            continue
        out.append(star)
    return out


def _offset(valid=False, **kwargs) -> dict:
    base = {"dx": math.nan, "dy": math.nan, "dx_w": math.nan, "dy_w": math.nan,
            "n_matched": 0, "scatter_px": math.nan, "fwhm_median": math.nan, "valid": valid}
    base.update(kwargs)
    return base


class ReferenceMatch:
    """Déplacement du champ par rapport à la première trame de la session.

    `star_matching.match_stars` compare deux trames dont le décalage reste sous 25 px
    (`estimate_global_shift`). Par rapport à la trame 0, le champ peut dériver davantage :
    on ramène donc les étoiles par le dernier décalage connu (prior), on apparie, puis on
    rajoute le prior. Même algorithme que `RepoReference` dans pipeline/ (mainLSTM) : à
    unifier au merge, une seule implémentation doit rester.
    """

    def __init__(self, stars0, ref_idx):
        self.s0 = stars0
        self.ref_idx = ref_idx
        self.pos0 = np.array([[s["x"], s["y"]] for s in stars0], float)
        self.prior = np.zeros(2)

    def offset_of(self, stars) -> dict:
        if len(stars) < MIN_STARS_REFERENCE or len(self.s0) < MIN_STARS_REFERENCE:
            return _offset()
        moved = [dict(s, x=s["x"] - self.prior[0], y=s["y"] - self.prior[1]) for s in stars]
        matches = self._match(moved)
        if len(matches) < MIN_STARS_REFERENCE:
            return _offset()
        pairs = [(i, j) for i, j, _ in matches]
        d = np.array([[moved[j]["x"] - self.s0[i]["x"], moved[j]["y"] - self.s0[i]["y"]]
                      for i, j in pairs])
        med = np.median(d, axis=0)
        off = self.prior + med
        flux = np.array([max(moved[j].get("flux", 0.0), 1e-9) for _, j in pairs])
        off_w = self.prior + (d * flux[:, None]).sum(0) / flux.sum()
        resid = d - med
        scatter = float(1.4826 * np.median(np.hypot(resid[:, 0], resid[:, 1])))
        self.prior = off
        matched_fwhm = [stars[j]["fwhm"] for _, j in pairs if "fwhm" in stars[j]]
        return _offset(True, dx=float(off[0]), dy=float(off[1]),
                       dx_w=float(off_w[0]), dy_w=float(off_w[1]), n_matched=len(pairs),
                       scatter_px=scatter,
                       fwhm_median=(float(np.median(matched_fwhm)) if matched_fwhm
                                    else float(np.median([s["fwhm"] for s in stars]))))

    def _match(self, moved):
        for ref_idx in [self.ref_idx] + [i for i in range(len(self.s0)) if i != self.ref_idx]:
            try:
                return star_matching.match_stars(self.s0, moved, ref_idx)[0]
            except ValueError:                 # étoile de référence absente de cette trame
                continue
            except Exception:
                return []
        return []


# ======================================================================================
# La chaîne
# ======================================================================================
class ImagingPipeline:
    """Une pose en entrée, une mesure en sortie. Pas de modèle, pas de correction.

    calibration : dict(dark=..., flat=..., bias=...) de masters, ou None (pose brute).
                  Les trois matrices doivent avoir la forme de l'image et être déjà binées
                  comme elle ; `preprocess_image` refuse le reste.
    ref_rule    : "robust" (défaut) ou "repo" (règle stricte de reference_star.py).
    frame_budget_ms : budget par trame, pour le feu orange « détection trop lente ».
    """

    def __init__(self, calibration=None, ref_rule="robust", detect_kwargs=None,
                 frame_budget_ms=DEFAULT_FRAME_BUDGET_MS, max_stars=80):
        self.calibration = calibration
        self.ref_rule = ref_rule
        self.detect_kwargs = detect_kwargs or {}
        self.frame_budget_ms = frame_budget_ms
        self.max_stars = max_stars
        self.reset()

    def reset(self):
        """Nouvelle session : la prochaine trame devient la référence."""
        self.frame = 0
        self.t0 = None
        self.reference = None
        self.ref_star0 = None

    # ---------------------------------------------------------------------------------
    def step(self, image, t_start=None, t=None) -> dict:
        """Traite une pose. `image` : CameraFrame, tableau 2-D, ou chemin FITS.

        t_start : début de pose en secondes Unix (vient de DATE-OBS via frame_io).
        t       : temps relatif ; à défaut, l'horloge murale depuis la première trame.
        """
        began = time.perf_counter()

        if t is None:
            now = time.monotonic()
            self.t0 = now if self.t0 is None else self.t0
            t = now - self.t0

        try:
            frame = self._as_frame(image)
        except Exception as error:                    # FITS absent ou illisible
            return self._failed(status_so_far(None, self.frame, t, t_start),
                                f"lecture de la pose: {error}", began, 0)
        if t_start is None and frame is not None:
            t_start = frame.start_unix

        timing = {}
        reasons, level = [], "green"
        stars, noise, img = [], None, None

        # -- 1. calibration ----------------------------------------------------------
        t1 = time.perf_counter()
        try:
            img = np.asarray(frame.image if frame is not None else image, dtype=float)
            if img.ndim != 2:
                raise ValueError(f"image 2-D attendue, reçu la forme {img.shape}")
            if img.size == 0:
                raise ValueError("image vide")
            if self.calibration:
                c = self.calibration
                img = preprocessing.preprocess_image(img, c["dark"], c["flat"], c["bias"])
        except Exception as error:                            # feu rouge immédiat
            return self._failed(status_so_far(frame, self.frame, t, t_start),
                                f"calibration: {error}", began, 1)
        timing["calibration"] = 1000 * (time.perf_counter() - t1)

        # -- 2. détection -------------------------------------------------------------
        t2 = time.perf_counter()
        try:
            stars, _, noise = star_detection.detect_stars(img, **self.detect_kwargs)
        except Exception as error:
            return self._failed(status_so_far(frame, self.frame, t, t_start),
                                f"détection: {error}", began, 2)
        stars = _reject_spurious(stars, noise)
        timing["detection"] = 1000 * (time.perf_counter() - t2)

        # -- 3. appariement et mesure -------------------------------------------------
        t3 = time.perf_counter()
        offset, state = _offset(), ""
        if self.reference is None:
            ref_idx = choose_reference(stars, img.shape, self.ref_rule, noise)
            if ref_idx is None or len(stars) < MIN_STARS_REFERENCE:
                state = "no_reference"
                reasons.append(f"{len(stars)} étoile(s) détectée(s) : référence impossible "
                               f"(il en faut {MIN_STARS_REFERENCE})")
            else:
                self.reference = ReferenceMatch(stars, ref_idx)
                self.ref_star0 = dict(stars[ref_idx])
                state = "reference"
        elif stars:
            offset = self.reference.offset_of(stars)
            state = "measurement" if offset["valid"] else "no_measurement"
            if not offset["valid"]:
                reasons.append("trame non appariée à la référence")
        else:
            state = "no_measurement"
            reasons.append("aucune étoile détectée sur cette trame")
        timing["matching"] = 1000 * (time.perf_counter() - t3)
        timing["total"] = 1000 * (time.perf_counter() - began)

        # -- 4. feu tricolore ---------------------------------------------------------
        reasons += self._warnings(img, stars, offset, timing, state, noise)
        if state in ("no_reference", "no_measurement") and not stars:
            level = "red"
        elif state == "no_reference":
            level = "red"
        elif reasons:
            level = "orange"

        ref_now = None
        if self.ref_star0 is not None:
            shift = np.array([offset["dx"], offset["dy"]]) if offset["valid"] else np.zeros(2)
            ref_now = {"x": float(self.ref_star0["x"] + shift[0]),
                       "y": float(self.ref_star0["y"] + shift[1]),
                       "fwhm": float(self.ref_star0["fwhm"])}
        target = ({"x": float(self.ref_star0["x"]), "y": float(self.ref_star0["y"])}
                  if self.ref_star0 is not None else None)

        shown = sorted(stars, key=lambda s: -s_amp(s))[:self.max_stars]
        status = {
            "frame": self.frame,
            "t": float(t),
            "t_start_unix": float(t_start) if t_start is not None else None,
            "state": state,
            "health": {"level": level, "reasons": reasons},
            "error_px": ([float(offset["dx"]), float(offset["dy"])]
                         if offset["valid"] else None),
            "n_stars": len(stars),
            "n_matched": int(offset["n_matched"]),
            "reference_star": ref_now,
            "target": target,
            "stars": [star_payload(s) for s in shown],
            "fwhm_median": _finite_or_none(offset["fwhm_median"]),
            "scatter_px": _finite_or_none(offset["scatter_px"]),
            "timing_ms": {k: round(v, 1) for k, v in timing.items()},
            "measurement": {
                "t": float(t_start) if t_start is not None else float(t),
                "stars": [star_payload(s) for s in stars],
                "offset": {k: (_finite_or_none(v) if isinstance(v, float) and not isinstance(v, bool) else v)
                           for k, v in offset.items()},
            },
        }
        self.frame += 1
        return status

    # ---------------------------------------------------------------------------------
    def _as_frame(self, image) -> CameraFrame | None:
        if isinstance(image, CameraFrame):
            return image
        if isinstance(image, (str, bytes)) or hasattr(image, "__fspath__"):
            from frame_io import frame_from_fits
            return frame_from_fits(image)
        return None

    def _warnings(self, img, stars, offset, timing, state, noise) -> list:
        """Raisons de passer en orange, dans l'ordre d'importance."""
        out = []
        if state == "reference":
            out.append("première trame : référence choisie, aucune mesure encore")
        if offset["valid"] and offset["n_matched"] < GOOD_MATCHED:
            out.append(f"seulement {offset['n_matched']} étoile(s) appariée(s) "
                       f"(souhaité {GOOD_MATCHED})")
        if offset["valid"] and _finite(offset["scatter_px"]) \
                and offset["scatter_px"] > SCATTER_ORANGE_PX:
            out.append(f"dispersion entre étoiles {offset['scatter_px']:.2f} px "
                       f"(> {SCATTER_ORANGE_PX}) : seeing ou appariement douteux")
        if any(s_amp(s) >= SAT_AMP for s in stars):
            out.append("au moins une étoile saturée : centroïde peu fiable")
        if timing["detection"] > self.frame_budget_ms:
            out.append(f"détection {timing['detection']:.0f} ms > budget "
                       f"{self.frame_budget_ms:.0f} ms (cadence 3 msg/s)")
        return out

    def _failed(self, status, reason, began, stage) -> dict:
        """Feu rouge : la chaîne n'a pas pu produire de mesure sur cette trame."""
        status["state"] = "error"
        status["health"] = {"level": "red", "reasons": [reason]}
        timing = dict(status.get("timing_ms") or {})
        timing["total"] = round(1000 * (time.perf_counter() - began), 1)
        status["timing_ms"] = timing
        status["measurement"] = {"t": status.get("t_start_unix") or status.get("t"),
                                 "stars": [], "offset": _offset()}
        self.frame += 1
        return status

    @staticmethod
    def to_json(status) -> str:
        """Le statut en JSON, sans NaN ni type numpy (JSON n'accepte ni l'un ni l'autre)."""
        import json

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

        return json.dumps(clean(status), allow_nan=False)


# ======================================================================================
# Helpers
# ======================================================================================
STAR_FIELDS = ("x", "y", "fwhm", "fwhm_a", "fwhm_b", "theta", "amp", "flux")


def star_payload(star) -> dict:
    """Une étoile détectée en nombres Python purs (le frontend et la prédiction exigent du JSON)."""
    out = {}
    for key in STAR_FIELDS:
        if key in star:
            value = float(star[key])
            if math.isfinite(value):
                out[key] = value
    out.setdefault("x", float(star["x"]))
    out.setdefault("y", float(star["y"]))
    return out


def status_so_far(frame, index, t, t_start) -> dict:
    """Statut minimal avant l'échec, pour que le message ressemble aux autres."""
    return {
        "frame": index,
        "t": float(t) if t is not None else None,
        "t_start_unix": float(t_start) if t_start is not None else None,
        "state": "error",
        "health": {"level": "red", "reasons": []},
        "error_px": None,
        "n_stars": 0,
        "n_matched": 0,
        "reference_star": None,
        "target": None,
        "stars": [],
        "fwhm_median": None,
        "scatter_px": None,
        "timing_ms": {},
        "measurement": {"t": float(t_start) if t_start is not None else None,
                        "stars": [], "offset": _offset()},
    }


def _finite(value) -> bool:
    return isinstance(value, (int, float)) and math.isfinite(float(value))


def _finite_or_none(value):
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None
