# Imagerie : de la pose caméra au message frontend

Partie « imaging » du projet : récupérer le FITS produit par la couche connectivité, le
préparer, détecter et apparier les étoiles, mesurer le déplacement du champ, et livrer le
tout au frontend **et** à la partie prédiction. Aucun modèle, aucun pilotage de monture.

```
devices/ (Camera.expose)  ──► FITS ──► frame_io ──► imaging_pipeline ──► status
                                              │                            │
                     preprocessing.py  (calibration)                      ├──► frontend_message ──► /ws/guiding
                     star_detection.py  (détection)                        └──► status["measurement"] ──► prédiction
                     star_matching.py   (appariement)
```

| Fichier | Rôle |
|---|---|
| `frame_io.py` | `frame_from_fits(path)` / `frame_from_exposure(result)` → `CameraFrame` (image ADU + `EXPTIME`, `DATE-OBS`, `XBINNING`, `XPIXSZ`, gain, température) |
| `imaging_pipeline.py` | `ImagingPipeline.step(image)` → mesure + feu tricolore ; `choose_reference()`, `ReferenceMatch` |
| `preprocessing.py` | calibration `(raw - dark) / (flat - bias)` |
| `star_detection.py` | `detect_stars(img)` → centroïdes gaussiens |
| `star_matching.py` | `estimate_global_shift()`, `match_stars()` |

## Utilisation

Les imports sont plats (`import star_detection`) : exécuter depuis `src/guiding/preprocessing`
ou ajouter ce dossier à `sys.path`.

```python
from frame_io import frame_from_exposure
from imaging_pipeline import ImagingPipeline

pipe = ImagingPipeline(calibration=None)          # ou dict(dark=..., flat=..., bias=...)
for _ in range(n_frames):
    frame = frame_from_exposure(camera.expose(1.0, "data/lights"))
    status = pipe.step(frame)                     # mesure
    message = frontend_message(status, frame)     # à envoyer sur /ws/guiding
```

## Ce que `step` renvoie

| Champ | Sens |
|---|---|
| `frame` | numéro de trame depuis la référence (0 = référence) |
| `t_start_unix` | début de pose (DATE-OBS), l'horodatage à envoyer |
| `state` | `reference`, `measurement`, `no_measurement`, `no_reference`, `error` |
| `health` | `{level: green/orange/red, reasons: [...]}` — voir plus bas |
| `error_px` | `[dx, dy]` depuis la trame de référence, pixels, axes capteur |
| `n_stars`, `n_matched` | étoiles détectées, et combien appariées à la référence |
| `target` / `reference_star` | position de l'étoile guide dans la trame 0 / dans cette trame |
| `stars` | détections (les plus brillantes d'abord), nombres Python purs |
| `fwhm_median`, `scatter_px` | seeing, et dispersion entre étoiles (qualité de la mesure) |
| `timing_ms` | `calibration`, `detection`, `matching`, `total` |
| `measurement` | `{t, stars, offset}` — l'interface de la partie prédiction |

## Feu tricolore

Les seuils sont en tête de `imaging_pipeline.py` (`GOOD_MATCHED`, `SCATTER_ORANGE_PX`,
`DEFAULT_FRAME_BUDGET_MS`, `SAT_AMP`).

| Feu | Signification |
|---|---|
| vert | référence établie, trame appariée, au moins `GOOD_MATCHED` étoiles, pas de saturation, dispersion normale, détection dans le budget |
| orange | mesure dégradée : première trame, trame non appariée, trop peu d'étoiles appariées, étoile saturée, dispersion > 1,5 px, détection plus lente que 333 ms (3 msg/s) |
| rouge | plus de mesure : FITS absent/illisible, exception de calibration ou de détection, moins de 3 étoiles, trame plate (bruit nul → aucune détection) |

`health` n'est pas au contrat frontend ; le frontend ignore les champs qu'il ne connaît pas.
Il sert au suivi de la partie imaging et au diagnostic en session.

## Notes de terrain

- Une trame parfaitement plate (bruit nul) ne contient pas d'étoiles : `detect_stars` seuille
  à `nsigma × bruit`, donc à 0, et rendrait des maxima partout. `_reject_spurious` écarte ces
  fausses détections.
- `ReferenceMatch` apparie par rapport à la trame 0 avec un prior, comme `RepoReference` de
  `pipeline/` (branche mainLSTM) : **au merge, garder une seule des deux implémentations.**
- Le déplacement mesuré est en pixels sur les axes capteur ; la conversion en impulsions
  RA/Dec appartient à `devices/` et demande la calibration caméra-monture.
- Coût mesuré : ~130 ms de détection sur une trame 640×480 avec 26 étoiles (poste de dev) ;
  le `curve_fit` par étoile est le poste dominant.
