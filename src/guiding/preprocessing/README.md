# Prétraitement d'image

Calibration, détection d'étoiles, appariement, et la porte d'entrée des poses FITS.

| Fichier | Rôle |
|---|---|
| `frame_io.py` | `frame_from_fits(path)` / `frame_from_exposure(result)` → `CameraFrame` (image ADU, `DATE-OBS` → secondes Unix, `EXPTIME`, `XBINNING`, `XPIXSZ`, gain, température) ; lit le FITS avec le lecteur pur Python de `devices/`, sans astropy ni `alpyca` |
| `preprocessing.py` | `preprocess_image(raw, dark, flat, bias)` → `(raw - dark) / (flat - bias)`, `load_fits()` (astropy) |
| `star_detection.py` | `detect_stars(img, nsigma=5, ...)` → étoiles `{x, y, fwhm, fwhm_a, fwhm_b, theta, amp, flux}`, fond, bruit |
| `reference_star.py` | `find_reference_star(img, central_fraction=0.5)` → `(indice, étoile, toutes)` : la plus fine de la moitié centrale |
| `star_matching.py` | `estimate_global_shift()`, `match_stars()` : appariement de deux listes d'étoiles |
| `detection_etoiles_(2).ipynb` | Le notebook d'origine : modèle d'image (fond de ciel, étoiles gaussiennes), détection, appariement |

## Où ça s'insère

```
devices/ (Camera.expose) ─► FITS ─► frame_io ─► GuidingPipeline.step(image)  (pipeline/)
                                                    │
                       preprocessing.py  (calibration)
                       star_detection.py (détection)
                       star_matching.py  (appariement vs trame 0)
                                                    ▼
                                    correction + statut ─► frontend_adapter ─► /ws/guiding
```

L'orchestration n'est pas ici : elle est dans [`../pipeline/guiding_pipeline.py`](../pipeline/guiding_pipeline.py),
qui appelle ces fonctions et y ajoute le LSTM. `frame_io` est utilisé par
[`../backend/imaging_loop.py`](../backend/imaging_loop.py), le seul endroit qui parle à la
caméra réelle.

## Notes

- Une trame parfaitement plate (bruit nul : obturateur fermé, master dark) n'a pas d'étoiles :
  `detect_stars` seuille à `nsigma × bruit`, donc à 0, et rendrait des maxima partout.
  `GuidingPipeline` filtre ces fausses détections (`_reject_spurious`).
- Les coordonnées sont en pixels, origine en haut à gauche, `x` vers la droite, `y` vers le bas
  — c'est-à-dire `frame[y, x]`.
- `load_fits` exige astropy ; pour une pose réelle, préférer `frame_io`, qui n'en a pas besoin.
