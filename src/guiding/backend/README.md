# Backend : format des messages

Ce dossier contient la couche qui traduit l'état du matériel en messages JSON pour le
frontend (`star_tracker_frontend.py` à la racine). Le contrat complet est dans
[`Star tracker - backend to frontend interface.md`](../../../Star%20tracker%20-%20backend%20to%20frontend%20interface.md).

| Fichier | Rôle |
|---|---|
| `frontend_image.py` | Pose caméra -> champ `image` (base64 JPEG/PNG, 8 bits étalés) + géométrie |

## `image_for_frontend(image, ...)`

```python
from frontend_image import image_for_frontend

frame = read_fits(camera.expose(5.0, "data/").fits_path)[0]   # (y, x) uint16
message = {"iteration": k, "timestamp": time.time(), **image_for_frontend(frame)}
# {"image": "<base64>", "width": 1936, "height": 1096, "scale": 1.0, ...}
```

Trois points du contrat qui cassent le frontend s'ils sont oubliés :

1. **Fichier, pas pixels.** Le champ `image` est le base64 des octets d'un JPEG ou d'un PNG.
2. **8 bits étalés.** Le frontend affiche 0..255 tel quel. Une pose 12 bits envoyée brute
   plafonne vers le niveau 16 sur 255 : image noire. `to_display_8bit` étale sur les
   percentiles 0,5 % / 99,9 %, ce qui ignore les pixels chauds.
3. **Coordonnées dans les pixels de l'image envoyée.** Une réduction (`max_width`) renvoie le
   facteur dans `scale` : les `stars`, `guide_star`, `prediction` doivent être multipliés
   par ce facteur.

`image_url_for_frontend` écrit le fichier sur disque et renvoie `image_url` (variante acceptée
par le frontend, plus légère en JSON). Le reste des champs (`stars`, `error`, `prediction`,
`command`, ...) est calculé par la boucle de guidage ; tout nombre numpy doit être converti
(`float()`, `.tolist()`) avant `json.dumps`.

## Mesures sur une pose 1936 x 1096, 12 bits

| Étape | Résultat |
|---|---|
| Étendue d'origine | 80..4095 ADU |
| Envoi sans étalement | 0..15 sur 255 (image noire) |
| Envoi avec étalement | 0..255 |
| JPEG qualité 90 | 629 kB, base64 839 kB, ~98 ms d'encodage |
| Réduit à 800 px de large | 71 kB, `scale` 0,413 |

## Tests

```bash
python -m pytest tests/test_frontend_image.py     # 13 tests
```
