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
par le frontend, plus légère en JSON).

## `frontend_message(status, image=None, ...)` — statut d'imagerie -> message du contrat

```python
from frontend_message import frontend_message, to_json, missing_contract_fields

message = frontend_message(pipe.step(frame), frame)   # prêt pour websocket.send_json
```

| Champ produit | Source |
|---|---|
| `iteration` | `status["frame"]` |
| `timestamp` | `status["t_start_unix"]` (début de pose), sinon `time.time()` |
| `image` (+ `width`, `height`, `scale`) | la trame, via `image_for_frontend` |
| `stars` | `status["stars"]`, réduit à `{x, y}` (tout ce que le frontend lit) |
| `guide_star` / `target` / `error` | `reference_star` / `target` / `error_px` |
| `loop_time_ms` | `status["timing_ms"]["total"]` |
| `health` | feu tricolore (hors contrat, ignoré du frontend) |

Volontairement **absents** de ce module, parce qu'ils ne sont pas de la partie imaging :
`prediction`, `lstm_loss`, `command`. Le contrat les lit comme « pas de donnée » : le graphe
correspondant reste vide et l'image s'affiche quand même — c'est le mode « afficher les images
en boucle sans guider ». Ils se rajoutent par `extra=` le jour où la partie LSTM les fournit :

```python
frontend_message(status, frame, extra={"prediction": {"x": 321.1, "y": 239.3},
                                      "lstm_loss": 0.0123,
                                      "command": {"ra": -1.8, "dec": 1.1}})
```

`missing_contract_fields(message)` liste ce qui manque : sur la partie imaging seule, on attend
exactement `["prediction", "command", "lstm_loss"]`. Si cette liste s'allonge, c'est que
quelque chose de nôtre a disparu.

## Mesures sur une pose 1936 x 1096, 12 bits

| Étape | Résultat |
|---|---|
| Étendue d'origine | 80..4095 ADU |
| Envoi sans étalement | 0..15 sur 255 (image noire) |
| Envoi avec étalement | 0..255 |
| JPEG qualité 90 | 629 kB, base64 839 kB, ~98 ms d'encodage |
| Réduit à 800 px de large | 71 kB, `scale` 0,413 |

## Serveur et boucle d'imagerie

```bash
pip install -r src/guiding/backend/requirements.txt
cd src/guiding/backend
python server.py                                        # 0.0.0.0:8000, caméra ASCOM
STARTRACKER_CAMERA=simulated python server.py           # sans matériel : caméra simulée
STARTRACKER_PORT=8111 python server.py                  # autre port
```

Puis, dans un autre terminal : `python star_tracker_frontend.py --backend http://localhost:8000`.

| Route | Rôle |
|---|---|
| `POST /api/connect` | ouvre la caméra → `{"camera": bool, "mount": bool, "mount_required": false}` |
| `POST /api/guiding/start?exposure=5.0` | **lance la boucle pour ce temps de pose** (seul réglage envoyé par le frontend) |
| `POST /api/guiding/stop` | arrête la boucle |
| `WS /ws/guiding` | un message JSON par pose |
| `GET /api/status` | `{"camera", "mount", "guiding", "mount_required", "exposure_s"}` |
| `GET /api/guiding/latest` | dernier message, ou `null` |

`start` accepte aussi un corps JSON `{"exposure_s": 5.0}`, et répond 422 si la pose est hors
des limites de la caméra, 409 si la caméra n'est pas connectée. Un second `start` sans `stop`
ne lance pas de seconde boucle : il renvoie `{"already_running": true}`.

`imaging_loop.py` : `ImagingLoop.start(exposure_s)` est la seule commande de réglage. La boucle
tourne dans un fil, publie chaque message (`subscribe(fn)` pour le WebSocket, `latest` pour le
polling), et s'arrête sur erreur en publiant un dernier message porteur de `fault` — option
proposée par le contrat, que le frontend ignore aujourd'hui.

`mount_required: false` : cette boucle ne pilote pas la monture, le frontend peut donc
démarrer même si aucune monture n'est trouvée (il a été modifié pour lire ce champ).

## Tests

```bash
python -m pytest tests/test_frontend_image.py tests/test_imaging_pipeline.py \
                tests/test_imaging_loop.py                      # 13 + 15 + 10
```
