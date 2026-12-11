# Backend matériel (caméra réelle + pipeline LSTM)

Le même protocole que `pipeline/backend.py` (simulation), mais branché sur la vraie caméra.
Le seul réglage envoyé par le frontend est le **temps de pose**.

```
camera.expose(exposure_s) ─► FITS ─► frame_io ─► GuidingPipeline.step(image)
                                                                     │
                          frontend_adapter.to_frontend(status, ...) ◄─┘
                                    │ + health + exposure_s
                                    ▼
                          WS /ws/guiding · GET /api/guiding/latest
```

| Fichier | Rôle |
|---|---|
| `server.py` | FastAPI : les 6 routes du contrat, `start?exposure=…`, diffusion WebSocket |
| `imaging_loop.py` | la boucle : pose → `GuidingPipeline` → message ; `start(exposure_s)`, `stop`, `latest`, `subscribe` ; caméra réelle (`DevicesCamera`) ou simulée (`SimulatedCamera`) |
| `health.py` | feu vert / orange / rouge calculé sur le statut du pipeline |
| `devices_bridge.py` | seul import de `devices/startracker_devices` (paresseux : `alpyca` n'est requis qu'à la connexion) |
| `_bootstrap.py` | met `preprocessing/`, `lstm/`, `pipeline/` sur `sys.path` (imports plats du projet) |

## Lancer

```bash
pip install -r src/guiding/backend/requirements.txt
cd src/guiding/backend
python server.py                                    # caméra ASCOM (découverte locale)
STARTRACKER_CAMERA=simulated python server.py       # même serveur, poses simulées
```

Puis, à la racine : `python star_tracker_frontend.py --backend http://localhost:8000`.
`Connect`, choisir la pose, `Start guiding` → `POST /api/guiding/start?exposure=5.0`.

## Routes

| Route | Réponse |
|---|---|
| `POST /api/connect` | `{"camera": bool, "mount": bool, "mount_required": false, "controller": "lstm", "exposure_s": 1.0}` |
| `POST /api/guiding/start?exposure=5.0` | `{"guiding": true, "exposure_s": 5.0, "already_running": false, "controller": "lstm"}` — 409 caméra non connectée, 422 pose hors limites, 500 pipeline indisponible (torch/checkpoint) |
| `POST /api/guiding/stop` | `{"guiding": false, "frames": N}` |
| `WS /ws/guiding` | un message par pose |
| `GET /api/status` | caméra, monture, guiding, contrôleur, pose |
| `GET /api/guiding/latest` | dernier message, ou `null` |

## Variables d'environnement

| Variable | Défaut | Effet |
|---|---|---|
| `STARTRACKER_CAMERA` | `devices` | `simulated` pour tourner sans matériel |
| `STARTRACKER_CONTROLLER` | `lstm` | `lstm_adapt`, `p` (proportionnel), `none` (mesure seule) |
| `STARTRACKER_PLATE_SCALE` | `1.1` | arcsec/px : convertit la correction en `command` (arcsec) |
| `STARTRACKER_WORM_PERIOD` | `600` | période du ver sans fin, entrée du LSTM |
| `STARTRACKER_LATENCY` | `1` | trames entre pose et correction appliquée |
| `STARTRACKER_IMAGE_EVERY` | `1` | envoyer l'image tous les N messages (0 = jamais) |
| `STARTRACKER_IMAGE_SCALE` | `1.0` | réduire l'image (les coordonnées suivent) |
| `STARTRACKER_CAMERA_ANGLE` | — | angle caméra/monture en degrés, pour tourner `command` en RA/Dec |
| `STARTRACKER_ASCOM` | — | serveur ASCOM `hôte:port` au lieu de la découverte locale |

## Ce que le message contient

Produit par `pipeline/frontend_adapter.to_frontend` : `iteration`, `timestamp`, `image`,
`stars`, `guide_star`, `target`, `error`, `prediction`, `command` (arcsec), `lstm_loss`,
`loop_time_ms`, plus `state`, `message`, `command_px`, `command_axes`, `n_matched`.
Ce backend ajoute `health` (feu tricolore, hors contrat) et `exposure_s`.

## Limites connues

- **La monture n'est pas pilotée** : `command` est calculé et affiché, mais aucune impulsion
  n'est envoyée. Il faut la calibration caméra-monture (angle, sens, cadence de guidage) pour
  convertir les pixels en impulsions `pulse_guide` — c'est le travail de `devices/`.
- `mount_required: false` est un champ **hors contrat** : la boucle d'imagerie fonctionne sans
  monture, le frontend l'accepte et active `Start guiding` avec la seule caméra.
- Aucun essai sur le ciel : la caméra réelle n'a pas tourné ici (`alpyca` absent de
  l'environnement de développement).

## Tests

```bash
python -m pytest tests/test_frame_io.py tests/test_imaging_loop.py -q
```
