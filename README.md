# LSTM-StarTracker

Application de suivi astronomique : elle pilote une monture et une caméra pour suivre un objet du ciel.

## Organisation du dépôt

| Dossier | Contenu |
|---|---|
| [`devices/`](devices/README.md) | Connexion à la monture et à la caméra (ASCOM Alpaca, Python) |
| [`src/guiding/preprocessing/`](src/guiding/preprocessing/) | Détection d'étoiles, appariement, image de référence (calibration dark/flat/bias) |
| [`src/guiding/lstm/`](src/guiding/lstm/README.md) | Modèle LSTM de dérive : dataset, entraînement, guidage en boucle fermée |
| [`src/guiding/backend/`](src/guiding/backend/README.md) | Serveur HTTP/WebSocket + boucle d'imagerie (`start(exposure_s)`) et format des messages |
| `tests/` | Tests unitaires du prétraitement, du format frontend, de la boucle et du serveur |

## Chaîne de traitement

```
caméra ──► preprocessing (calibration, détection, appariement) ──► erreur de pointage (dx, dy)
                                                                        │
                                        LSTM (prédiction de la dérive) ◄┘
                                                    │
                                                    ▼
                                    monture (correction envoyée via devices/)
```

Le modèle prédit le déplacement du champ à quelques secondes d'avance pour compenser la
latence de la monture et de la caméra. Détails : [`src/guiding/lstm/README.md`](src/guiding/lstm/README.md).

## Installation

- Couche matériel : voir [`devices/README.md`](devices/README.md) (ASCOM 7, `alpyca`).
- Modèle LSTM : `pip install -r src/guiding/lstm/requirements.txt` (`numpy`, `torch`).
- Backend imagerie : `pip install -r src/guiding/backend/requirements.txt` (`fastapi`, `uvicorn`, `scipy`, `pillow`).
- Prétraitement : `numpy`, `scipy` ; tests avec `python -m pytest tests/`.

## Lancer une session d'imagerie

```bash
cd src/guiding/backend
python server.py                                        # caméra ASCOM, port 8000
STARTRACKER_CAMERA=simulated python server.py           # sans matériel

# dans un autre terminal
python star_tracker_frontend.py --backend http://localhost:8000
```

Connect, puis le temps de pose, puis Start : le frontend appelle
`POST /api/guiding/start?exposure=5.0` et reçoit une image + les étoiles détectées à chaque pose.
