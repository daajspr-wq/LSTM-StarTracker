# Modèle LSTM de dérive (pipeline de suivi)

Prédiction de la dérive du champ d'étoiles à horizon de quelques secondes, pour piloter
la monture en avance de phase (latence compensée).

## Contenu

| Fichier | Rôle |
|---|---|
| `dataset.py` | Charge les nuits synthétiques, construit les fenêtres, calcule les métriques en pixels |
| `model.py` | `DriftLSTM` : 60 s x 9 features -> déplacement (dx, dy) normalisé |
| `train.py` | Pré-entraînement hors boucle, arrêt anticipé sur le RMS en pixels |
| `online_guider.py` | Rejoue le modèle en boucle fermée, causal (latence, échelle adaptative) |
| `requirements.txt` | `numpy>=1.24`, `torch>=2.4` |

## Pipeline

```
synth_nights.py   -> data/synth/{train,val,test}/*.npz  (nuits simulées + métadonnées .json)
       |
       v
dataset.py        -> fenêtres (W, 60, 9) + cibles + échelle px
       |
       v
train.py          -> drift_lstm.pt
       |
       v
closed_loop_eval.py  (avec online_guider.OnlineGuider)  -> score en boucle fermée
```

`interfaces.py` porte les constantes partagées (`FEATURES`, `WINDOW`, `INPUT_SIZE`,
`OUTPUT_SIZE`, `GRAD_CLIP_NORM`, `MAX_SHIFT_PX`, `DEADBAND_PX`, `clamp_correction`).

## Modules encore attendus

Ces cinq fichiers ne sont pas encore dans le dépôt et sont nécessaires pour exécuter le pipeline :

- `interfaces.py` — constantes et `clamp_correction()` (9 features, `WINDOW = 60`)
- `synth_nights.py` — génération des nuits, `make_windows`, `adaptive_scale`, `soft_clip`
- `star_matching.py` — doit exposer `ReferenceFrame` (version du modèle LSTM ; la version
  actuelle de `src/guiding/preprocessing/star_matching.py` n'a que `estimate_global_shift`
  et `match_stars`, elle ne suffit pas)
- `closed_loop_eval.py` — harnais d'évaluation en boucle fermée (`evaluate(...)`)
- les données `data/synth/` (ignorées par git, à regénérer localement)

## Utilisation

Les imports sont plats (`from interfaces import ...`) : lancer depuis ce dossier.

```bash
cd src/guiding/lstm
python train.py --data data/synth            # -> drift_lstm.pt
python closed_loop_eval.py --nights 300
```
