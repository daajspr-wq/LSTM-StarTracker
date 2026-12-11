"""_bootstrap.py - rend importables les dossiers voisins (le projet utilise des imports plats).

    import _bootstrap  # noqa: F401

Après ça, depuis n'importe où : `frame_io` et `star_detection` (preprocessing/),
`online_guider`/`features`/`reference_frame` (lstm/), `guiding_pipeline`, `frontend_adapter`
et `_paths` (pipeline/).

Attention au nom : `pipeline/_paths.py` existe déjà et définit DEFAULT_CKPT ; deux modules
du même nom dans le même interpréteur se masquent (c'était le cas d'une version précédente
de ce fichier, appelée `_paths.py`). D'où `_bootstrap`.
"""
import os
import sys

_BACKEND = os.path.dirname(os.path.abspath(__file__))
_GUIDING = os.path.dirname(_BACKEND)

for _folder in (_BACKEND, "preprocessing", "lstm", "pipeline"):
    _path = os.path.join(_GUIDING, _folder)
    if os.path.isdir(_path) and _path not in sys.path:
        sys.path.insert(0, _path)

BACKEND_DIR = _BACKEND
