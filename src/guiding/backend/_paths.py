"""_paths.py - rend importables les dossiers voisins (le projet utilise des imports plats).

    import _paths  # noqa: F401

Après ça, depuis n'importe où : `import star_detection` (preprocessing/), et les modules
`frame_io`, `imaging_pipeline`, `frontend_image`, `frontend_message` (preprocessing/ et
backend/). Même principe que pipeline/_paths.py de la branche mainLSTM.
"""
import os
import sys

_BACKEND = os.path.dirname(os.path.abspath(__file__))
_GUIDING = os.path.dirname(_BACKEND)

for _folder in (_BACKEND, "preprocessing", "lstm"):
    _path = os.path.join(_GUIDING, _folder)
    if os.path.isdir(_path) and _path not in sys.path:
        sys.path.insert(0, _path)

BACKEND_DIR = _BACKEND
