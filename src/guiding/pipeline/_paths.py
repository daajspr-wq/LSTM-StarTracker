"""_paths.py - Makes the sibling folders importable (the repo uses flat imports).

    import _paths  # noqa: F401   (first import of every module in pipeline/)

After it, `import star_detection` (preprocessing/) and `import online_guider` (lstm/) work
from anywhere, as long as this folder (src/guiding/pipeline) is on sys.path.
"""
import os
import sys

_GUIDING = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _d in ("pipeline", "lstm", "preprocessing"):
    _p = os.path.join(_GUIDING, _d)
    if _p not in sys.path:
        sys.path.insert(0, _p)

LSTM_DIR = os.path.join(_GUIDING, "lstm")
DEFAULT_CKPT = os.path.join(LSTM_DIR, "drift_lstm.pt")
