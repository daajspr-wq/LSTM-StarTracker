"""dataset.py - Loads the synthetic nights and builds the training windows (NumPy only).

Windows are built with features.FeatureState, the same code the live guider uses, so the
inputs at training time and on the sky are identical by construction.
"""
import glob
import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from features import night_windows


def _one(args):
    f, stride = args
    night = dict(np.load(f))
    p = json.load(open(f.replace(".npz", ".json")))
    x, y, yc, s, j = night_windows(night, p["worm_period_est_s"], p["latency"], stride)
    return x, y, yc, s


def load(root, split, stride=5, workers=2):
    """X (W,60,9), Y (W,2), Y_clean (W,2), S (W,2) = scale in px of each window
    (converts a normalised error to pixels), N (W,) = night number."""
    files = sorted(glob.glob(f"{root}/{split}/*.npz"))
    if not files:
        raise FileNotFoundError(f"no nights in {root}/{split}")
    with ProcessPoolExecutor(workers) as ex:
        res = list(ex.map(_one, [(f, stride) for f in files]))
    X, Y, Yc, S, N = [], [], [], [], []
    for k, (x, y, yc, s) in enumerate(res):
        if len(x):
            X.append(x); Y.append(y); Yc.append(yc); S.append(s); N.append(np.full(len(x), k))
    return (np.concatenate(X), np.concatenate(Y), np.concatenate(Yc),
            np.concatenate(S), np.concatenate(N))


def rms_px(pred, target, S):
    """RMS error in PIXELS (not in normalised units)."""
    return float(np.sqrt(np.mean(((pred - target) * S) ** 2)))


def report(name, pred, Y, Yc, S):
    print(f"  {name:<26s} vs noisy target {rms_px(pred, Y, S):6.3f} px | "
          f"vs true position {rms_px(pred, Yc, S):6.3f} px")


def ridge_fit(X, Y, lam=1.0):
    A = np.concatenate([X.reshape(len(X), -1), np.ones((len(X), 1), np.float32)], axis=1)
    return np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ Y)


def ridge_predict(w, X):
    A = np.concatenate([X.reshape(len(X), -1), np.ones((len(X), 1), np.float32)], axis=1)
    return A @ w


def baselines(Xtr, Ytr, X, Y, Yc, S):
    """Three references: window mean, last position, linear regression."""
    report("window mean (0)", np.zeros_like(Y), Y, Yc, S)
    report("last position", X[:, -1, :2], Y, Yc, S)
    report("linear regression", ridge_predict(ridge_fit(Xtr, Ytr), X), Y, Yc, S)
