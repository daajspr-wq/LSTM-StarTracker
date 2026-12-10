"""dataset.py - chargement des nuits synthétiques + métriques en pixels (NumPy seulement)."""
import glob
import json

import numpy as np

from synth_nights import adaptive_scale, make_windows

L = 60


def load(root, split, stride=5):
    """Retourne X (W,60,9), Y (W,2), Y_clean (W,2), S (W,2) = échelle en pixels de chaque
    fenêtre (sert à convertir une erreur normalisée en pixels), N (W,) = index de nuit."""
    X, Y, Yc, S, N = [], [], [], [], []
    for k, f in enumerate(sorted(glob.glob(f"{root}/{split}/*.npz"))):
        night = dict(np.load(f))
        p = json.load(open(f.replace(".npz", ".json")))
        scale = adaptive_scale(night, p["calib_s"])
        x, y, yc, j = make_windows(night, p["worm_period_est_s"], scale, L=L,
                                   latency=p["latency"], stride=stride)
        if len(x) == 0:
            continue
        X.append(x); Y.append(y); Yc.append(yc); S.append(scale[j]); N.append(np.full(len(x), k))
    return (np.concatenate(X), np.concatenate(Y), np.concatenate(Yc),
            np.concatenate(S).astype(np.float32), np.concatenate(N))


def rms_px(pred, target, S):
    """RMS de l'erreur en PIXELS (pas en unités normalisées)."""
    return float(np.sqrt(np.mean(((pred - target) * S) ** 2)))


def report(name, pred, Y, Yc, S):
    print(f"  {name:<24s} vs cible bruitée {rms_px(pred, Y, S):6.3f} px | "
          f"vs cible sans bruit {rms_px(pred, Yc, S):6.3f} px")


def ridge_fit(X, Y, lam=1.0):
    A = np.concatenate([X.reshape(len(X), -1), np.ones((len(X), 1), np.float32)], axis=1)
    return np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ Y)


def ridge_predict(w, X):
    A = np.concatenate([X.reshape(len(X), -1), np.ones((len(X), 1), np.float32)], axis=1)
    return A @ w


def baselines(Xtr, Ytr, X, Y, Yc, S):
    """Trois références : moyenne de fenêtre, dernière position, régression linéaire."""
    report("moyenne de fenêtre (0)", np.zeros_like(Y), Y, Yc, S)
    report("dernière position", X[:, -1, :2], Y, Yc, S)
    report("régression linéaire", ridge_predict(ridge_fit(Xtr, Ytr), X), Y, Yc, S)
