"""
features.py - The ONE place where the network inputs are built, frame by frame.

Both the training set and the live guider go through FeatureState, so what the network sees
at training time is, by construction, exactly what it will see on the sky:

    training : replay a recorded night  ->  push(t, e_obs, u_applied, sat) for every frame
    live     : OnlineGuider.step()      ->  push(...) with the measurement it just received

Everything is causal (only the past is used). This replaces the previous pair
adaptive_scale (training, centred mean, needs calib_s) / _rolling_scale (guider), which
did not compute the same scale and was the first suspect for a closed-loop gap.

Units: pixels, sensor axes x/y. Window L = 60 frames, 9 features (interfaces.FEATURES):
    ol_x, ol_y   open-loop position relative to the window mean, / scale, soft-clipped
    u_x, u_y     correction applied at that frame, / scale of that frame, soft-clipped
    dt           seconds since the previous frame
    worm_sin/cos phase of the worm gear (period known from the mount)
    sat          a star hit the sensor ceiling
    valid        the frame produced a measurement
Target (training only): y = (ol[j + latency + 1] - window mean) / scale
"""
import numpy as np

from interfaces import WINDOW as L

SOFT_KNEE = 5.0
SCALE_FLOOR = 0.05          # px: never divide by less than this
SCALE_EVERY = 60            # frames between scale updates
SCALE_MEMORY = 1800         # frames of history used for the scale (30 min): adapts during the night
MIN_VALID = 10              # a window needs at least this many measured frames out of 60.
                            # Was 30: with few stars (half the frames unmatched) the guider then
                            # fell silent for minutes and the star drifted away (test, 8 stars).


def soft_clip(x, knee=SOFT_KNEE):
    return knee * np.tanh(x / knee)


class FeatureState:
    def __init__(self, worm_period_s: float, latency: int = 1):
        self.worm = float(worm_period_s)
        self.latency = latency
        self.t, self.dt, self.ol, self.u, self.sat, self.scale = [], [], [], [], [], []
        self.cum = np.zeros(2)          # corrections applied BEFORE the current frame
        self.cur_scale = None
        self.dev = []                   # ol - trailing window mean, for the scale

    # ---------------------------------------------------------------------------------
    def push(self, t, e_obs, u_applied, sat):
        """One frame. e_obs: measured error (2,) or None/NaN if no measurement.
        u_applied: correction applied AT this frame (takes effect before the next one)."""
        k = len(self.t)
        self.dt.append(1.0 if k == 0 else float(t - self.t[-1]))
        self.t.append(float(t))
        e = None if e_obs is None else np.asarray(e_obs, float)
        ok = e is not None and np.all(np.isfinite(e))
        self.ol.append(e + self.cum if ok else np.full(2, np.nan))
        u = np.asarray(u_applied, float)
        self.u.append(u)
        self.cum = self.cum + u
        self.sat.append(float(sat))
        self._update_scale()
        self.scale.append(self.cur_scale if self.cur_scale is not None else np.ones(2))

    def _update_scale(self):
        k = len(self.ol) - 1
        w = np.asarray(self.ol[max(0, k - L + 1):k + 1])
        okw = np.isfinite(w).all(axis=1)
        if np.isfinite(self.ol[k]).all() and okw.sum() >= MIN_VALID:
            self.dev.append(self.ol[k] - w[okw].mean(axis=0))
        if self.cur_scale is None:
            if len(self.dev) >= L // 2:                        # first estimate (30 points)
                self.cur_scale = self._mad(self.dev)
        elif k % SCALE_EVERY == 0:
            self.cur_scale = self._mad(self.dev[-SCALE_MEMORY:])

    @staticmethod
    def _mad(d):
        d = np.asarray(d)
        return np.maximum(1.4826 * np.median(np.abs(d - np.median(d, axis=0)), axis=0),
                          SCALE_FLOOR)

    # ---------------------------------------------------------------------------------
    def window(self, j=None):
        """Input window ending at frame j (default: the latest).
        Returns (x (L, 9) float32, ref (2,) px, scale (2,) px), or None if not usable."""
        j = len(self.t) - 1 if j is None else j
        if j < L - 1 or self.cur_scale is None:
            return None
        sl = slice(j - L + 1, j + 1)
        w = np.asarray(self.ol[sl])
        ok = np.isfinite(w).all(axis=1)
        if ok.sum() < MIN_VALID:
            return None
        sc = self.scale[j]
        ref = w[ok].mean(axis=0)
        rel = soft_clip(np.where(ok[:, None], (w - ref) / sc, 0.0))
        u = soft_clip(np.asarray(self.u[sl]) / np.asarray(self.scale[sl]))
        ph = 2 * np.pi * np.asarray(self.t[sl]) / self.worm
        x = np.column_stack([rel, u, np.asarray(self.dt[sl]), np.sin(ph), np.cos(ph),
                             np.asarray(self.sat[sl]), ok.astype(float)])
        return x.astype(np.float32), ref, sc

    def target(self, j):
        """Training target for the window ending at j, or None if not observed (yet)."""
        h = self.latency + 1
        if j + h >= len(self.ol) or not np.isfinite(self.ol[j + h]).all():
            return None
        w = self.window(j)
        if w is None:
            return None
        _, ref, sc = w
        return ((self.ol[j + h] - ref) / sc).astype(np.float32)


def night_windows(night: dict, worm_period_s: float, latency: int = 1, stride: int = 5,
                  start: int = 0):
    """Replays a recorded night through FeatureState and returns the training windows.
    X (W, L, 9), Y (W, 2), Yclean (W, 2) [same target from the TRUE position, evaluation
    only], S (W, 2) scale in px, J (W,) frame index."""
    fs = FeatureState(worm_period_s, latency)
    n = len(night["t"])
    for i in range(n):
        fs.push(night["t"][i], night["e_obs"][i], night["u_app"][i], night["sat"][i])
    cum_prev = np.vstack([np.zeros((1, 2)), np.cumsum(night["u_app"], axis=0)[:-1]])
    d = night["e_true"] + cum_prev                     # open-loop position without noise
    h = latency + 1
    X, Y, Yc, S, J = [], [], [], [], []
    for j in range(max(L - 1, start), n - h, stride):
        y = fs.target(j)
        if y is None:
            continue
        x, ref, sc = fs.window(j)
        # what is left on the star if the network predicted perfectly: the true position
        # relative to the (noisy) window mean the correction is built from
        X.append(x); Y.append(y); Yc.append(((d[j + h] - ref) / sc).astype(np.float32))
        S.append(sc.astype(np.float32)); J.append(j)
    if not X:
        z = np.zeros((0, L, 9), np.float32)
        return z, np.zeros((0, 2), np.float32), np.zeros((0, 2), np.float32), \
            np.zeros((0, 2), np.float32), np.zeros(0, int)
    return (np.asarray(X), np.asarray(Y), np.asarray(Yc), np.asarray(S), np.asarray(J))
