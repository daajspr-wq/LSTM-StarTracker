"""online_guider.py - fait piloter le LSTM pré-entraîné dans closed_loop_eval.

    from online_guider import OnlineGuider
    from closed_loop_eval import evaluate
    evaluate(lambda: OnlineGuider("drift_lstm.pt"), seed=101, index=6, opts=opts)

Reproduit côté « nuit » exactement les fenêtres de synth_nights.make_windows, en causal :
 - frame 0 = référence, jamais une mesure ;
 - ol_obs = e_obs + corrections déjà APPLIQUÉES (u_app, retard `latency` compris) ;
 - correction = moyenne_fenêtre + prédiction * échelle - somme de tout ce qui a été envoyé.
Pas encore d'apprentissage en ligne : poids figés (à ajouter ensuite, après l'envoi de la correction).

Limite connue : l'échelle adaptative est recalculée ici de façon strictement causale
(adaptive_scale d'entraînement regarde ~30 s « devant » via sa moyenne centrée, et utilise
calib_s, inconnu en vrai nuit). Si le score en boucle fermée est moins bon que prévu,
c'est le premier suspect : ré-entraîner avec cette même fonction d'échelle.
"""
import numpy as np

from interfaces import clamp_correction, DEADBAND_PX, MAX_SHIFT_PX
from star_matching import ReferenceFrame
from synth_nights import soft_clip

L = 60
SAT_AMP = 60000.0


class OnlineGuider:
    def __init__(self, ckpt=None, latency=1, worm_period_s=570.0, max_shift_px=MAX_SHIFT_PX,
                 deadband_px=DEADBAND_PX, predict=None):
        """predict(x: (1,60,9) float32) -> (2,) permet de tester sans torch."""
        self.latency, self.worm = latency, worm_period_s
        self.max_shift, self.deadband = max_shift_px, deadband_px
        if predict is None:
            import torch
            from model import DriftLSTM
            c = torch.load(ckpt, map_location="cpu")
            net = DriftLSTM(hidden_size=c["hidden_size"])
            net.load_state_dict(c["model_state_dict"]); net.eval()

            def predict(x):
                with torch.no_grad():
                    return net(torch.from_numpy(x)).numpy()[0]
        self.predict = predict
        self.ref = None
        self.k = 0
        self.sent, self.total_sent, self.cum_applied = [], np.zeros(2), np.zeros(2)
        self.ol, self.u_hist, self.dt, self.t, self.sat = [], [], [], [], []
        self.scale = None
        self.scale_hist = []
        self.name = "LSTM"

    # ---- échelle causale -----------------------------------------------------------
    def _bootstrap_scale(self, ol):
        ok = ~np.isnan(ol).any(axis=1)
        t = np.arange(len(ol))[ok]
        s = []
        for a in (0, 1):
            r = ol[ok, a] - np.polyval(np.polyfit(t, ol[ok, a], 2), t)
            s.append(1.4826 * np.median(np.abs(r - np.median(r))))
        return np.maximum(np.array(s), 0.05)

    def _rolling_scale(self, ol):
        ok = ~np.isnan(ol).any(axis=1)
        if ok.sum() < L:
            return None
        k = np.ones(L) / L
        devs = []
        for a in (0, 1):
            x = ol[:, a].copy()
            x[~ok] = np.nanmean(x[ok][:L])
            m = np.convolve(x, k, mode="valid")
            devs.append(x[L // 2: L // 2 + len(m)] - m)
        dev = np.column_stack(devs)
        d = dev[ok[L // 2: L // 2 + len(dev)]]
        if len(d) < L:
            return None
        return np.maximum(1.4826 * np.median(np.abs(d - np.median(d, axis=0)), axis=0), 0.05)

    # ---- une seconde de guidage --------------------------------------------------------
    def step(self, m):
        k, lat = self.k, self.latency
        self.k += 1

        # corrections déjà appliquées avant la frame k (la dernière envoyée arrive `lat` frames plus tard)
        if k - 1 - lat >= 0:
            self.cum_applied = self.cum_applied + self.sent[k - 1 - lat]
        u_applied = self.sent[k - lat] if k >= lat else np.zeros(2)

        if self.ref is None:                       # frame 0 : référence, pas une mesure
            self.ref = ReferenceFrame(m.stars)
            self.t0 = m.t
            e, valid, dt = None, False, 1.0
        else:
            o = self.ref.offset_of(m.stars)
            e, valid, dt = (np.array([o.dx, o.dy]), True, m.t - self.t[-1]) if o.valid \
                else (None, False, m.t - self.t[-1])
        self.t.append(m.t)
        self.dt.append(dt)
        self.sat.append(float(any(s.get("amp", 0) >= SAT_AMP for s in m.stars)))
        self.ol.append(e + self.cum_applied if valid else np.full(2, np.nan))
        self.u_hist.append(u_applied)

        out = np.zeros(2)
        if k >= L - 1:
            out = self._predict_correction(k)
        self.sent.append(out)
        self.total_sent = self.total_sent + out
        # on garde la même valeur que celle réellement envoyée
        return float(out[0]), float(out[1])

    def _predict_correction(self, k):
        ol_all = np.asarray(self.ol)
        w = ol_all[k - L + 1:k + 1]
        ok = ~np.isnan(w).any(axis=1)
        if ok.sum() < L // 2:
            self.scale_hist.append(self.scale if self.scale is not None else np.ones(2))
            return np.zeros(2)

        if self.scale is None:
            self.scale = self._bootstrap_scale(ol_all[:k + 1])
        elif k >= L and k % 60 == 0:
            s = self._rolling_scale(ol_all[:k + 1])
            if s is not None:
                self.scale = s
        # l'échelle de chaque frame de la fenêtre (comme sc_all dans make_windows)
        while len(self.scale_hist) <= k:
            self.scale_hist.append(self.scale)
        sc = self.scale

        ref = w[ok].mean(axis=0)
        rel = soft_clip(np.where(ok[:, None], (w - ref) / sc, 0.0))
        idx = slice(k - L + 1, k + 1)
        u = soft_clip(np.asarray(self.u_hist[idx]) / np.asarray(self.scale_hist[idx]))
        t = np.asarray(self.t[idx]) - self.t0
        ph = 2 * np.pi * t / self.worm
        x = np.column_stack([rel, u, np.asarray(self.dt[idx]), np.sin(ph), np.cos(ph),
                             np.asarray(self.sat[idx]), ok.astype(float)]).astype(np.float32)

        y_hat = np.asarray(self.predict(x[None]), float).reshape(2)
        want = ref + y_hat * sc - self.total_sent
        return np.array(clamp_correction(want[0], want[1], self.max_shift, self.deadband))
