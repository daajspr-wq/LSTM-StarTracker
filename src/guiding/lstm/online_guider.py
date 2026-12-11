"""online_guider.py - The pre-trained LSTM driving the mount, one step per second.

    from online_guider import OnlineGuider
    g = OnlineGuider("drift_lstm.pt", worm_period_s=480.0)
    dx, dy = g.step(measurement)          # measurement = interfaces.Measurement(t, stars)
    dx, dy = g.step_offset(t, (ex, ey))   # or: pointing error already measured, px

Causal, frame by frame:
 - frame 0 = reference (reference_frame.ReferenceFrame), never a measurement;
 - inputs built by features.FeatureState, the same code used to build the training set;
 - correction = window mean + prediction * scale - everything already sent, then clamp.

Online adaptation (adapt=True): once a few minutes of the night have been seen, the
network keeps learning on THIS night. Every `adapt_every` seconds it takes the windows whose
target is now known (the star position latency+1 frames later has been measured) and does
a few gradient steps, with a pull towards the pre-trained weights so it cannot drift away
from what it learnt on hundreds of nights. Inference never waits for it: on the real system
this runs after the correction has been sent.
"""
import copy

import numpy as np

from features import FeatureState
from interfaces import clamp_correction, DEADBAND_PX, MAX_SHIFT_PX, WINDOW as L
from reference_frame import ReferenceFrame

SAT_AMP = 60000.0


class OnlineGuider:
    def __init__(self, ckpt=None, latency=1, worm_period_s=600.0, max_shift_px=MAX_SHIFT_PX,
                 deadband_px=DEADBAND_PX, predict=None, net=None, adapt=False,
                 adapt_start=180, adapt_every=60, adapt_steps=10, adapt_lr=3e-4,
                 adapt_memory=900, adapt_anchor=1e-2):
        """ckpt: checkpoint path, or net: an already loaded DriftLSTM (shared, read-only),
        or predict(x (1,60,9)) -> (2,) to test without torch."""
        self.latency = latency
        self.max_shift, self.deadband = max_shift_px, deadband_px
        self.fs = FeatureState(worm_period_s, latency)
        self.adapt = adapt
        self.net = None
        if predict is None:
            import torch
            self.torch = torch
            if net is None:
                from model import DriftLSTM
                c = torch.load(ckpt, map_location="cpu")
                net = DriftLSTM(hidden_size=c["hidden_size"])
                net.load_state_dict(c["model_state_dict"])
            if adapt:                       # every night adapts its own copy
                net = copy.deepcopy(net)
                self.anchor = [p.detach().clone() for p in net.parameters()]
                self.opt = torch.optim.Adam(net.parameters(), lr=adapt_lr)
            net.eval()
            self.net = net

            def predict(x):
                with torch.no_grad():
                    return net(torch.from_numpy(x)).numpy()[0]
        self.predict = predict
        self.adapt_start, self.adapt_every = adapt_start, adapt_every
        self.adapt_steps, self.adapt_memory, self.adapt_anchor = adapt_steps, adapt_memory, adapt_anchor
        self.ref = None
        self.k = 0
        self.sent, self.total_sent = [], np.zeros(2)
        self.name = "LSTM" + (" + online adaptation" if adapt else "")

    def step(self, m):
        """m = interfaces.Measurement(t, stars). Matches the stars against frame 0 with
        reference_frame.ReferenceFrame, then calls step_offset()."""
        e = None
        if self.ref is None:                       # frame 0: reference, not a measurement
            self.ref = ReferenceFrame(m.stars)
        else:
            o = self.ref.offset_of(m.stars)
            if o.valid:
                e = np.array([o.dx, o.dy])
        sat = any(s.get("amp", 0) >= SAT_AMP for s in m.stars)
        return self.step_offset(m.t, e, sat)

    def step_offset(self, t, e, sat=False):
        """One second, when the pointing error has already been measured elsewhere
        (e.g. by the repo's preprocessing in pipeline/guiding_pipeline.py).
        t: time in s. e: (dx, dy) in px relative to frame 0, or None if this frame gave no
        measurement (frame 0 itself is passed as None). Returns the correction (dx, dy) px."""
        k, lat = self.k, self.latency
        self.k += 1
        # the correction applied AT frame k is the one sent `lat` steps earlier
        u_applied = self.sent[k - lat] if k >= lat else np.zeros(2)
        self.fs.push(t, e, u_applied, sat)

        out = np.zeros(2)
        w = self.fs.window()
        if w is not None:
            x, ref, sc = w
            y_hat = np.asarray(self.predict(x[None]), float).reshape(2)
            want = ref + y_hat * sc - self.total_sent
            out = np.array(clamp_correction(want[0], want[1], self.max_shift, self.deadband))
        self.sent.append(out)
        self.total_sent = self.total_sent + out
        if self.adapt and self.net is not None and k >= self.adapt_start \
                and k % self.adapt_every == 0:
            self._adapt(k)
        return float(out[0]), float(out[1])

    def _adapt(self, k):
        torch = self.torch
        h = self.latency + 1
        js = range(max(L - 1, k - self.adapt_memory), k - h + 1, 2)
        X, Y = [], []
        for j in js:
            y = self.fs.target(j)
            if y is not None:
                X.append(self.fs.window(j)[0]); Y.append(y)
        if len(X) < 30:
            return
        X = torch.from_numpy(np.asarray(X)); Y = torch.from_numpy(np.asarray(Y))
        net = self.net
        net.train()
        for _ in range(self.adapt_steps):
            self.opt.zero_grad()
            loss = torch.nn.functional.huber_loss(net(X), Y, delta=1.0)
            loss = loss + self.adapt_anchor * sum(((p - a) ** 2).sum()
                                                 for p, a in zip(net.parameters(), self.anchor))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            self.opt.step()
        net.eval()
