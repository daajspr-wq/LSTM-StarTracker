"""dagger.py - Closed-loop retraining: the LSTM learns from nights it flew itself.

Why: the dataset was generated with a simple data policy (P controller, random, none) in
the loop. Once the LSTM drives, the corrections, and therefore the inputs it sees, follow a
different distribution. The target (where the star would be with no new correction) is
physics and does not depend on who drives, so nights flown by the LSTM can be labelled
exactly and added to the training set (the DAgger idea: train on the states your own
policy visits).

    python dagger.py --ckpt drift_lstm.pt --iters 3 --nights-per-iter 120

Each iteration: fly `nights-per-iter` TRAINING nights with the current network (plus a small
dither, so the data is not only its own exact trajectory), turn them into windows with
features.night_windows, add them to everything collected so far, fine-tune, score on the
VALIDATION nights in closed loop. The best iteration is kept (test nights are never used).
"""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from evaluate import DEFAULT_OPTS, night_params, run, summary
from features import night_windows
from interfaces import clamp_correction
from synth_nights import make_night, split_map

_NET = {}


class Dithered:
    def __init__(self, inner, sigma, rng):
        self.inner, self.sigma, self.rng = inner, sigma, rng
        self.ref = None

    def step(self, m):
        dx, dy = self.inner.step(m)
        if self.inner.fs.window() is None:         # not guiding yet: leave it alone
            return dx, dy
        # the guider must know what was really sent, or its open-loop reconstruction breaks
        out = np.array(clamp_correction(dx + self.rng.normal(0, self.sigma),
                                        dy + self.rng.normal(0, self.sigma),
                                        self.inner.max_shift, self.inner.deadband))
        self.inner.total_sent = self.inner.total_sent - self.inner.sent[-1] + out
        self.inner.sent[-1] = out
        return float(out[0]), float(out[1])


def _fly(args):
    ckpt, seed, idx, opts, dither = args
    import torch
    torch.set_num_threads(1)
    from online_guider import OnlineGuider
    from train import load_model
    if ckpt not in _NET:
        _NET[ckpt] = load_model(ckpt).eval()
    worm = night_params(seed, idx, opts)["worm_period_est_s"]
    rng = np.random.default_rng([seed, idx, 7])
    g = Dithered(OnlineGuider(net=_NET[ckpt], latency=opts["latency"], worm_period_s=worm),
                 dither * rng.uniform(0, 1), rng)
    night, p = make_night(seed, idx, opts, guider=g)
    X, Y, _, _, _ = night_windows(night, worm, opts["latency"], stride=5)
    return X, Y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="drift_lstm.pt")
    ap.add_argument("--data", default="data/synth")
    ap.add_argument("--nights", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--iters", type=int, default=3)
    ap.add_argument("--nights-per-iter", type=int, default=120)
    ap.add_argument("--dither", type=float, default=0.5, help="px, max std of the added dither")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--out-dir", default="dagger")
    ap.add_argument("--reuse", action="store_true", help="reuse flights saved by a previous run")
    ap.add_argument("--skip-iter0", type=float, default=None,
                    help="known VAL RMS of --ckpt, to skip re-scoring it")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 2)
    a = ap.parse_args()

    import torch
    from dataset import load
    from train import fit, load_model, save_model
    os.makedirs(a.out_dir, exist_ok=True)
    opts = dict(DEFAULT_OPTS)
    sm = split_map(a.seed, a.nights)
    train_idx = sorted(i for i, s in sm.items() if s == "train")
    val_idx = sorted(i for i, s in sm.items() if s == "val")

    Xtr, Ytr, _, _, _ = load(a.data, "train", 5)
    Xva, Yva, _, Sva, _ = load(a.data, "val", 5)

    def val_score(ck):
        return summary(run(["lstm"], val_idx, a.seed, opts, ck, workers=a.workers)["lstm"])

    best_ck = a.ckpt
    best = ({"rms_all": a.skip_iter0, "median": float("nan"), "lost": 0}
            if a.skip_iter0 is not None else val_score(a.ckpt))
    print(f"iteration 0 ({a.ckpt}): closed-loop VAL RMS {best['rms_all']:.3f} px, "
          f"median {best['median']:.3f}, lost {best['lost']}", flush=True)
    cur = a.ckpt
    rng = np.random.default_rng(a.seed)
    XA, YA = [], []
    for it in range(1, a.iters + 1):
        idx = rng.choice(train_idx, size=min(a.nights_per_iter, len(train_idx)), replace=False)
        saved = os.path.join(a.out_dir, f"windows_iter{it}.npz")
        if a.reuse and os.path.exists(saved):            # flights of a previous run
            z = np.load(saved); Xn, Yn = z["X"], z["Y"]
        else:
            with ProcessPoolExecutor(a.workers) as ex:
                res = list(ex.map(_fly, [(cur, a.seed, int(i), opts, a.dither) for i in idx]))
            Xn = np.concatenate([r[0] for r in res if len(r[0])])
            Yn = np.concatenate([r[1] for r in res if len(r[1])])
            np.savez_compressed(saved, X=Xn, Y=Yn)
        XA.append(Xn); YA.append(Yn)
        X = np.concatenate([Xtr] + XA); Y = np.concatenate([Ytr] + YA)
        print(f"iteration {it}: +{len(Xn)} windows flown by the LSTM, training on {len(X)}",
              flush=True)
        torch.manual_seed(it)
        model = load_model(cur)
        fit(model, X, Y, Xva, Yva, Sva, epochs=a.epochs, patience=a.epochs, batch=512,
            lr=5e-4, log=lambda s: None, keep_last=True)
        ck = os.path.join(a.out_dir, f"drift_lstm_iter{it}.pt")
        save_model(model, model.lstm.hidden_size, ck, {"dagger_iter": it})
        s = val_score(ck)
        print(f"iteration {it}: closed-loop VAL RMS {s['rms_all']:.3f} px, "
              f"median {s['median']:.3f}, lost {s['lost']}", flush=True)
        cur = ck
        if s["rms_all"] < best["rms_all"]:
            best, best_ck = s, ck
    print(f"best: {best_ck} (VAL RMS {best['rms_all']:.3f} px)")
    open(os.path.join(a.out_dir, "best.txt"), "w").write(best_ck + "\n")


if __name__ == "__main__":
    main()
