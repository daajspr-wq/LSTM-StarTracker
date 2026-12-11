"""evaluate.py - Closed-loop score of the LSTM against the baselines, on the test nights.

    python evaluate.py --ckpt drift_lstm.pt                    # LSTM vs P vs nothing
    python evaluate.py --ckpt drift_lstm.pt --adapt            # + online adaptation
    python evaluate.py --ckpt drift_lstm.pt --misalign 1.0     # robustness variants

Each test night is replayed with the controller INSIDE the loop (closed_loop_eval.evaluate),
so its corrections change what it sees next. Score = RMS of the TRUE error left on the
star, in pixels, after the first minute. --nights and --seed must match the generating run.
"""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from closed_loop_eval import NullGuider, PGuider, evaluate
from synth_nights import sample_params, split_map

DEFAULT_OPTS = dict(max_shift_px=25.0, lost_px=200.0, plate_scale=1.1, max_misalign_deg=1.0,
                    wind=False, stars=True, stars_mean=18.0, stars_sigma=5.0, latency=1,
                    ref_frac=0.5, ref_spread=3.0)


def night_params(seed, index, opts):
    """The parameters of night (seed, index) without simulating it. Used only for what the
    guider would know from the mount's datasheet: the worm period (with the 1% estimation
    error the dataset already includes)."""
    nrng = np.random.default_rng([seed, index])
    return sample_params(nrng, None, opts.get("ref_spread", 3.0), opts["max_shift_px"],
                         opts["lost_px"], opts["plate_scale"], opts["max_misalign_deg"],
                         opts["wind"])


_NET = {}


def _net(ckpt):
    if ckpt not in _NET:
        import torch
        torch.set_num_threads(1)
        from train import load_model
        _NET[ckpt] = load_model(ckpt).eval()
    return _NET[ckpt]


def make_factory(kind, seed, index, opts, ckpt=None, guider_latency=None, **kw):
    lat = opts["latency"] if guider_latency is None else guider_latency
    if kind == "none":
        return NullGuider
    if kind == "p":
        return lambda: PGuider(latency=lat)
    from online_guider import OnlineGuider
    worm = night_params(seed, index, opts)["worm_period_est_s"]
    net = _net(ckpt)
    return lambda: OnlineGuider(net=net, latency=lat, worm_period_s=worm,
                                adapt=(kind == "lstm_adapt"), **kw)


def _job(args):
    kind, seed, index, opts, ckpt, glat = args
    r = evaluate(make_factory(kind, seed, index, opts, ckpt, glat), seed, index, opts)
    r["kind"] = kind
    return r


def run(kinds, indices, seed, opts, ckpt=None, guider_latency=None, workers=2):
    jobs = [(k, seed, i, opts, ckpt, guider_latency) for k in kinds for i in indices]
    with ProcessPoolExecutor(workers) as ex:
        rows = list(ex.map(_job, jobs))
    return {k: [r for r in rows if r["kind"] == k] for k in kinds}


def summary(rows):
    rms = np.array([r["rms_px"] for r in rows])
    lost = sum(r["lost"] for r in rows)
    ok = [r["rms_px"] for r in rows if not r["lost"]]
    return {"rms_all": float(np.sqrt(np.mean(rms ** 2))),
            "rms_ok": float(np.sqrt(np.mean(np.square(ok)))) if ok else float("nan"),
            "median": float(np.median(rms)),
            "p95": float(np.mean([r["p95_px"] for r in rows])),
            "lost": int(lost), "n": len(rows)}


LABELS = {"none": "no correction", "p": "proportional (P)", "lstm": "LSTM",
          "lstm_adapt": "LSTM + online adaptation"}


def print_table(res, title=""):
    if title:
        print(f"\n{title}")
    print(f"  {'controller':28s} {'RMS px':>8s} {'median':>8s} {'p95 px':>8s} {'lost':>6s}")
    for k, rows in res.items():
        s = summary(rows)
        print(f"  {LABELS.get(k, k):28s} {s['rms_all']:8.2f} {s['median']:8.2f} "
              f"{s['p95']:8.2f} {s['lost']:3d}/{s['n']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="drift_lstm.pt")
    ap.add_argument("--nights", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--split", default="test")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--adapt", action="store_true")
    ap.add_argument("--misalign", type=float, default=None, help="max polar misalignment, deg")
    ap.add_argument("--latency", type=int, default=None, help="TRUE latency of the system")
    ap.add_argument("--guider-latency", type=int, default=None,
                    help="latency the guider BELIEVES (default: the true one)")
    ap.add_argument("--stars-mean", type=float, default=None)
    ap.add_argument("--wind", action="store_true")
    ap.add_argument("--kinds", default=None,
                    help="comma list among none,p,lstm,lstm_adapt (default: none,p,lstm[,lstm_adapt])")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 2)
    a = ap.parse_args()

    opts = dict(DEFAULT_OPTS)
    if a.misalign is not None: opts["max_misalign_deg"] = a.misalign
    if a.latency is not None: opts["latency"] = a.latency
    if a.stars_mean is not None: opts["stars_mean"] = a.stars_mean
    if a.wind: opts["wind"] = True
    sm = split_map(a.seed, a.nights)
    idx = sorted(i for i, s in sm.items() if s == a.split)
    if a.limit:
        idx = idx[:a.limit]
    kinds = a.kinds.split(",") if a.kinds else \
        ["none", "p", "lstm"] + (["lstm_adapt"] if a.adapt else [])
    res = run(kinds, idx, a.seed, opts, a.ckpt, a.guider_latency, a.workers)
    print_table(res, f"Closed loop, {a.split} nights ({len(idx)}), opts: "
                     f"misalign<={opts['max_misalign_deg']} deg, latency {opts['latency']}, "
                     f"stars~{opts['stars_mean']}, wind {opts['wind']}")


if __name__ == "__main__":
    main()
