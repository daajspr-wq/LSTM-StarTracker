#!/usr/bin/env python3
"""
end_to_end.py - The whole guiding chain on a simulated night, with images in the loop.

    simulated camera image ─► GuidingPipeline.step(image)          (guiding_pipeline.py)
         ▲                      calibration ─► detect_stars ─► match_stars ─► LSTM
         │                                                                     │
         └──────────── simulated mount ◄──────── correction (dx, dy) px ◄──────┘

The pipeline is exactly the one the frontend calls: it only receives images and does not
know it is a simulation. The simulator (lstm/synth_nights.py) provides the physics, i.e. the
TRUE position of every star at every second (polar misalignment drift, worm periodic error,
field rotation, seeing, backlash, gain error of the mount), and image_model.py draws the
1280x960 frame (Maxime's image model). Because the truth is known, every stage is scored.

    python end_to_end.py                               # LSTM, test night 101 of seed 0, 10 min
    python end_to_end.py --controller p --minutes 20   # proportional controller instead
    python end_to_end.py --controller none             # what the night does uncorrected
    python end_to_end.py --save-every 60               # also write the images (PNG 16-bit)
    python end_to_end.py --json                        # also write status.jsonl (frontend feed)

Outputs (in --out): log.csv (one row per second, including the pipeline status),
summary.txt, end_to_end.png, and with --json status.jsonl: one line per second with the
exact JSON GuidingPipeline.to_json() returns, to build and test the frontend without a camera.

Timing: ~0.7 s per simulated second (image drawing + one Gaussian fit per star), so a
10-minute night takes ~7 minutes. The time of each stage is reported (1 Hz budget).
"""
import argparse
import csv
import os
import time

import numpy as np

import _paths  # noqa: F401
from guiding_pipeline import GuidingPipeline
from image_model import FrameRecorder, NightCamera
from synth_nights import make_night, sample_params

OPTS = dict(max_shift_px=25.0, lost_px=200.0, plate_scale=1.1, max_misalign_deg=1.0,
            wind=False, stars=True, stars_mean=18.0, stars_sigma=5.0, latency=1,
            ref_frac=0.5, ref_spread=3.0)


class StopNight(Exception):
    pass


class SimulatedSession:
    """Plays the camera (on_frame, called when an exposure is taken) and the acquisition
    loop (step, called when that frame reaches the backend, `latency` frames later)."""

    def __init__(self, pipe, fwhm, max_frames, save_every, out, seed):
        self.pipe, self.fwhm = pipe, fwhm
        self.max_frames, self.save_every, self.out, self.seed = max_frames, save_every, out, seed
        self.rec = FrameRecorder(frames=None)
        self.cam = None
        self.images, self.truth, self.rows = {}, {}, []
        self.render_ms = []
        self.jsonl = None

    def on_frame(self, i, t, stars, truth, e_true):
        if i >= self.max_frames:
            raise StopNight()
        self.rec(i, t, stars, truth, e_true)
        if self.cam is None:
            self.cam = NightCamera(self.rec, n_stars=len(truth["xy"]),
                                   target_fwhm_px=self.fwhm, seed=self.seed)
            self.xy0 = truth["xy"].copy()
        t0 = time.perf_counter()
        img = self.cam.render(i)
        self.render_ms.append(1000 * (time.perf_counter() - t0))
        del self.rec.rec[i]                       # keep memory flat
        self.images[float(t)] = img
        self.truth[float(t)] = (i, np.asarray(e_true, float),
                                (truth["xy"] - self.xy0).mean(axis=0))
        if self.save_every and i % self.save_every == 0:
            import cv2
            cv2.imwrite(os.path.join(self.out, f"frame_{i:05d}.png"),
                        np.clip(img, 0, 65535).astype(np.uint16))

    def step(self, m):                           # m.stars is ignored: the pipeline sees images
        img = self.images.pop(float(m.t))
        i, e_true, star_shift = self.truth.pop(float(m.t))
        s = self.pipe.step(img, t=m.t)
        if self.jsonl is not None:                # exactly what the frontend would receive
            self.jsonl.write(self.pipe.to_json(s) + "\n")
        err = s["error_px"] or [np.nan, np.nan]
        self.rows.append(dict(frame=i, t=m.t, state=s["state"], n_detected=s["n_stars"],
                              n_matched=s["n_matched"], meas_dx=err[0], meas_dy=err[1],
                              true_dx=star_shift[0], true_dy=star_shift[1],
                              e_true_x=e_true[0], e_true_y=e_true[1],
                              cmd_x=s["correction_px"][0], cmd_y=s["correction_px"][1],
                              **{f"ms_{k}": v for k, v in s["timing_ms"].items()}))
        if len(self.rows) % 60 == 0:
            print(f"  t={m.t / 60:5.1f} min  {s['state']:<14s} stars {s['n_stars']:2d}  "
                  f"true error ({e_true[0]:+6.2f}, {e_true[1]:+6.2f}) px  "
                  f"command ({s['correction_px'][0]:+6.2f}, {s['correction_px'][1]:+6.2f})",
                  flush=True)
        return tuple(s["correction_px"])


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--night", type=int, default=101,
                    help="night index; 101 is a TEST night (never used in training), average seeing")
    ap.add_argument("--minutes", type=float, default=10.0)
    ap.add_argument("--controller", choices=["lstm", "lstm_adapt", "p", "none"], default="lstm")
    ap.add_argument("--ckpt", default=_paths.DEFAULT_CKPT)
    ap.add_argument("--ref-rule", choices=["repo", "robust"], default="robust")
    ap.add_argument("--fwhm", type=float, default=3.5, help="median star FWHM in the images, px")
    ap.add_argument("--max-misalign-deg", type=float, default=1.0)
    ap.add_argument("--save-every", type=int, default=0, help="save one image every N s (0 = none)")
    ap.add_argument("--json", action="store_true", help="write status.jsonl (frontend feed)")
    ap.add_argument("--out", default="end_to_end_out")
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    opts = dict(OPTS, max_misalign_deg=a.max_misalign_deg)
    p = sample_params(np.random.default_rng([a.seed, a.night]), None, 3.0, opts["max_shift_px"],
                      opts["lost_px"], opts["plate_scale"], opts["max_misalign_deg"], opts["wind"])
    print(f"Night seed {a.seed} #{a.night}: polar misalignment {p['misalign_deg']:.2f} deg, "
          f"worm {p['worm_period_s']:.0f} s, periodic error {p['pe_pp_arcsec']:.1f}\" p-p")
    print(f"Controller: {a.controller} | {a.minutes:.0f} min (~{0.7 * a.minutes:.0f} min to run)")

    pipe = GuidingPipeline(controller=a.controller, ckpt=a.ckpt,
                           worm_period_s=p["worm_period_est_s"],   # from the mount's datasheet
                           latency=opts["latency"], plate_scale=opts["plate_scale"],
                           lost_px=opts["lost_px"], ref_rule=a.ref_rule)
    sess = SimulatedSession(pipe, a.fwhm, int(a.minutes * 60), a.save_every, a.out,
                            seed=1000 * a.seed + a.night)
    if a.json:
        sess.jsonl = open(os.path.join(a.out, "status.jsonl"), "w")
    t_start = time.time()
    try:
        make_night(a.seed, a.night, opts, guider=sess, on_frame=sess.on_frame)
    except StopNight:
        pass
    if sess.jsonl is not None:
        sess.jsonl.close()
    rows = sess.rows
    if not rows:
        print("no frame processed"); return
    planned = min(int(a.minutes * 60), int(p["duration_s"] / p["dt_nominal"]))
    lost = len(rows) < planned - 3
    with open(os.path.join(a.out, "log.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)

    num = [k for k in rows[0] if k != "state"]
    R = {k: np.array([r[k] for r in rows], float) for k in num}
    after = R["t"] >= 60
    e = np.column_stack([R["e_true_x"], R["e_true_y"]])[after]
    v = np.isfinite(R["meas_dx"])
    meas_err = np.hypot(R["meas_dx"] - R["true_dx"], R["meas_dy"] - R["true_dy"])[v]
    med = lambda k: float(np.median(R[k])) if k in R else float("nan")
    states = {}
    for r in rows:
        states[r["state"]] = states.get(r["state"], 0) + 1
    lines = [
        f"night seed {a.seed} #{a.night}, {len(rows)} s simulated in {time.time() - t_start:.0f} s, "
        f"controller {a.controller}, reference rule {a.ref_rule}",
        f"guiding error (true, after the 1st minute): RMS {np.sqrt(np.mean(e ** 2)):.2f} px, "
        f"p95 {np.percentile(np.hypot(*e.T), 95):.2f} px" if len(e) else "guiding error: n/a",
        f"star lost: {'YES' if lost else 'no'}",
        f"pipeline states: " + ", ".join(f"{k} {n}" for k, n in states.items()),
        f"preprocessing: stars detected per frame {np.median(R['n_detected']):.0f}, "
        f"valid measurements {v.mean() * 100:.1f}%, "
        f"measurement error vs truth median {np.median(meas_err):.3f} px, "
        f"p95 {np.percentile(meas_err, 95):.3f} px" if v.any() else "preprocessing: no valid measurement",
        f"time per frame [ms]: detection {med('ms_detection'):.0f}, matching {med('ms_matching'):.1f}, "
        f"controller {med('ms_controller'):.1f}, pipeline total {med('ms_total'):.0f} "
        f"(drawing the image, simulation only: {np.median(sess.render_ms):.0f})",
    ]
    if pipe.reference is not None:
        lines.append(f"reference star not found in {pipe.reference.ref_failures} frames "
                     f"(fallback used)")
    print("\n" + "\n".join(lines))
    open(os.path.join(a.out, "summary.txt"), "w").write("\n".join(lines) + "\n")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(3, 1, figsize=(11, 8), sharex=True)
    tmin = R["t"] / 60
    for k, c in (("x", "C0"), ("y", "C1")):
        ax[0].plot(tmin, R[f"e_true_{k}"], c, lw=0.8, label=f"true error {k}")
        ax[1].plot(tmin, R[f"meas_d{k}"] - R[f"true_d{k}"], c, lw=0.6, label=f"measured - true {k}")
        ax[2].plot(tmin, R[f"cmd_{k}"], c, lw=0.6, label=f"command {k}")
    ax[0].set_ylabel("px"); ax[1].set_ylabel("px"); ax[2].set_ylabel("px / s")
    ax[0].set_title(f"End to end, night {a.seed}/{a.night}, controller {a.controller}")
    for x in ax:
        x.legend(fontsize=8, loc="upper right"); x.grid(alpha=0.3)
    ax[2].set_xlabel("time [min]")
    plt.tight_layout(); plt.savefig(os.path.join(a.out, "end_to_end.png"), dpi=110)
    print(f"written: {a.out}/log.csv, summary.txt, end_to_end.png")


if __name__ == "__main__":
    main()
