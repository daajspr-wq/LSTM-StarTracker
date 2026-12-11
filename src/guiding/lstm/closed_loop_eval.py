#!/usr/bin/env python3
"""
closed_loop_eval.py - The test bench. Scores a controller by letting it actually drive.

Why this exists, and why the training loss is not a substitute:

During training the network makes predictions about data already written to disk. Whatever
it predicts, the next frame is the same. A real night does not work that way: the
correction it sends changes where the star will be, which changes what it sees next. That
feedback is where sign errors, small biases, oscillation and saturation show up, and none
of them are visible in the loss.

So this module re-runs whole simulated nights with the controller INSIDE the loop, and
reports the only number that matters: the error left on the star, in pixels.

    python closed_loop_eval.py                 # the two baselines on the test nights
    python closed_loop_eval.py --nights 40     # must match the generating run

To score a network, import evaluate() and pass a factory for anything with
step(measurement) -> (dx, dy) in sensor pixels.
"""
import argparse

import numpy as np

from interfaces import clamp_correction
from reference_frame import ReferenceFrame
from synth_nights import make_night, split_map


# ======================================================================================
# Baselines. Anything with .step(measurement) -> (dx, dy) in pixels can be scored.
# ======================================================================================
class NullGuider:
    """Sends nothing. The floor: how bad the night is if you do not correct at all."""

    name = "no correction"

    def step(self, m):
        return 0.0, 0.0

    def step_offset(self, t, e, sat=False):
        return 0.0, 0.0


class PGuider:
    """A plain proportional controller, which is what the LSTM has to beat.

    It does everything a real guider does except predict: builds a reference from the
    first star list, matches every later frame against it, and pushes back a fraction of
    the measured error. The gain is divided by (1 + latency) because the correction only
    lands a frame or more later, and a controller that ignores its own delay oscillates.
    """

    def __init__(self, gain=0.6, latency=1, max_shift_px=25.0, deadband_px=0.15):
        self.k = gain / (1 + latency)
        self.max_shift_px, self.deadband_px = max_shift_px, deadband_px
        self.ref = None
        self.name = f"proportional, gain {gain}"

    def step(self, m):
        if self.ref is None:                       # frame 0 defines the origin
            self.ref = ReferenceFrame(m.stars)
            return 0.0, 0.0
        o = self.ref.offset_of(m.stars)
        if not o.valid:                            # star lost: send nothing
            return 0.0, 0.0
        return clamp_correction(self.k * o.dx, self.k * o.dy,
                                self.max_shift_px, self.deadband_px)

    def step_offset(self, t, e, sat=False):
        """Same, when the error (dx, dy) px vs frame 0 was measured elsewhere (None = no
        measurement this frame)."""
        if e is None:
            return 0.0, 0.0
        return clamp_correction(self.k * e[0], self.k * e[1],
                                self.max_shift_px, self.deadband_px)


# ======================================================================================
# Scoring
# ======================================================================================
def evaluate(guider_factory, seed: int, index: int, opts: dict, warmup: int = 60) -> dict:
    """Replay night `index` with this controller in the loop.

    Returns the RMS of the TRUE error left on the star, in pixels. The first `warmup`
    frames are excluded: no controller can do anything before its window is full, and
    including them would flatter a controller that needs a long warm-up.

    `lost` is the honest failure case: the night was cut short because the star drifted
    past the threshold. A controller that loses the star has not scored well, it has
    stopped playing, so its RMS over the frames it survived means nothing on its own.
    """
    night, p = make_night(seed, index, opts, guider=guider_factory())
    e = night["e_true"][warmup:]
    planned = int(p["duration_s"] / p["dt_nominal"])
    lost = len(night["t"]) < planned - 2
    return {
        "index": index,
        "rms_px": float(np.sqrt(np.mean(e ** 2))) if len(e) else float("nan"),
        "p95_px": float(np.percentile(np.hypot(*e.T), 95)) if len(e) else float("nan"),
        "minutes": len(night["t"]) / 60.0,
        "lost": lost,
        "misalign": p["misalign_deg"],
    }


def run(guider_factory, label, indices, seed, opts):
    rows = [evaluate(guider_factory, seed, i, opts) for i in indices]
    ok = [r for r in rows if not r["lost"]]
    rms = np.sqrt(np.mean([r["rms_px"] ** 2 for r in rows]))
    print(f"\n{label}")
    print(f"  {'night':>6s} {'misalign':>9s} {'minutes':>8s} {'RMS px':>8s} {'p95 px':>8s}  status")
    for r in rows:
        print(f"  {r['index']:6d} {r['misalign']:8.2f}d {r['minutes']:8.1f} "
              f"{r['rms_px']:8.2f} {r['p95_px']:8.2f}  {'STAR LOST' if r['lost'] else 'ok'}")
    print(f"  overall RMS {rms:.2f} px over {len(rows)} nights, "
          f"{len(rows) - len(ok)} lost")
    return rms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nights", type=int, default=40, help="must match the generating run")
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--latency", type=int, default=1)
    ap.add_argument("--plate-scale", type=float, default=1.1)
    ap.add_argument("--max-misalign-deg", type=float, default=1.0)
    ap.add_argument("--max-shift-px", type=float, default=25.0)
    ap.add_argument("--lost-px", type=float, default=200.0)
    ap.add_argument("--stars-mean", type=float, default=18.0)
    ap.add_argument("--stars-sigma", type=float, default=5.0)
    ap.add_argument("--wind", action="store_true")
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--limit", type=int, default=0, help="score only the first N nights")
    a = ap.parse_args()

    opts = dict(max_shift_px=a.max_shift_px, lost_px=a.lost_px, plate_scale=a.plate_scale,
                max_misalign_deg=a.max_misalign_deg, wind=a.wind, stars=True,
                stars_mean=a.stars_mean, stars_sigma=a.stars_sigma, latency=a.latency,
                ref_frac=0.5, ref_spread=3.0)

    sm = split_map(a.seed, a.nights)
    idx = sorted(i for i, s in sm.items() if s == a.split)
    if a.limit:
        idx = idx[:a.limit]
    print(f"Closed-loop evaluation on the {a.split} nights: {idx}")
    print("Each night is replayed with the controller inside the loop, so its own")
    print("corrections change what it sees next.")

    run(NullGuider, "BASELINE - no correction at all", idx, a.seed, opts)
    run(lambda: PGuider(0.6, a.latency, a.max_shift_px), "BASELINE - proportional controller",
        idx, a.seed, opts)
    print("\nTo score the network, import evaluate() and pass a factory for your guider:")
    print("    evaluate(lambda: OnlineGuider('pretrained.pt'), seed, index, opts)")


if __name__ == "__main__":
    main()
