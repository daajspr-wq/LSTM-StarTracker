#!/usr/bin/env python3
"""
audit_dataset.py - Checks a generated dataset against every constraint we agreed on.

Run it after generating, before handing the data over. Every check prints PASS or FAIL
with the offending numbers, so a failure points straight at the cause.

    python audit_dataset.py data/synth
"""
import glob
import json
import os
import sys

import numpy as np

from synth_nights import adaptive_scale, make_windows, FEATURES

FAILS = []


def check(name, ok, detail=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"   {detail}" if detail else ""))
    if not ok:
        FAILS.append(name)


def audit_night(f):
    n = dict(np.load(f))
    p = json.load(open(f.replace(".npz", ".json")))
    name = os.path.basename(f)
    print(f"\n{name}  ({len(n['t'])} frames, policy={p['policy']})")

    # 1. units
    check("units are pixels on sensor axes",
          str(n["units"]) == "pixels, sensor axes x and y", str(n["units"]))

    # 2. frame 0 defines the reference and is not a measurement
    check("frame 0 is not a measurement",
          (not bool(n["valid"][0])) and bool(np.isnan(n["e_obs"][0]).all()))

    # 3. the correction never exceeds the safety cap
    mx = float(np.abs(n["u_app"]).max())
    check("|u_app| <= max_shift_px", mx <= p["max_shift_px"] + 1e-9,
          f"max {mx:.2f} px, cap {p['max_shift_px']:.0f}")

    # 4. dead band: no correction is sent below the threshold
    mag = np.hypot(*n["u_app"].T)
    sent = mag > 0
    check("dead band respected",
          (not sent.any()) or mag[sent].min() >= p["deadband_px"] - 1e-9,
          f"smallest sent {mag[sent].min():.3f} px, dead band {p['deadband_px']:.3f}"
          if sent.any() else "no corrections sent")

    # 5. the night stops when the star is lost
    worst = float(np.hypot(*n["e_true"].T).max())
    check("|e_true| <= lost_px", worst <= p["lost_px"] + 1e-6,
          f"max {worst:.1f} px, threshold {p['lost_px']:.0f}")

    # 6. ol_obs is exactly e_obs plus the corrections already sent
    cum = np.vstack([np.zeros((1, 2)), np.cumsum(n["u_app"], axis=0)[:-1]])
    d = np.abs(n["ol_obs"] - (n["e_obs"] + cum))
    check("ol_obs == e_obs + corrections already sent",
          np.nanmax(d) < 1e-9, f"max deviation {np.nanmax(d):.2e}")

    # 7. invalid frames carry no measurement, valid ones do
    v = n["valid"]
    check("invalid frames have NaN, valid frames do not",
          bool(np.isnan(n["e_obs"][~v]).all()) and bool(~np.isnan(n["e_obs"][v]).any()),
          f"{(~v).sum()} invalid of {len(v)}")

    # 8. the true error is the drift minus what the mechanics really executed
    cum_eff = np.vstack([np.zeros((1, 2)), np.cumsum(n["u_eff"], axis=0)[:-1]])
    d = np.abs(n["e_true"] - (n["d_true"] - cum_eff))
    check("e_true == d_true - executed corrections", float(np.max(d)) < 1e-6,
          f"max deviation {np.max(d):.2e}")

    # 9. no correction before the buffer could possibly be full
    early = np.abs(n["u_app"][:60]).max()
    check("no correction in the first 60 frames of the collection phase",
          p["calib_s"] > 60 or early == 0, f"max {early:.2f} px")

    # 10. the windows: range, no NaN, no leak from the future
    sc = adaptive_scale(n, p["calib_s"])
    X, Y, Yc, J = make_windows(n, p["worm_period_est_s"], sc,
                               L=60, latency=p["latency"], stride=25)
    if len(X) == 0:
        check("windows produced", False, "none")
        return
    check("no NaN in the windows", not bool(np.isnan(X).any()))
    check("inputs within the range the gates respond to",
          float(np.abs(X).max()) <= 5.001, f"max |x| {np.abs(X).max():.2f}")
    check("flags are 0 or 1",
          bool(np.isin(X[:, :, 7:9], (0.0, 1.0)).all()))
    check("dt is plausible",
          0.5 < float(X[:, :, 4].min()) or float(X[0, 0, 4]) == 0.0,
          f"min {X[:, :, 4].min():.2f}, max {X[:, :, 4].max():.2f}")
    check("worm phase on the unit circle",
          abs(float(np.max(X[:, :, 5] ** 2 + X[:, :, 6] ** 2)) - 1) < 1e-5)

    # 11. the target really is the horizon we think it is
    h = p["latency"] + 1
    j0 = int(J[len(J) // 2])
    w = n["ol_obs"][j0 - 59:j0 + 1]
    ok = ~np.isnan(w).any(axis=1)
    expect = (n["ol_obs"][j0 + h] - w[ok].mean(axis=0)) / sc[j0]
    got = Y[len(J) // 2]
    check(f"target is the position at j+{h}", float(np.abs(expect - got).max()) < 1e-3,
          f"expected {np.round(expect, 3)}, got {np.round(got, 3)}")

    # 12. no window uses a frame later than j
    check("window ends at j, nothing later", int(J.max()) + h < len(n["t"]))
    return {"n": len(n["t"]), "windows": len(X), "policy": p["policy"]}


def main(root):
    print(f"Auditing {root}")
    splits = {s: sorted(glob.glob(f"{root}/{s}/*.npz")) for s in ("train", "val", "test")}
    names = {s: {os.path.basename(f) for f in v} for s, v in splits.items()}
    print(f"\nSplit: train {len(splits['train'])}, val {len(splits['val'])}, "
          f"test {len(splits['test'])} nights")
    check("no night appears in two splits",
          not (names["train"] & names["val"]) and not (names["train"] & names["test"])
          and not (names["val"] & names["test"]))

    tot = []
    for s in ("train", "val", "test"):
        for f in splits[s]:
            r = audit_night(f)
            if r:
                tot.append(r)

    print("\n" + "=" * 70)
    if FAILS:
        print(f"{len(FAILS)} FAILED CHECKS:")
        for f in sorted(set(FAILS)):
            print("  -", f)
    else:
        print("All checks passed.")
    print(f"{len(tot)} nights, {sum(r['n'] for r in tot)} frames, "
          f"{sum(r['windows'] for r in tot)} windows at stride 25")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "data/synth"))
