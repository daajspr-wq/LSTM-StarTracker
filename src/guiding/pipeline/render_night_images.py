"""
render_night_images.py - Writes the camera images of one simulated night to disk.

The night is the exact night the dataset contains for (seed, index): same drift, periodic
error, seeing, corrections. Images are drawn with Maxime's model (image_model.py).

    python render_night_images.py --seed 7 --night 1 --every 60 --out images_seed7_night1

Writes, in --out:
    frame_00000.png, frame_00060.png, ...   16-bit PNG, 1280x960, raw ADU (no stretch)
    frame_00000_next.png, ...               the frame one second later (with --pairs)
    truth.csv                               per image: time, true pointing error, and the
                                            mean true star displacement since frame 0
    preview_00000.jpg, ...                  stretched 8-bit previews to look at (--preview)

--guider none renders the same night WITHOUT corrections, so the drift is visible
(the night ends when the star has moved lost_px from its start, as in the dataset).
"""
import argparse
import csv
import os

import cv2
import numpy as np

import _paths  # noqa: F401
from image_model import FrameRecorder, NightCamera, stretch
from synth_nights import make_night

DEFAULT_OPTS = dict(max_shift_px=25.0, lost_px=200.0, plate_scale=1.1, max_misalign_deg=1.0,
                    wind=False, stars=True, stars_mean=18.0, stars_sigma=5.0, latency=1,
                    ref_frac=0.5, ref_spread=3.0)


def record_night(seed, index, frames=None, guider="dataset", opts=None):
    """Re-simulates night (seed, index) and records the truth of `frames` (None = all)."""
    opts = dict(DEFAULT_OPTS, **(opts or {}))
    rec = FrameRecorder(frames)
    g = None
    if guider == "none":
        from closed_loop_eval import NullGuider
        g = NullGuider()
    night, p = make_night(seed, index, opts, guider=g, on_frame=rec)
    return night, p, rec


def to_uint8(img):
    return (stretch(img) * 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--night", type=int, default=1, help="night index inside the seed")
    ap.add_argument("--every", type=int, default=60, help="seconds between saved images")
    ap.add_argument("--pairs", action="store_true", help="also save frame t+1 for each image")
    ap.add_argument("--preview", action="store_true", help="also save stretched JPEG previews")
    ap.add_argument("--guider", choices=["dataset", "none"], default="dataset")
    ap.add_argument("--fwhm", type=float, default=3.5, help="median star FWHM in px")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    out = a.out or f"images_seed{a.seed}_night{a.night}" + ("_unguided" if a.guider == "none" else "")
    os.makedirs(out, exist_ok=True)

    # First pass only to know the night length (cheap: no images drawn).
    night, p, _ = record_night(a.seed, a.night, frames=[], guider=a.guider)
    n = len(night["t"])
    wanted = list(range(0, n, a.every))
    frames = set(wanted) | ({i + 1 for i in wanted if i + 1 < n} if a.pairs else set())
    night, p, rec = record_night(a.seed, a.night, frames=frames, guider=a.guider)
    cam = NightCamera(rec, n_stars=len(rec.rec[0]["xy"]), target_fwhm_px=a.fwhm,
                      seed=1000 * a.seed + a.night)
    xy0 = rec.rec[0]["xy"]

    with open(os.path.join(out, "truth.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["file", "frame", "t_s", "e_true_x_px", "e_true_y_px",
                    "star_shift_from_frame0_x_px", "star_shift_from_frame0_y_px"])
        for i in sorted(frames):
            img = cam.render(i)
            name = f"frame_{i:05d}.png" if i in wanted else f"frame_{i - 1:05d}_next.png"
            cv2.imwrite(os.path.join(out, name), img.astype(np.uint16))
            if a.preview and i in wanted:
                cv2.imwrite(os.path.join(out, f"preview_{i:05d}.jpg"), to_uint8(img))
            f = rec.rec[i]
            shift = (f["xy"] - xy0).mean(axis=0)
            w.writerow([name, i, f"{f['t']:.2f}", f"{f['e_true'][0]:.3f}",
                        f"{f['e_true'][1]:.3f}", f"{shift[0]:.3f}", f"{shift[1]:.3f}"])
    print(f"night seed {a.seed} #{a.night}: {n} s, policy {p.get('policy')}, "
          f"misalignment {p.get('misalign_deg', float('nan')):.2f} deg -> {len(frames)} images in {out}/")


if __name__ == "__main__":
    main()
